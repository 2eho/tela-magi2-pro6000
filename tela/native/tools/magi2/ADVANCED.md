# MAGI-2 on Tela — advanced acceleration options

This is the unified *experimental source* release on top of the native
40-layer MAGI-2 and LiteCa implementation. It adds four complementary
acceleration directions and a launch-reduction path. No build, CUDA runtime,
generation, quality, VRAM or timing tests were executed, as requested.
Everything that changes model arithmetic is opt-in; existing full/BF16
attention and no-Spectral paths remain available. Do not claim achieved
single-card compatibility or end-to-end speed from this source alone.

## 1. Sol-style content-adaptive sparse attention

Add `--sol-attn`. This is our native adaptation in Tela FlashAttention, not
the NVIDIA Sol-Attn backend binary. It follows the same principle of
query-dependent threshold routing with a pooled correction for omitted keys.

- Compute K and V centroids of each 64-token block once for each of the
  **8 KV heads**, while retaining the 64 original query heads.
- Each native Flash CTA computes its own Q-block centroid, scans scores against
  K-block centroids, and selects keys with score at least mean + tau * std
  among eligible video blocks. No global quadratic proxy/routing tensor.
- Keep local neighboring blocks exact. Locked first-frame, text, Audio and
  reference tokens are exact in both query and key directions. Mixed blocks
  remain exact. Dense warmup/tail steps and periodic dense layers are retained.
- Selected blocks retain original token-level online softmax. Omitted keys
  contribute a centroid key/value plus log(block token count) to the **same**
  softmax; this protects long-tail mass rather than simply dropping all tokens.
  The model's learned zero-value per-head sink remains in the denominator.
- Shared-memory use scales linearly with number of key blocks, not quadratically.
  If the selector doesn't fit device shared memory, use dense FlashAttention.

Parameters: `--adaptive-tau 1`, `--adaptive-local-tiles 1`,
`--adaptive-warmup 2`, `--adaptive-tail 2`, `--adaptive-min-rows 8192`,
`--full-attention-every 4`. A higher tau usually selects fewer exact blocks.
Routing is a two-pass/centroid approximation inside our CTA, not the published
fused GPU kernel with its exact performance and scheduling. vLLM's measured
Sol-Attn speedups are not measurements of this implementation.

## 2. Native Blackwell FP4 GQA attention (SageAttention3-style alternative)

Add `--fp4-attn`. Reuse Tela's existing SM120 m16n8k64 FP4 QK and FP4 PV
kernel, not a simulated BF16 dequantization. Only eight native quantized KV
head banks are prepared, with native mapping from 64 Q to 8 KV. The quantized
attention kernel shares each K/V head across its eight query heads rather
than physically expanding BF16 K/V. K-centering and V-centering, per-block
micro-scaled FP4 and native Hadamard rotation use Tela's existing kernel.

MAGI-2 adds learned zero-value sinks to attention. Centered K shifts the
logits by Q dot mean(K) / sqrt(D); we compute the corresponding adjusted sink
for each query and account for Tela's internal base-2 probability scale when
recovering the kernel's LSE. Apply sink mass to the BF16-rounded value output.
Locked first frame, audio, text, and reference **queries** still run dense
BF16 FlashAttention. Their keys can be quantized for generated video queries,
so this is not an exact-attention guarantee on every interaction. Like Sol,
the initial/final denoising steps and periodic anchor layers remain full BF16.

Use only one of `--sol-attn`, `--fp4-attn`, or the existing
`--video-window-rows` approximate path for this revision. Do not combine the
two different attention kernels or claim H3-native FP4 parity for MAGI-2.

## 3. Spectral Tracing / SPEED coarse-to-fine

Add `--spectral 0.65 --spectral-switch-step 4` to the normal bridge command.
This is a **fixed two-stage** adaptation of Tela's native DCT spectral kernel.
No new learned weights and no image-space resize of completed frames.

- Crop the orthonormal DCT of the full Gaussian video noise to a coarse
  spatial grid, and keep the original full DCT spectrum for lifting.
- Early Transformer calls actually run on fewer video tokens. Rebuild the
  generated-video RoPE coordinate grid with original scene extents while
  retaining the exact audio/text/reference suffix, their positions, and
  modality order. Audio stays on its original shifted Euler clock.
- At the switch, expand the live coarse DCT with the original high-frequency
  noise, using Tela `expand_and_align`, kappa and aligned video time. The
  subsequent full-grid step uses the aligned time before resuming the normal
  schedule. The clean I2V first frame, if used, gets a coarse amplitude-adjusted
  spatial preview and is restored **exactly** in the full-grid latent buffer.
- The native sampler resets shape-dependent permutation/RoPE/input caches
  after lifting. Packed expert cache and pinned DMA ring are retained.
  LiteCa is disabled on the coarse stage; if requested it starts a new warmup
  on full geometry. No stale low-rank feature cache is carried across shapes.
- The bridge supplies full T/H/W from the prepared manifest. The result is
  always original full-grid AV latents and the normal decoder pipeline.

The coarse stage has no full-grid step checkpoints. The lift saves the first
full checkpoint; restart before lift repeats the coarse steps, resume from
lift reuses the deterministic aligned timestep. Use a fresh job for a changed
spectral profile. Adaptive online Nyquist/ring-stat scheduling and coarse
reference resizing (Spectral speed) have **not** been ported.

At 0.65× width and height, nominal generated-video spatial tokens are
approximately 42% of normal during coarse steps (integer dimensions vary).
Across four of sixteen steps, that could reduce approximately 14% of total
generated-video token processing if everything else stays the same. Audio,
text, reference tokens remain, and model weight traffic is not reduced
proportionally by lowering rows. Not a measured speedup.

## 4. Roofline expert streaming and batched packed DMA

Use `--profile pro6000 --roofline`. The planner adapts the existing Tela
`vram::pick_ring_plan` to groups of expert banks, not whole dense layers.
It compares candidate microbatch sizes 2–32 (limited by `--expert-group`),
estimates transfer and compute costs from the actual row count, model expert
widths, and user-provided **assumed** throughput. It checks free VRAM/reserve,
staging/activation space, ring slots and the requested resident cache cap.
It uses one or two streaming slots, and caps a distributed per-layer hot
expert cache. No automatic hardware benchmark or rental is performed.

- `--pcie-gbps 32 --fp4-tflops 120` are example effective rates, **not measured**
  and not advertised hardware peak figures. Replace with known effective rates.
- Batch requests collect all missing experts' gate/up and down packed
  code/scale slices into one Tela `PinnedUploader::upload_batch`, where
  adjacent mmap/file spans can share a read, including Tela's existing
  cold-file direct-I/O path where supported. One batched CUDA repack transforms
  all loaded slices; persistent staging and uploader/job buffers are reused.
- Weight slots are consumed by one CUDA compute stream, filled by the copy
  stream (when two slots fit), and protected by readiness/consumption events.
  Cached experts are never reloaded by a batch. If the ring planner selects
  one slot, uploader operates on the compute stream without overlap.
- Runtime logs count logical source bytes and batch submissions, not hardware
  counters or measured bandwidth. User can compare full and accelerated runs.
  Physical disk traffic may differ due to page cache, coalescing and alignment.

This is not GPUDirect Storage from NVMe directly to VRAM. It reuses Tela's
mmap / pinned staging / coalesced direct-read design. VRAM reserve is an
admission guard, not an overall peak memory guarantee.

## 5. Reduce expert kernel launch overhead

Add `--fused-experts` with native grouped FP4. Batch gather on GPU, custom
MAGI-2 clamped SwiGLU7, and scatter one group in three kernels rather than
per expert. Scatter writes separate original top-k pair slots, then combines
in deterministic top-k order on GPU (no atomic accumulation races).
A temporary pair buffer uses extra VRAM and this path falls back to the
old per-expert scatter when the free-memory reserve is too small.

Top-k order versus ascending-expert accumulation can introduce ordinary
floating-point rounding differences. This is not CUDA Graph capture:
routes, cache misses and host-driven DMA schedules vary. A correct graph
capture and slot-persistent execution requires additional work.

## Example (illustrative commands, unexecuted)

Starting from the command in RELEASE.md, add one optimization first:
```text
--roofline --fused-experts
```
Then independently compare each of:
```text
--liteca
--spectral 0.65 --spectral-switch-step 4
--sol-attn
--fp4-attn
```

A research speed configuration may stack `--roofline --fused-experts
--liteca --spectral 0.65 --sol-attn`; it stacks several approximations and
**has no verified output quality or speed**. Do not use H3 numbers to claim
MAGI-2 throughput. If trying FP4 attention, use it in place of Sol, not both.

## Not ported here

Full QEffect/CUDA Graph, DnA reference-token reuse, native Qwen3.5/EAR/Turbo,
full HSVDQuant / Plato Keys re-calibration, and learned/distilled step
reduction remain distinct research tasks. TeaCache/TaylorSeer are alternative
forecast strategies, not automatically safe to stack with LiteCa. The
layer-specific precision, sparse routing, spectral and step-cache options in
this fork all need actual GPU/AV quality validation before release.

Primary references: [Tela](https://github.com/sfumato-ai/tela),
[Sol-Attn](https://nvlabs.github.io/Sana/Sol-Attn/),
[vLLM MAGI-2 day-zero report](https://vllm.ai/blog/2026-12-29-magi2-day0),
[LiteCa](https://arxiv.org/abs/2612.06318). All external measurements are from
their own models/configurations. In particular vLLM's 4.89x Sol-Attn is a
synthetic **single-GPU attention operator** result at 227k tokens; its end-to-end
MAGI-2 comparison was eight RTX PRO 6000s, not a single card.
