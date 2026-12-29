# MAGI-2 mHC-aware LiteCa (experimental, optional)

The [MAGI-2 implementation](tela/native/src/models/magi2/liteca_impl.cuh)
adapts Tela's LiteCa PCA/Gram factorization, anchor selection, residual
reconstruction, RMS Jacobian and bounded ridge correction to the model's
token-dependent hyperconnections. The H3 adapter uses different gates.

LiteCa is **off by default**, including in the `pro6000` profile.
Use the full run as the reference when measuring a new input.

For video and audio forecasts on one RTX PRO 6000, see the
[rank-1 AV presets and controlled comparison](G4-LITECA-AV.md).

## Single-GPU hybrid mode

Start with the [prepared jobs example](G4-482B.md) in `tela/`.
For the step-index experiment, pass these flags to `native/tools/magi2/resident.py`.

```bash
--preset grouped --placement suffix --experiment hybrid-step2
```

For a single `bridge.py run`, add the following to the grouped settings
in that guide. Use separate work directories for the full and approximate runs.

```bash
--liteca --liteca-hybrid --liteca-step-clock --liteca-tail 2 \
--liteca-audio-mix 0.5 --liteca-audio-error 0.20
```

All three hybrid profiles in [pro6000.json](tela/native/tools/magi2/pro6000.json)
require generated audio. They keep the two-anchor, rank-2 mHC correction
history for the 224 audio rows in the tested layout. During a skip the
sampler mixes the predicted audio velocity equally with the previous full
velocity and reuses the last full velocity for video. The original Euler
updates still run for both streams. The final steps run in full.

The first four full evaluations learn the basis. Two more populate the
history and a seventh checks the forecast. The next eligible step may skip
only when both observed errors pass, at most once in a row. The experimental
audio threshold is **0.20**. Ordinary LiteCa retains **0.10**. The video
threshold remains **0.15**. These thresholds apply to velocity estimates
at full steps. They cannot bound final latent drift or perceptual quality.

- `hybrid-trial` keeps the final five steps full.
- `hybrid-tail2` keeps the final two steps full.
- `hybrid-step2` keeps that tail and uses [Tela’s two-anchor step weights](https://github.com/sfumato-ai/tela/blob/29c3e3c409b9ad035fcbc46abf983beafbc3ade6/native/src/models/common/liteca.cpp#L483-L490) for both fitting and forecasting. It leaves the original shifted audio and video integration schedules intact.

The history budget for the tested hybrid layout was **0.137 GiB**.
A separate five-layer probe at the same resolution required **14.98 GiB**
for full rank-2 history. This would displace expert layers on the 96 GB card.
Free memory is checked before warmup and again after selecting the live rank.
Insufficient memory disables caching. The optional `--require-skip` flag
on `resident.py` stops a benchmark if the cache falls back before the first
skip or if it reaches the protected tail without a skip. The bridge spelling
is `--liteca-require-skip`. Omit it for ordinary jobs.

### Controlled comparison

One prepared 848 × 480 input, 65 frames, seed 42, 40 layers and 16 Euler
updates. The runs below started with weights already resident, saved step
checkpoints and used the same prepared noise and conditioning. Times end
at the last synchronized step. Drift is the relative L2 difference from
the full run over generated rows in the final latent tensor.

| Experiment | Full forwards | Skipped steps | Seconds | Video drift | Audio drift |
|---|---:|---|---:|---:|---:|
| Full | 16 | none | 243.79 | 0 | 0 |
| hybrid-trial | 14 | 8, 11 | 213.54 | 8.68% | 3.62% |
| hybrid-tail2 | 13 | 8, 11, 14 | 198.52 | 8.85% | 4.13% |
| hybrid-step2 | 13 | 8, 11, 14 | 198.18 | 8.21% | 4.13% |

The step-index run saved 45.62 s against the full run. The 0.34 s gap
between the two shortest runs is too small to establish a speed difference.
See [timings and observed guards](benchmarks/g4-liteca.csv). Reuse varies by
input. No visual or listening comparison was performed for these runs.

### Standalone binary

The independent CUDA build used the same input and one two-item process
without step checkpoints. The first item took **514.66 s** through step
16. The host placement took another **265.02 s**. The second
item took **197.93 s**, measured between the two step-16 events.
Both items skipped steps 8, 11 and 14 and matched the step-index probe
bit for bit in the output tensor. Peak GPU memory was 93.20 GiB.
The process read 93.67 GiB through the first step and
0.00001 GiB more through the end of the second sample.
The small read occurred as item two began. Both items recorded zero
additional reads during steps 2 through 16.

The CSV labels the preloaded diagnostic runs `resident-probe` and the
ordinary binaries `standalone`. Step 1 includes the time from process
creation or the prior item’s final step. An empty guard column means no
prediction was compared at that step. Guard errors measure velocity at a
full evaluation, while the table above measures the final latent tensor.

From the repository root, compare your own paired sampler outputs for
the same prepared input. Use a matching manifest and FP32 output files.

```bash
uv run benchmarks/compare_latents.py prepared/manifest.json full.safetensors hybrid.safetensors
uv run --with numpy --with safetensors python -m unittest benchmarks.test_compare_latents
```

The tool checks locked video, video padding and remaining rows separately.
A zero reference norm produces a null relative error. The comparison tool
cannot establish that different runs used the same noise or conditioning.

## Full-history algorithm

MAGI-2's four-stream residual state at each attention/MLP branch evolves as:

```
S_next = M(S,t) @ S + p(S,t) * F(S,t)
```

Here (M) is the 4×4 Sinkhorn residual mixer and (p) is the four
post-branch gates. Unlike H3, these are not static, timestep-only AdaLN
weights. Pre-gates and nonlinear branch features also depend on inputs.

1. **Observe warmup anchors.** Complete the first four full native denoising
   steps (configurable 3–8). Fuse per-branch statistics into the real forward:
   take means over up to 64 evenly sampled generated rows separately for video
   and audio. Include all 20 post/mixing coefficients per module, across the
   80 attention and MLP branches. No second 482B forward is used.
2. **Low-rank gate basis.** Reuse `liteca::build_basis` on the centered
   observed gate trajectory. Select up to rank 2 (1–3 configurable) and freeze
   that orthonormal feature basis. Project later full-anchor gate observations
   into it. This is an online, request-specific basis rather than a fake
   timestep-only gate table. Nonfinite or rank-zero observations disable the
   cache and preserve full forwards.
3. **True anchor residual + compact correction banks.** On subsequent full
   anchors retain the exact BF16-rounded difference (S_{out} - S_{in}).
   Accumulate rank-K FP32 correction banks inside mHC's existing post kernel.
   For basis direction (q), the approximation is
   (B'_q = M B_q + (dM_q) S + (dp_q) F).
   Here (dM_q,dp_q) are the measured low-rank **modality-mean** basis
   coefficients. It transports prior correction through the actual residual
   mixing matrix and accounts for the local post-gate and residual-matrix
   perturbation. The nonlinear branch derivative and pre-gate derivative are
   **not** modeled. The anchor residual contains the real full calculation.
   Store only two anchor histories (BF16 residual plus rank-K BF16 banks),
   indexed by modality, and only the actively generated video/audio rows.
   Locked first frames, text, and reference rows are excluded from the cache.
4. **Forecast and skip.** When two post-warmup full anchors and a passing
   previous forecast check exist, use each modality's own shifted Euler
   clock to extrapolate the anchor residual and basis coordinates, with
   bounded extrapolation. Reconstruct the hidden state from the new input
   embedding plus extrapolated residual plus low-rank gate corrections,
   using Tela's `reconstruct_skip_bf16`. Run the actual FP32 MAGI-2 output
   heads and the regular Euler update. This bypasses all 40 transformer
   layers, so no attention / 36 MoE layers' expert loads occur on skip steps.
   Both modalities still advance their original 16-step schedule; no rows
   belonging to text, references or the locked prefix are modified.
5. **TTC and safeguards.** At full anchors, compare the previous extrapolation
   to actual full output velocity, separately for generated video and audio.
   Only if their relative RMS errors pass their respective thresholds may
   a later step skip. Reuse Tela's RMS Jacobian / Gram accumulation /
   BoxRidge solver and MAGI-2's *actual FP32 output heads* to fit bounded
   correction coefficients from up to 32 sampled rows per modality. Also
   reject nonfinite/excessive extrapolation and excessive predicted drift
   from the last full velocity. Force periodic, initial, and final full
   forwards and cap consecutive skips. The device cache must fit both its
   independent budget and the free-VRAM reserve; otherwise disable it.
   **These are heuristic checks on observed anchors, not formal bounds on
   quality at unseen steps.** Default thresholds are proposed values, not
   calibrated against MAGI-2.

The default disabled path retains its original mHC post kernel specialization
and no LiteCa buffer allocation. The original native FP4/MoE and streaming
code remains usable with or without this option.

## Full-history options

Start with the [deployment example](DEPLOYMENT.md#example-run-for-the-pro-6000-profile) and add the following flags.

```text
--liteca
```

Conservative defaults:

| Flag | Default | Meaning |
|---|---:|---|
| `--liteca-warmup` | 4 | Full observed gate warmup; then two full bank anchors and a full prediction check |
| `--liteca-rank` | 2 | Number of low-rank correction banks; actual live rank may be lower |
| `--liteca-refresh` | 3 | Periodic full anchor cadence |
| `--liteca-max-skip` | 1 | Max consecutive forecast steps; 0 disables skipping |
| `--liteca-video-error` | 0.15 | Max previously observed relative RMS velocity error |
| `--liteca-audio-error` | 0.10 | Stricter audio-specific observed velocity guard |
| `--liteca-cache-gib` | 24 | Separate cache cap; real admission also checks reserve |

A more aggressive **unvalidated** setting:
`--liteca --liteca-warmup 3 --liteca-rank 2 --liteca-refresh 3 --liteca-max-skip 2`.
If memory is tight try `--liteca-rank 1 --cache-gib 16` or disable LiteCa.
The native executable exposes corresponding TELA_MAGI2_LITECA_* environment
variables. Leave local sparse attention off when attributing a gain to LiteCa;
combining these approximations can compound quality loss.

Logs explicitly report observed anchor video/audio velocity errors, accepted
forecast steps, and number of full transformer executions skipped. If guards
never pass, all 16 steps can run in full plus cache bookkeeping overhead.
Enabling this mode does not promise a specific number of skips or speedup.

## Full-history storage and resume

For the approximate 848×480/5.2 s example, the generated sequence is around
27k video rows plus audio. Width is 4×6144 elements. Rank-2 history and scratch
estimate: (N \times 24576 \times 24) bytes, about 15 GiB (plus small
metadata and projection scratch). This is an estimate, not peak VRAM. It may
reduce the resident expert cache budget. The hybrid profiles above have a separate, smaller history.

Step checkpoints save latents only; on resume this online cache discards its
old basis/history and warms up again, or uses full forwards if too few steps
remain. An approximate resumed result need not bit-match the uninterrupted
LiteCa run. Complete full final anchors still execute. Native Qwen3.5, EAR and
Turbo porting is not part of this change.

References: [LiteCa paper](https://arxiv.org/abs/2612.06318),
[Tela implementation](https://github.com/sfumato-ai/tela), and the pinned
MAGI-2 sources. Tela's H3-reported 1.70–1.88× DiT speedup and the LiteCa paper's
90–99% feature-cache reduction are external reports, not numbers for MAGI-2.
