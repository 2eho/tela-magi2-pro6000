# Tela MAGI-2 single-GPU research backend — unified source release

**Status: not built or runtime-validated.** The user explicitly requested no
tests; no compilation, GPU generation, performance measurement, or quality
comparison has been performed for this source revision. The prior M0
host-only checks do not validate the transformer, grouped CUDA kernels or codecs.
Use a separate build; do not replace production Tela binaries.

## Overview

This is a source implementation inside the original Tela C++20/CUDA tree for
MAGI-2 Base (not MAGI-2.5). It keeps the entire 40-layer DiT and 16-step shifted
AV Euler sampler native. The official Qwen3.5-27B prompt/reference encoder,
EAR audio VAE and Turbo-VAED remain upstream Python/PyTorch IO components.
An optional native Wan2.2 encoder/full teacher decoder uses existing Tela
kernels and can replace the upstream Wan/Turbo path. It does not provide
native Qwen3.5, EAR, Turbo, or native ComfyUI/server routes.

| Code path | Implementation |
|---|---|
| Storage | mmap sharded BF16 or packed community NVFP4; direct packed nibble and scale conversion |
| Router | Tela GPU sigmoid top-k + route descriptors across all 16 heads; only 4096 counts D2H per layer |
| Native expert multiplication | SM120 grouped block-scaled FP4 CTA schedule, 1–32 jobs per batch; preserves per-expert activation and weight scales |
| Dense projections | Native NVFP4 where checkpoint is packed and aligned; explicit BF16 fallback |
| Model equations | Four-stream mHC, GQA/attention sink, 4-axis RoPE, SwiGLU7, shared/modal experts |
| Weight streaming | Persistent Tela pinned uploader; optional two streaming groups on copy/compute streams |
| Residency | Per-layer bounded hot-expert cache; no eviction during one request; reserve checked against available VRAM |
| Attention | Full by default; optional protected local video CSR key tiles, periodic full layers; not Sol-Attn |
| LiteCa step cache | Optional MAGI-2 mHC-aware online low rank basis, two anchor histories, shifted video/audio forecasts, output-space TTC and independent error guards; see LITECA.md |
| Advanced optional paths | Sol-style centroid sparse attention, native FP4 GQA, fixed spectral DCT lift, Roofline group planning + coalesced DMA, grouped IO fusion; see ADVANCED.md |
| Constant computation | Shared sequence permutation/RoPE and pre-adapter text embedding across steps, no stale transformer-state reuse |
| Sampler | Native separate video/audio shifts, locked first frame and fixed references; completed-step latent checkpoints |
| IO | Prompt and references via upstream codec-only processes; optional Tela native Wan encode/decode; output MP4 |
| Recovery | Immutable job manifest, prepared/sampled completion markers, resume from latest completed Euler step |

The grouped FP4 kernel reuses Tela's existing non-TMA SM120 FP4 MMA body;
a compact prefix schedule maps CTAs to independent expert GEMMs instead
of starting one underoccupied GEMM per expert. Input quantization, SwiGLU7
and scatter remain separate kernels. Grouped is **not** a single fused MoE
kernel, and its arithmetic/quality/performance remain unverified.

## Build from the pinned source

Pinned Tela: 29c3e3c409b9ad035fcbc46abf983beafbc3ade6
Pinned MAGI-2: bb7cae9e853ea0e598c585470ec6cc4bbeffaffe
Community wrapper reference: d24a32aa1eb78e134819a9fda1929795a2cef6a9

Use Linux x86-64, NVIDIA RTX PRO 6000 Blackwell 96 GB, CUDA Toolkit 12.8+
(CUDA 13 recommended), CMake 3.28+, Ninja, C++20 host compiler as required
by Tela. Follow upstream dependencies and installation instructions. Obtain
the community NVFP4 transformer checkpoint (272.25 GB / 253.55 GiB) and the official separate
encoder, VAE, Turbo and audio assets under their own terms. This package
contains no weights, CUDA binaries or proprietary credentials.

```bash
git clone https://github.com/sfumato-ai/tela.git
cd tela
git checkout 29c3e3c409b9ad035fcbc46abf983beafbc3ade6
git apply /absolute/path/to/tela-magi2-unified.patch
bash native/tools/magi2/build_magi2.sh
```

The separate MAGI-2 upstream checkout/codec Python environment must meet its
pinned requirements (including transformers==5.17.0, FFmpeg and ffprobe).
Do not install original 482B PyTorch transformer weights just to run the IO
bridge; its native index is supplied separately.

## Recommended first source-run profile (illustrative, not verified)

```bash
python native/tools/magi2/bridge.py run \
  --upstream /models/MAGI-2-source \
  --checkpoint-root /models/magi2-codecs \
  --config /models/MAGI-2-source/configs/magi2.json \
  --native-bin ./build-magi2/tela-magi2-forward \
  --index /models/MAGI-2-NVFP4/model.safetensors.index.json \
  --profile pro6000 \
  --prompt "A quiet pottery studio, soft window light, static camera" \
  --seconds 5.2 --fps 12.5 --width 848 --height 480 \
  --workdir ./magi2-job --output ./magi2.mp4
```

Custom geometry is an experimental wrapper-comparison path; remove
`--width --height` for the official 540p 16:9 default (896x512).
Add `--first-frame /path/image.png` or `--references /path/refs.json`.
The bridge preserves upstream prompt/codec conditioning and AV generation.

Profile `pro6000` selects native expert + dense FP4, group size 16,
expert chunk 256, pinned prefetch, 32 GiB expert cache, 32 GiB admission
reserve and full attention. It is a proposed tuning point, NOT a measured
optimum. To lower memory consumption, use `--profile reference` and
explicitly set `--native-fp4 --dense-fp4 --prefetch --expert-group 8
--expert-chunk 128 --row-chunk 512 --cache-gib 8`. The reference profile
with no flags uses BF16 compute; it can stream BF16 or NVFP4 storage.
The latter may be slow but is an independent fallback path.

`--video-window-rows 4096 --video-anchor-tiles 16
--full-attention-every 4` enables an experimental approximate **video-only**
local window. Audio, text, references and locked first-frame tokens remain
globally connected in both query and key directions. This is not the official
Sol-Attn algorithm, and these switches may change quality; leave off unless
evaluating explicitly. Full attention is the default including in pro6000.

Optional `--liteca` enables the new mHC-aware low-rank timestep cache. It is
independent from weight residency and sparse attention; read LITECA.md
for exact constraints and controls. It remains disabled by default. See ADVANCED.md for the new optional
`--sol-attn`, `--fp4-attn`, `--spectral`, `--roofline`, and
`--fused-experts` implementations. None is enabled implicitly.

If interrupted, reissue the same command with `--resume`; a different
output filename is allowed but all request inputs, options, and index/shard
identities must match. Step files are saved in the job directory; no remote
service is called. Use `--no-step-checkpoints` before starting a job to
avoid step IO. A stale partial file is never selected as a completed step.

### Optional native Wan2.2

Convert only your official local Wan2.2 state dict (weights_only loading):

```bash
python native/tools/magi2/convert_wan.py \
  /models/magi2-codecs/vae/Wan2.2_VAE.pth /models/wan2.2-tela.safetensors
```

Add `--wan-bin ./build-magi2/tela-magi2-wan
--wan-weights /models/wan2.2-tela.safetensors` to use native Wan2.2
encode and full teacher decode. This changes the decoder from Turbo if
Turbo is configured, so it is **not a quality-equivalent speed switch**.
Optionally set `--wan-tile 512` for spatial tiled processing (also
quality-dependent). The default remains official Turbo-VAED, appropriate
for first comparison. Native Wan and the denoiser are separate processes.

## Memory and throughput reality

The 96 GB card cannot hold the ~272.25 GB (253.55 GiB) packed transformer weights. GPU expert residency,
CPU RAM/page cache, pinned transfers and SSD throughput are central.
384–512 GB system RAM and fast local NVMe are useful target-system
recommendations, not measured minimums. Budget additional disk for codecs,
checkpoint shards, a separate build, intermediate tensors and step files.
The cache cap limits only its own packed expert weights, and the reserve is an
admission check, not a guarantee of overall peak VRAM. Use lower settings for
longer sequences and many references.

Because a normal-length clip may route to nearly all experts, an optimistic
streaming lower bound illustrates the challenge: 16 steps of ~272 GB with
32 GiB resident can still involve several TB of transfers. At 32 GB/s
effective transfer rate the transfer cost alone is about two minutes;
at 7 GB/s cold disk rate it can be substantially longer. These are rough
arithmetic scenarios, not measurements. Actual active experts, effective PCIe
and disk bandwidth, compute overlap, and codecs determine end-to-end latency.

## External comparison, not this fork's results

The [community NVFP4 checkpoint / ComfyUI wrapper](https://huggingface.co/mesmertech/MAGI-2-NVFP4)
reports one RTX PRO 6000 96 GB, SSD streaming, FP4 storage with BF16 math,
848x480 at 12.5 fps, 16 steps, Qwen BF16: 8m47s for 5.2 seconds and
13m29s for 10 seconds. Transformer weights are 272.25 GB / 253.55 GiB,
excluding the encoder and codecs. This is the comparison workload, not a
Tela measurement. The [vLLM MAGI-2 day-zero report](https://vllm.ai/blog/2026-12-29-magi2-day0)
reports 89.41 GiB as peak per worker across eight B300 GPUs; its end-to-end
Sol-Attn comparison uses eight RTX PRO 6000 Server Edition GPUs. Neither is
evidence for single-card Tela performance.

## Validation status

Prior M0 only: CPU model metadata / routing checks and independent decode
of a real 128x512 packed expert tile matched with max abs diff 0.
**Not performed for this release:** compiling, CUDA parity, generation,
quality, VRAM, timing, or comparison against ComfyUI. No binary or MP4 is
provided. The user asked not to test during development. The code and
proposed profile are experimental and must not be represented as a verified
running release or a 2–3 minute achievement.

See M0 README and original licenses for provenance. MAGI-2's model license
requires separate written permission for commercial use; Tela BUSL-1.1 and
codec/third-party licenses apply. This is private research source, not an
official Tela/Sand.ai release.
