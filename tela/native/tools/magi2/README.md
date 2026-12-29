# MAGI-2 native backend — M0 host contract
> Historical host-only M0 documentation. See RELEASE.md for current source.

This is an experimental first implementation **inside Tela**, not a runnable
MAGI-2 image/video backend and not a performance claim. It adds a standalone
C++20 inspector and host reference tests without changing any H3 or existing
render paths. No model weights are bundled.

## Target

Single NVIDIA RTX PRO 6000 Blackwell (96 GB), using MAGI-2 Base (not Preview or
hosted 2.5). Start with a 5.2-second, 848x480, 12.5 fps, 16-step T2V or I2V
request matching the existing wrapper benchmark; subsequently target the
official 896x512/1280x720 resolutions. Keep generation and audio quality as a
separate test from speed. The suggested 2–3 minute latency is a research goal,
not an achieved estimate.

## Pinned inputs

| Component | Revision |
|---|---|
| [Tela](https://github.com/sfumato-ai/tela) | `29c3e3c409b9ad035fcbc46abf983beafbc3ade6` |
| [Sand.ai MAGI-2](https://github.com/SandAI-org/MAGI-2) | `bb7cae9e853ea0e598c585470ec6cc4bbeffaffe` |
| [ComfyUI-MAGI2Wrapper](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper) | `d24a32aa1eb78e134819a9fda1929795a2cef6a9` |
| [BF16 index](https://huggingface.co/sand-ai/MAGI-2/resolve/main/model.safetensors.index.json) | verify against metadata checksum in handoff |
| [NVFP4 index](https://huggingface.co/mesmertech/MAGI-2-NVFP4/resolve/main/model.safetensors.index.json) | verify against metadata checksum in handoff |

## What was implemented

- A model contract parser validated against the released JSON config and both
  checkpoint index files. It verifies critical attention projections, dense
  MLPs, all 36 routers and 72 expert banks and the NVFP4 auxiliary scale entries.
  Index inspection is not tensor-byte or complete model verification. Actual shard-4 headers also verify layer-2 bank/router shapes, dtypes and bytes for BF16 (4 tensors) and NVFP4 (10 tensors).
- A CPU oracle for sigmoid top-k expert selection: bias affects expert choice
  only, the **unbiased** scores are L1-normalized and multiplied by 5.16. It
  groups routes stably for a future grouped GEMM and scatter-add. Tie ordering is
  deterministic for this oracle; the original PyTorch tie order is unspecified.
- Stable video/audio/text permutation and inverse, with invalid-tag checks.
- A one-expert, packed NVFP4 layout normalizer (no BF16 expansion). The community
  checkpoint stores even columns in the **high nibble** and swizzled scales in
  128-row x 4-block tiles; Tela's primitive pairs even columns in the low nibble.
  Normalization flips the nibbles and converts the block-scale array to logical
  row-major order. This is an intermediate layout, not yet a native CUTLASS
  operand. A scalar CPU decoder verifies signs, values and scales. An independently decoded 128x512 slice of the actual W_gate_up expert (65,536 values) passed with zero maximum absolute difference.
- An isolated CMake target, `tela_magi2_contract`, inspector executable
  `tela-magi2-inspect`, and CPU test target `test_magi2_contract`. The host test
  script works without CUDA and does not download anything. The separate optional developer script fetches only bounded ranges, never a full model shard.

## Reproduce host checks

From a Tela checkout with the patch applied:

```bash
bash native/tools/magi2/test_host.sh
bash native/tools/magi2/test_host.sh /path/to/MAGI-2/configs/magi2.json \
  /path/to/base-index.json /path/to/nvfp4-index.json
```

To reproduce the real header and real expert slice verification (non-commercial use, upstream license applies):

```bash
python3 native/tools/magi2/fetch_reference.py /tmp/magi2-meta --tile
bash native/tools/magi2/test_host.sh /path/to/MAGI-2/configs/magi2.json \
  /tmp/magi2-meta/base-index.json /tmp/magi2-meta/nvfp4-index.json \
  /tmp/magi2-meta/base-layer2-header.json /tmp/magi2-meta/nvfp4-layer2-header.json \
  /tmp/magi2-meta/real-expert-tile.bin
```

With a configured full Tela CUDA build, the new targets are
`tela-magi2-inspect` and `test_magi2_contract`. Full CMake configuration and
GPU runtime have not been tested in this CPU-only environment.

## Correctness requirements before GPU optimization

The published config is 40 layers/36 MoE layers, 16 expert heads with 256 experts
per head, 8 selected per token/head. The 6144 model hidden channels are
projected to **8192** before routing: the routed expert input is 512 channels,
not 384. Each routed expert has gate/up [4096,512] and down [512,2048]
logical weights. Grouped expert compute must preserve clamped SwiGLU7,
unbiased normalized routing, FP32 weighted accumulation, and the four mHC
residual streams. Attention uses 64 query heads / 8 KV heads, sinks, RoPE and
modality-specific projections. Audio uses the common model sequence but its own
shift schedule. Do not reuse H3-specific model internals as if equivalent.

## Implementation sequence

M1 — Native BF16 single-layer oracle: validate real safetensor headers/dtypes
and all required tensor shapes; integrate Tela tensor and memory primitives;
implement mHC, attention sinks, modal projections, expert routing, SwiGLU7,
shared experts, and post adapters. Compare each boundary to pinned upstream
or wrapper on representative real inputs, including bias and mHC.

M2 — Single-device baseline: stream all 40 layers with reusable bounded pinned
buffers; integrate Qwen3.5-27B, Wan2.2 and epsilon-ar audio VAE / Turbo decoder
adapters; validate 16 Euler steps (video/audio shifts 7/3), first-frame and
text inputs and final AV duration. Use official T2V and I2V samples. No model
server route until full inference is actually functional.

M3 — Native NVFP4: verify packed layout against real one-expert tensor
header/payload slices, add a Tela kernel adapter or grouped FP4 implementation
on SM120, quantize the input activations for the native FP4 route, use a BF16
fallback with explicit status, and compare the routed and final output. Fuse
gate/up and down only after numerical parity. Measure each gain individually.

M4 — Memory scheduling: use a stable resident subset and pinned host-transfer
ring. Profile SSD/PCIe traffic, prefetch wait, compute and decode rather than
blind LRU (a sequential full-model scan can thrash). Test cold/warm runs with
96 GB VRAM; use as much installed RAM as is available, prioritizing packed
weights. 384–512 GB system RAM would be useful if aiming to retain most of
the 272 GB NVFP4 weights plus other modules; this is a testing suggestion,
not a hard minimum. Compare 5/10s, 12.5/25 fps, and different reference sizes.

M5 — Sparse attention and caching: validate separately against dense
attention, preserving special audio/text/reference blocks. Enable only if
video and audio alignment remain acceptable across controlled prompts.

Start with **one** change per benchmark. Record GPU type, driver, CUDA,
checkpoint, route precision, CPU RAM, disk, seed, requested/output resolution,
duration, fps, step count, cold/warm flag, actual step times, total latency,
peak GPU/RAM and input bytes. The comparison baseline is published by
[mesmertech](https://huggingface.co/mesmertech/MAGI-2-NVFP4) (5.2s example
8m47s on RTX PRO 6000 96 GB with the wrapper), not our result. Use
[vLLM-Omni's published MAGI-2 tests](https://vllm.ai/blog/2026-12-29-magi2-day0)
for methodological references, not single-card speed extrapolation.

## Licensing

This patch modifies Tela and implements a MAGI-2-specific adapter for private
non-commercial development. Tela's BUSL-1.1 and MAGI Model Community License
Agreement v1.0 remain applicable; upstream model/codec weights retain their
own separate terms. The MAGI license requires separate written permission
for commercial use and restricts use of outputs to train other models.
No affiliation or official endorsement is claimed. See the supplied notices
and upstream licenses before redistribution or production use.
