# Tela for MAGI-2 Base

[中文说明](开始这里.md) · [Build and run](DEPLOYMENT.md) · [Source changes](CHANGE_SUMMARY.txt) · [CUDA implementation](tela/native/src/models/magi2/forward.cu)

An independent C++20 and CUDA research backend targeting **one NVIDIA RTX PRO 6000 Blackwell with 96 GB of VRAM**. The key question is how to run a transformer whose packed NVFP4 checkpoint alone occupies about 272 GB. The implementation streams groups of experts to the GPU and keeps selected weights resident across denoising steps.

## MAGI-2 Base 482B on one RTX PRO 6000

The first sample took **20 min 26 s with the community sampler, 13 min 44 s with Tela and about 12 min with Tela + LiteCa**. The combined preset cut first-run time by **41.3%** versus the community sampler. On the second sample, it saved **89.13 s (36.6%)** over Tela alone.

All three configurations sampled the same 5.20 s clip (848 × 480, 65 frames at 12.5 fps, seed 42) with 40 layers, full attention and 16 updates. Timings exclude downloads, prompt encoding, decoding and muxing.

| Sampling time | [Community](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper/tree/d175746d8b1dec6df2771ec699d4556c76f9d61e) | [Tela](G4-482B.md) | [Tela + LiteCa](G4-LITECA-AV.md) |
| --- | ---: | ---: | ---: |
| First sample including host prep | 1,225.56 s | 823.85 s | **719.68 s** |
| First sample, steps 2–16 only | 378.43 s | 228.13 s | **137.69 s** |
| Second sample in the same process | Not measured | 243.48 s | **154.35 s** |

Each run started with 11 weight shards already in RAM. The first row includes loading the remaining weights. The repeat used the same input and reused the loaded weights. The community sampler and Tela use different arithmetic for experts, and the LiteCa preset changes weight placement. These results compare whole configurations on one input. Speed and output quality can vary.

Use `--preset grouped --placement suffix` for full evaluation or `--preset speed --placement suffix` for video and audio prediction with [resident.py](tela/native/tools/magi2/resident.py). LiteCa is opt-in. It skipped 6 of 16 transformer evaluations in each run. Model weights and codecs are external.

[Community and Tela step log](benchmarks/g4-native.csv) · [Tela + LiteCa step log](benchmarks/g4-av-speed.csv) · [Speed preset and timing details](G4-LITECA-AV.md#速度优先) · [Earlier hybrid preset](LITECA.md)

> [!IMPORTANT]
> **Source available under the original licenses.** The [Tela BUSL-1.1](LICENSE) limits production use. For covered MAGI materials and outputs, the [MAGI Model Community License v1.0](MAGI2_LICENSE.txt) requires prior written authorization for commercial use and restricts training or improving other AI models. Sections III, IV, V.2, VI and Annex 1 apply, including redistribution and acceptable-use rules. See [NOTICE](NOTICE). This independent project has no official affiliation with Sfumato AI or Sand AI.

## Try the CPU checks

Use Linux, Bash and a C++20 compiler. These commands require no GPU, CUDA installation or model download.

```bash
git clone https://github.com/2eho/tela-magi2-pro6000.git
cd tela-magi2-pro6000/tela
bash native/tools/magi2/test_host.sh
python3 native/tools/magi2/bridge.py run --help
```

The test builds an inspector and checks routing, expert grouping, modality order, normalization and NVFP4 packing on synthetic inputs. It exercises no GPU kernels. The [earlier M0 log](M0_ONLY_HOST_VALIDATION.txt) records a separate set of checks with real metadata.

## Build the experimental CUDA targets

From the same `tela/` directory, use Linux x86-64, CUDA Toolkit 12.8 or newer, CMake 3.28+, Ninja and a compatible C++20 host compiler.

```bash
bash native/tools/magi2/build_magi2.sh
```

The script enables `TELA_MAGI2_EXPERIMENTAL` in a separate `build-magi2/` directory. It targets the denoiser, the optional Wan2.2 codec and the checkpoint inspector. The [Python bridge](tela/native/tools/magi2/bridge.py) uses the [upstream MAGI-2 code](https://github.com/SandAI-org/MAGI-2/tree/bb7cae9e853ea0e598c585470ec6cc4bbeffaffe) for prompt encoding and media handling. See the [deployment guide](DEPLOYMENT.md) for external dependencies, disk requirements and a sample request.

## Explore the implementation

| Question | Starting point |
| --- | --- |
| How do the 40 transformer layers and 16 sampling steps run? | [Native forward pass](tela/native/src/models/magi2/forward.cu) and [sampler](tela/native/apps/magi2_forward/main.cpp) |
| How are experts selected and packed? | [Host checks](tela/native/tests/cpu/models/magi2_contract.cpp) and [grouped FP4 kernels](tela/native/src/kernels/linear/nvfp4_gemm_120a.cu) |
| How can steps reuse earlier work? | [LiteCa](LITECA.md) and [checkpoint recovery](DEPLOYMENT.md) |
| Which options change the computation? | [Sparse attention, FP4 GQA, spectral sampling and streaming](ADVANCED.md) |

Full attention is the default. Test one approximation at a time. Choose at most one of `--sol-attn`, `--fp4-attn` and a nonzero `--video-window-rows`.

## Reproduce the snapshot

The [bundled tree](tela/) already includes all [34 changed or added files](CHANGE_SUMMARY.txt) relative to [Tela 29c3e3c](https://github.com/sfumato-ai/tela/tree/29c3e3c409b9ad035fcbc46abf983beafbc3ade6). File names in the list are relative to `tela/`. Applying the [unified patch](tela-magi2-unified.patch) to that clean upstream revision reproduces all 1,286 bundled files, including executable permissions. Use the [patch instructions](DEPLOYMENT.md#rebuild-from-upstream) only for a fresh upstream checkout. The [incremental patch](advanced-only.patch) reconstructs the older advanced snapshot from the original LiteCa snapshot. Use the unified patch for current code.

The bundled tree preserves upstream documentation and historical development notes. Use this README and the top-level guides for the current validation status. Original notices are available for [Tela dependencies](tela/THIRD_PARTY_NOTICES.txt) and [MAGI dependencies](MAGI2_NOTICE.txt).
