# Tela for MAGI-2 Base

[中文说明](开始这里.md) · [Build and run](DEPLOYMENT.md) · [Source changes](CHANGE_SUMMARY.txt) · [CUDA implementation](tela/native/src/models/magi2/forward.cu)

An independent C++20 and CUDA research backend targeting **one NVIDIA RTX PRO 6000 Blackwell with 96 GB of VRAM**. The key question is how to run a transformer whose packed NVFP4 checkpoint alone occupies about 272 GB. The implementation streams groups of experts to the GPU and keeps selected weights resident across denoising steps.

## 25 steps on 96 GB

The [`speed-96g` preset and native kernel changes](G4-SPEED-96G.md) took **208.61 s** on the same input used below. Two warm runs of the previous `speed` build averaged **224.14 s**. That saved **15.53 s (6.93%)** with identical final tensor values. The comparison uses preloaded weights, one tuned run and the same 14 full evaluations and 11 LiteCa predictions. [All five runs](benchmarks/g4-96g-runs.csv) · [Per-step data](benchmarks/g4-96g-steps.csv).

## 25 and 40 step samples

**New jobs default to 25 steps** in [resident.py](tela/native/tools/magi2/resident.py) and [bridge.py run](tela/native/tools/magi2/bridge.py). Pass `--steps 40` for the longer schedule, `--steps 16` for the earlier benchmark or `--steps config` to use the input JSON unchanged. The [default step count](tela/native/tools/magi2/pro6000.json) is independent of the acceleration preset.

These [two original MP4s](https://github.com/2eho/tela-magi2-pro6000/releases/tag/g4-steps-20261229) use Tela + LiteCa with `--preset speed --placement suffix` on one RTX PRO 6000. Same input, seed 42, 848 × 480, 65 frames, 5.20 s. Only the number of sampling steps changed.

| Steps | Full evaluations | LiteCa predictions | Sampling | Decode and export | Video |
| --- | ---: | ---: | ---: | ---: | --- |
| **25 · default** | 14 | 11 | **223.30 s** | 1.46 s | [25 steps · MP4](https://github.com/2eho/tela-magi2-pro6000/releases/download/g4-steps-20261229/magi2-speed-25.mp4) |
| 40 | 19 | 21 | 300.20 s | 1.43 s | [40 steps · MP4](https://github.com/2eho/tela-magi2-pro6000/releases/download/g4-steps-20261229/magi2-speed-40.mp4) |

Each sampler ran in a fresh process with preloaded expert weights. Sampling includes startup and the first step. The decoder loaded once for the batch. These single runs exclude shared setup and text encoding. See the [per-step measurements](benchmarks/g4-speed-steps.csv) and [timing boundaries](G4-LITECA-AV.md#步数对照).

## 16-step baseline on one RTX PRO 6000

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
| How do the 40 transformer layers run at each sampling step? | [Native forward pass](tela/native/src/models/magi2/forward.cu) and [sampler](tela/native/apps/magi2_forward/main.cpp) |
| How are experts selected and packed? | [Host checks](tela/native/tests/cpu/models/magi2_contract.cpp) and [grouped FP4 kernels](tela/native/src/kernels/linear/nvfp4_gemm_120a.cu) |
| How can steps reuse earlier work? | [LiteCa](LITECA.md) and [checkpoint recovery](DEPLOYMENT.md) |
| Which options change the computation? | [Sparse attention, FP4 GQA, spectral sampling and streaming](ADVANCED.md) |

Full attention is the default. Test one approximation at a time. Choose at most one of `--sol-attn`, `--fp4-attn` and a nonzero `--video-window-rows`.

## Reproduce the snapshot

The [bundled tree](tela/) already includes all [35 changed or added files](CHANGE_SUMMARY.txt) relative to [Tela 29c3e3c](https://github.com/sfumato-ai/tela/tree/29c3e3c409b9ad035fcbc46abf983beafbc3ade6). File names in the list are relative to `tela/`. Applying the [unified patch](tela-magi2-unified.patch) to that clean upstream revision reproduces all 1,287 bundled files, including executable permissions. Use the [patch instructions](DEPLOYMENT.md#rebuild-from-upstream) only for a fresh upstream checkout. The [incremental patch](advanced-only.patch) reconstructs the older advanced snapshot from the original LiteCa snapshot. Use the unified patch for current code.

The bundled tree preserves upstream documentation and historical development notes. Use this README and the top-level guides for the current validation status. Original notices are available for [Tela dependencies](tela/THIRD_PARTY_NOTICES.txt) and [MAGI dependencies](MAGI2_NOTICE.txt).
