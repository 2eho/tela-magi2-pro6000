# MAGI-2 Base 482B 单卡音视频 LiteCa

这个实验在 Tela 的原生 MAGI-2 采样器内同时预测视频和音频。默认仍全算。之前的 [hybrid-step2](LITECA.md) 在跳步时沿用上次视频速度，本页的音视频档位都使用预测的视频速度。

## 运行

按 [单卡采样说明](G4-482B.md) 准备 Linux、NVFP4 权重、原模型配置、输入及对应清单。每个准备好的目录内已有 `input.safetensors` 和 `manifest.json`。从仓库根目录在 Bash 中执行，按实际位置设置 CFG、INDEX 和 INPUT。

```bash
cd tela
cmake -S native -B build-g4-av -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120 -DTELA_MAGI2_EXPERIMENTAL=ON -DTELA_TESTS=OFF
cmake --build build-g4-av --target tela-magi2-forward --parallel 12
CFG=/models/MAGI-2-source/configs/magi2.json
INDEX=/models/MAGI-2-NVFP4/model.safetensors.index.json
INPUT=./prepared
python3 -B native/tools/magi2/resident.py \
  --config "$CFG" --index "$INDEX" --native-bin ./build-g4-av/tela-magi2-forward \
  --preset grouped-av --placement suffix --experiment av-step2-mix \
  --record placement-mix.json --job "$INPUT" mix.safetensors
```

- 预检时加 `--dry-run`。可重复传入同网格、同音频行数、同锁定前缀长度的 `--job`，输出文件和计时记录必须各用新路径。下方的速度档另测了同进程连续两条。
- 删除 `--experiment av-step2-mix` 可测相同布局下的全算。换成 `--experiment av-step2` 可测双路直接预测。避免在同一进程混用档位。
- 两种实验都使用步号权重、秩 1、两个历史锚点、末两步全算。视频和音频的预测误差门限分别为 0.15、0.20，不会连续跳过两步。`av-step2-mix` 将预测和上次全算的音频速度各取一半。它不处理解码后的音轨。
- 查看日志中的 `gate basis ready`、`active rows`、`forecast, transformer skipped` 和末尾总计。内存不足或预测误差过大可能全算。测速时可加 `--require-skip`，普通任务省略。退出采样器后再按输入清单解码。
- 脚本读取 [pro6000.json](tela/native/tools/magi2/pro6000.json)。运行中按阶段复用 LiteCa 缓冲区，完整计算只保留旧锚点拟合所需的采样行。权重传输合并相邻且已激活的专家，保留各自尺度。对照与实验都启用常驻的压缩 MLP 权重和主存文件页刷新。

## 速度优先

将上面示例中的 `--preset grouped-av --placement suffix --experiment av-step2-mix` 换成 `--preset speed --placement suffix`。不要同时传入 `--experiment`。如果要连续处理多条同布局任务，把它们作为多组 `--job` 一起传入，避免每条重复加载权重。

`speed` 展开为 `grouped-av` 和 `av-speed`。这项实验采用 3 步预热、3 步刷新间隔，允许连续预测两步，最后两步全算。视频和音频预测误差门限分别放宽到 0.30 和 0.45，音频按 0.5 混合。仍保留 16 次更新，实际跳过的计算由预测误差检查决定。没有启用降分辨率的 Spectral Tracing。不要用下面两个旧档位的数据估计这个档位的画面质量。

### 同进程连续两条实测

2026-12-29，单张 RTX PRO 6000 Blackwell Server Edition。与[社区版、Tela 全算](G4-482B.md#同卡实测)使用相同输入和种子 42。848 × 480，12.5 fps，65 帧，40 层，全注意力。一次启动 `resident.py`，用两个 `--job` 重复同一输入，分别写到两个新文件。测试加了 `--require-skip` 来确认跳步生效。

| 采样耗时 | 社区版 | Tela 全算 `grouped` | Tela + LiteCa `speed` |
| --- | ---: | ---: | ---: |
| 追加主存分片 | 262.62 秒 | 262.62 秒 | 294.36 秒 |
| 扣除上述准备后，至首条第 16 步 | 962.94 秒 | 561.23 秒 | 425.32 秒 |
| 首条合计 | 1,225.56 秒 | 823.85 秒 | **719.68 秒** |
| 同进程第二条 | 未测 | 243.48 秒 | **154.35 秒** |

- **首条**从准备主存计到第 16 步同步结束。差值按未舍入的记录计算。Tela 全算比社区版省 401.71 秒（32.8%），速度档比 Tela 全算省 104.18 秒（12.6%）。速度档相对社区版共省 **505.88 秒（41.3%）**。
- **第 2 至 16 步**不含装载和首步。首条的这段耗时依次为 378.43、228.13、137.69 秒。速度档比社区版减少 63.6%。
- **第二条**取两次第 16 步结束时间之差，复用权重。速度档比 Tela 全算省 **89.13 秒（36.6%）**，加速比为 1.58 倍。
- **跳步记录**显示，速度档两条都保留 16 次更新，各在第 7、8、10、11、13、14 步用预测替代完整前向，实际运行了 10 次 Transformer。两次输出的潜变量逐元素一致，未测该档与全算的音画质量差异。
- **权重准备**均从主存已有 11 个分片开始。社区版与 Tela 全算共用一次 12 个分片的准备时间，分别计入首条。速度档另装 13 个分片，主存共 24 层，显存常驻 12 层，实测峰值显存 93.26 GiB。三档按顺序测量，权重分布、专家计算和云盘状态会影响用时。
- **逐步复核**可查[社区版与 Tela](benchmarks/g4-native.csv)及[速度档](benchmarks/g4-av-speed.csv)。前者的累计时间从采样进程启动算起，后者从启动准备主存的脚本算起。首条第 2 至 16 步耗时均取第 16 步与第 1 步的累计时间之差。均不计下载、编码、解码、封装和采样进程退出。

## 预装权重的单条对照

2026-12-29，一张 RTX PRO 6000 Blackwell Server Edition，系统内存约 177 GiB，848×480，12.5 fps，65 帧，种子 42，无锁定首帧。40 层，全注意力，16 次更新。下表为同一预处理输入、同一测试二进制、同一权重布局的串行测量。计时从各采样进程启动到第 16 步同步结束，含首步和逐步检查点，不含提前准备的主存及显存权重、编码或解码。

| 档位 | 跳过的完整前向计算 | 耗时 | 节省时间 | 峰值显存 | 视频 / 音频潜变量相对 L2 差 |
|---|---|---:|---:|---:|---:|
| grouped-av 全算 | 无 | 250.10 秒 | — | 88.83 GiB | 0 / 0 |
| av-step2 | 9、12 | 223.24 秒 | 10.74% | 93.85 GiB | 8.63% / 4.31% |
| av-step2-mix | 8、11、14 | 207.59 秒 | 17.00% | 93.85 GiB | 11.02% / 4.25% |

- 两档相对全算的解码 RGB 峰值信噪比分别为 34.20、32.16 dB，在压缩成 MP4 之前测量。相似度不等于画质评分。只覆盖一个输入，不保证其他动作、对白或分辨率得到同样结果。
- 预装测速使用进程间共享的 12 层显存权重。上方命令是独立构建，启动时会自行装载权重。独立版复用主存中的 23 个分片，新载入 1 个，并重新装载 12 层显存权重。实测至首步 330.27 秒，至第 16 步 513.64 秒，峰值显存 93.26 GiB。它与 av-step2-mix 预装实验的最终张量逐元素一致。此前混合版同进程第二条用时 197.93 秒，内存布局和计时条件不同。
- 36 个路由层中，24 层在主存，约占 167 GiB。主存安置前检查另留 5 GiB，可回收文件页约 3.24 GiB，每 0.37 秒触碰一次。12 层显存权重占 81.02 GiB，另有 1,944 MiB 压缩 MLP。此设置的显存和主存余量均很小。不要同时驻留编码器或解码器。更换输入形状、硬件或并发数时先重新核算。
