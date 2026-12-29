# MAGI-2 mHC-aware LiteCa (experimental, optional)

This is a real model-specific **source implementation** inside the Tela
MAGI-2 native backend, not the pre-existing H3 AdaLN adapter renamed. It
reuses Tela's existing LiteCa PCA/Gram factorization, anchor selection,
residual reconstruction kernels, RMS Jacobian, and bounded ridge correction.
The method is adapted to MAGI-2's observed token-dependent hyperconnections,
so it is not a claim of exact equivalence to the original paper or H3.

No compilation, unit/GPU test, generation, quality or timing measurement
has been done for this revision (per user request). Default is **OFF**,
including the pro6000 profile. Full native inference remains the fallback.

## Algorithm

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

## Use

Run the unified deployment command from `RELEASE.md`, then add:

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

## Storage and limitations

For the approximate 848×480/5.2 s example, the generated sequence is around
27k video rows plus audio. Width is 4×6144 elements. Rank-2 history and scratch
estimate: (N \times 24576 \times 24) bytes, about 15 GiB (plus small
metadata and projection scratch). This is an estimate, not peak VRAM. It may
reduce the resident expert cache budget. The original LiteCa compression
results are properties of its tested models, not measurements of this fork.

Step checkpoints save latents only; on resume this online cache discards its
old basis/history and warms up again, or uses full forwards if too few steps
remain. An approximate resumed result need not bit-match the uninterrupted
LiteCa run. Complete full final anchors still execute. Native Qwen3.5, EAR and
Turbo porting is not part of this change.

References: [LiteCa paper](https://arxiv.org/abs/2612.06318),
[Tela implementation](https://github.com/sfumato-ai/tela), and the pinned
MAGI-2 sources. Tela's H3-reported 1.70–1.88× DiT speedup and the LiteCa paper's
90–99% feature-cache reduction are external reports, not numbers for MAGI-2.
