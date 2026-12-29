#pragma once
#include "models/magi2/contract.h"
#include <cuda_runtime_api.h>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
namespace tela {
class Safetensors;
}
namespace tela::models::magi2 {
// Experimental single-device transformer. The caller supplies already prepared
// AV latents, text features, positions, modalities and diffusion time features;
// encoders, sampler and final AV codecs are outside this interface.
// input/output arrays are device memory, modality is host memory; one CUDA stream.
// Supports official BF16 or community NVFP4 checkpoint storage, with BF16
// matrix multiply after streaming dequantization by default. The optional
// native_experts_fp4 route uses Tela native FP4 kernels for routed experts; dense FP4 is a separate opt-in.
struct ForwardInput {
  int rows{}, valid{};
  const float* latents{};       // [rows, max(video_channels,audio_channels)]
  const float* text{};          // [number of TEXT rows, text_channels], in input row order
  const float* coords{};        // [rows, 9+(multimodal_rope?1:0)]
  const float* time_features{}; // [rows,time_channel_dim]
  std::span<const std::uint8_t> modality; // 0=video,1=audio,2=text; valid rows first
};
struct ForwardOptions {
  int row_chunk=1024;           // transient dense activations
  int expert_group_size=1;     // grouped SM120 native NVFP4 jobs, 1..32
  int expert_chunk=1024;        // gather/scatter rows per expert call
  bool verbose=true;
  // Resume from completed Euler steps; checkpoint callback receives the
  // complete current device latent array after that step has synchronized.
  int start_step=0;
  std::function<void(int,const float*,std::size_t,cudaStream_t)> on_step;

  // Approximate local video attention, zero = full. Only for the prepared
  // sampler (video prefix and locked first frame supplied by SampleCounts).
  // Fixed two-stage Tela Spectral Tracing. Native DCT crop/lift of generated
  // video only; retain audio/text/reference latents and the original grid at end.
  float spectral_scale=0.f;
  int spectral_switch_step=4;
  int grid_t=0,grid_h=0,grid_w=0;
  bool fp4_attention=false; // native Tela NVFP4 GQA for generated video queries
  bool adaptive_attention=false; // Sol-style online centroid routing + pooled tail
  float adaptive_tau=1.f;
  int adaptive_local_tiles=1;
  int adaptive_warmup_steps=2;
  int adaptive_tail_steps=2;
  int adaptive_min_rows=8192;
  int video_window_rows=0;
  int video_global_stride_tiles=0; // optional periodic global video anchors
  int full_attention_every=4; // keep every Nth transformer layer full

  // Experimental MAGI-2 mHC-aware adaptation of Tela LiteCa. Opt-in only.
  bool liteca=false;
  bool liteca_require_skip=false; // Benchmark-only. Fail instead of completing a no-skip run.
  bool liteca_hybrid=false;  // Keep hidden-state corrections for audio only, reuse last full video velocity.
  bool liteca_step_clock=false; // Shared Tela step weights for fitting and prediction.
  std::uint64_t dense_cache_bytes=0; // Persistent, packed non-MoE MLPs only.
  bool liteca_phase_io=false;   // Rebuild compact input after the layer loop to save VRAM.
  int liteca_tail=1;        // Always compute at least the final step.
  float liteca_audio_mix=1.f; // Audio forecast contribution in hybrid or phased mode.
  int liteca_warmup=4;  // observe real full steps before constructing gate basis
  int liteca_refresh=3; // maximum scheduled interval between full steps
  int liteca_rank=2;    // 1..3 aggregate correction banks
  int liteca_max_skip=1; // consecutive forecast steps, 0 = never skip
  float liteca_video_error=0.15f; // max observed relative velocity RMS error
  float liteca_audio_error=0.10f;
  std::uint64_t liteca_cache_bytes=std::uint64_t(24)<<30;
  bool layer_cache = false;  // Stage whole expert banks within expert_cache_bytes before sampling.
  bool group_quant = false;  // Quantize independent rows from a whole expert group in one launch.
  int lookahead_heads = 0;  // Stage this many complete MoE heads while attention is running.
  bool native_dense_fp4=false; // aligned packed dense matrices, Blackwell only
  bool native_experts_fp4=false; // explicit experimental opt-in, Blackwell only
  bool fused_expert_io=false; // one group gather/SwiGLU/scatter + deterministic pair combine
  bool roofline_streaming=false; // group-aware Tela ring planner + coalesced packed IO
  double assumed_pcie_gbps=32.0; // user-supplied effective transfer estimate, not a measured rate
  double assumed_fp4_tflops=120.0; // effective expert compute estimate, not hardware peak
  bool prefetch_experts=false; // explicit experimental opt-in, two device slots
  std::uint64_t expert_cache_bytes=0; // opt-in persistent packed FP4 expert cache, stable admission
  std::uint64_t cache_reserve_bytes=std::uint64_t(32)<<30; // free VRAM headroom for other allocations
};
// The entire transformer forward, not a diffusion sampling loop.
// output is caller-allocated [rows,max(video_channels,audio_channels)] float32.
// The function blocks at completion. Route assignments remain on device; streamed expert scheduling uses a compact host count table.
void forward_streamed(const ArchConfig&, const tela::Safetensors&, const ForwardInput&,
                  float* output, cudaStream_t, const ForwardOptions& = {});
// Prepared sequence sampling, identical row order to upstream data_proxy:
// generated video rows, generated audio rows, text and reference rows.
// initial latents include noise and the pre-inserted clean first frame, if any.
// The locked prefix is preserved exactly. No encoder/decoder/sequence builder yet.
struct SampleCounts { int video_rows{}, audio_rows{}, locked_video_rows{}; };
void sample_streamed(const ArchConfig&, const tela::Safetensors&, const ForwardInput& initial,
                     SampleCounts, float* output, cudaStream_t, const ForwardOptions& = {});
// Serial jobs. Release the batch before its model, config and CUDA stream.
class ResidentBatch {
 public:
  ResidentBatch(const ArchConfig&,const tela::Safetensors&,cudaStream_t,const ForwardOptions&);
  ~ResidentBatch();
  void forward(const ForwardInput&,float* output);
  void sample(const ForwardInput&,SampleCounts,float* output);
 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
} // namespace tela::models::magi2
