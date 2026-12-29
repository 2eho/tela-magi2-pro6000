#pragma once
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace tela::models::magi2 {

// Host-side model contract for the released Sand.ai base; no GPU allocations.
struct ArchConfig {
  int layers, hidden, attention_q, attention_kv, attention_head_dim;
  int video_channels, audio_channels, text_channels, residual_streams;
  int expert_heads, experts_per_head, top_k, expert_width, split_width;
  float route_scale;
  std::vector<int> moe_layers, multimodal_layers;
  int inference_steps;
  float video_shift, audio_shift;
  int dense_width, shared_width, modality_width, time_channel_dim;
  bool multimodal_rope;
  int expert_input_width() const { return split_width / expert_heads; }
  int expert_count() const { return expert_heads * experts_per_head; }
};

ArchConfig load_arch(const std::filesystem::path& config);
enum class Format { bf16, nvfp4 };
struct IndexSummary {
  Format format;
  std::uint64_t total_bytes;
  std::size_t tensors, shards, moe_banks, routers;
};
IndexSummary inspect_index(const ArchConfig& arch, const std::filesystem::path& index, Format format);
// Validate the actual safetensors header for one MoE layer, not tensor payloads.
std::size_t inspect_expert_header(const ArchConfig& arch, const std::filesystem::path& header,
                                  int layer, Format format);

// One token/head's reference routing. Bias changes selection, not mixture weight.
struct Route { int expert; double weight; };
std::vector<Route> route_reference(std::span<const float> logits,
                                   std::span<const float> bias,
                                   int top_k, float route_scale);

// Input routing rows in token-major order, top-k slots contiguous.
// Output stays stable within each expert for exact scatter-back addressing.
struct Assignment { std::uint32_t token; std::uint32_t expert; double weight; };
struct ExpertBatch {
  std::vector<Assignment> assignments;
  std::vector<std::size_t> offsets; // size expert_count + 1
};
ExpertBatch group_routes(std::span<const Route> token_routes,
                         std::size_t tokens, int top_k, int expert_count);

// The community MAGI-2 NVFP4 checkpoint stores the even-column code
// in the high nibble and block scales in cuBLAS 128x4 swizzle. Normalize
// one expert matrix without dequantizing weights to BF16 or FP32.
struct PackedExpert {
  std::size_t rows{}, cols{};
  float global_scale{};
  std::vector<std::uint8_t> codes_low_first, scales_row_major;
};
PackedExpert normalize_nvfp4_expert(std::size_t rows, std::size_t cols,
                                     std::span<const std::uint8_t> codes_high_first,
                                     std::span<const std::uint8_t> scales_swizzled,
                                     float global_scale);
// Scalar CPU oracle for checking the normalized packed layout.
float nvfp4_value(const PackedExpert& expert, std::size_t row, std::size_t col);

struct ModalityOrder {
  std::vector<std::size_t> sorted_to_original, original_to_sorted;
  std::size_t sizes[3]{};
};
ModalityOrder sort_modalities(std::span<const std::uint8_t> modality);

} // namespace tela::models::magi2
