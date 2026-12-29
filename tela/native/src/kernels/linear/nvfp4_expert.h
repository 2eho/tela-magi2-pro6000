#pragma once

#include "kernels/linear/linear.h"

namespace tela::linear::nvfp4 {

// Specializations for the two packed expert inputs. Other widths keep the
// ordinary gather, activation and quantization path.
inline constexpr int k_gather_cols = 512;
inline constexpr int k_swiglu7_cols = 2048;
enum class ExpertInput { gather, swiglu7 };

// map[row].x is a valid input token or -1 for a padding row. The SwiGLU
// input consists of contiguous [gate, up] rows in the packed order.
Coded quantize_expert_rows(ExpertInput op, const __nv_bfloat16* src, const int2* map,
                           int rows, void* memory, cudaStream_t stream);

namespace detail {
void launch_expert_rows_120a(ExpertInput op, const __nv_bfloat16* src, const int2* map,
                              const Coded& out, cudaStream_t stream);
}
}  // namespace tela::linear::nvfp4
