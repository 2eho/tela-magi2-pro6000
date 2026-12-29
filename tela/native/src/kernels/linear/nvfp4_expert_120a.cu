#include "kernels/linear/nvfp4_expert.h"
#include "kernels/linear/nvfp4_quant_common.cuh"

namespace tela::linear::nvfp4::detail {
namespace {

// One thread supplies exactly one 16-value block to Tela's ordinary 4/6
// scale search. Row scales remain independent, including padding rows.
template<bool Gate, int Cols>
__global__ void __launch_bounds__(Cols / k_block_elems)
    expert_rows_kernel(const __nv_bfloat16* __restrict__ src, const int2* __restrict__ map,
                       int rows, int stride, std::uint8_t* __restrict__ codes,
                       std::uint32_t* __restrict__ scales, float* __restrict__ scale2) {
  constexpr int threads = Cols / k_block_elems;
  static_assert(threads % 32 == 0 && k_block_elems == 16);
  __shared__ float smem[threads / 32];
  const int row = blockIdx.x, block = threadIdx.x;
  const int token = map[row].x;
  float v[16]{};
  if (token >= 0) {
    const auto policy = l2::policy<l2::Evict::first>();
    constexpr int width = Gate ? 2 * Cols : Cols;
    load_block16<false>(Input::plain, src, nullptr, nullptr, Gate ? row : token,
                        block * 16, width, policy, v);
    if constexpr (Gate) {
      float up[16];
      load_block16<false>(Input::plain, src, nullptr, nullptr, row, Cols + block * 16,
                          width, policy, up);
      // Keep the explicit BF16 rounding point from the unfused path.
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const float g = fminf(v[i], 7.f);
        const float u = fminf(fmaxf(up[i], -7.f), 7.f);
        const float y = g * (1.f / (1.f + expf(-1.702f * g))) * (u + 1.f);
        v[i] = __bfloat162float(__float2bfloat16_rn(y));
      }
    }
  }
  const float amax = kernels::block_reduce_max<threads, false>(block16_amax(v), smem);
  const float s2 = global_scale_from_amax(amax);
  if (block == 0) scale2[row] = s2;
  auto* dst = codes + std::size_t(row) * (Cols / 2) + block * 8;
  const auto sf = quantize_block16_4over6(v, s2, dst);
  store_packed_sf4(sf, block, threads, row, rows, stride, scales);
}

}  // namespace

void launch_expert_rows_120a(ExpertInput op, const __nv_bfloat16* src, const int2* map,
                              const Coded& out, cudaStream_t stream) {
  auto* codes = static_cast<std::uint8_t*>(const_cast<void*>(out.codes));
  auto* scales = reinterpret_cast<std::uint32_t*>(const_cast<std::uint8_t*>(out.block_scale));
  auto* scale2 = const_cast<float*>(out.scale);
  if (op == ExpertInput::gather)
    expert_rows_kernel<false, k_gather_cols><<<out.rows, k_gather_cols / 16, 0, stream>>>(
        src, map, out.rows, out.scale_stride, codes, scales, scale2);
  else
    expert_rows_kernel<true, k_swiglu7_cols><<<out.rows, k_swiglu7_cols / 16, 0, stream>>>(
        src, map, out.rows, out.scale_stride, codes, scales, scale2);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace tela::linear::nvfp4::detail
