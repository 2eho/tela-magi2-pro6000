#include "common/test_support.h"
#include "common/gpu_support.h"
#include "kernels/linear/blas.h"
#include "kernels/linear/nvfp4_expert.h"

#include <cstdint>
#include <random>
#include <vector>

namespace {
using B = __nv_bfloat16;
namespace nv = tela::linear::nvfp4;
using nv::ExpertInput;
using test_gpu::DeviceBuf;

__global__ void reference_rows(const B* src, B* dst, const int2* map, int cols, bool gate) {
  const int row = blockIdx.x;
  const int token = map[row].x;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    B v = __float2bfloat16_rn(0.f);
    if (token >= 0 && !gate) v = src[token * cols + c];
    if (token >= 0 && gate) {
      const int i = row * 2 * cols + c;
      const float g = fminf(__bfloat162float(src[i]), 7.f);
      const float u = fminf(fmaxf(__bfloat162float(src[i + cols]), -7.f), 7.f);
      v = __float2bfloat16_rn(g * (1.f / (1.f + expf(-1.702f * g))) * (u + 1.f));
    }
    dst[row * cols + c] = v;
  }
}

void compare_rows(int rows, ExpertInput op) {
  const bool gate = op == ExpertInput::swiglu7;
  const int cols = gate ? nv::k_swiglu7_cols : nv::k_gather_cols;
  const auto n = std::size_t(rows) * cols;
  const auto bytes = nv::coded_bytes(tela::linear::Input::plain, rows, cols);
  std::mt19937 rng(9281 + rows);
  std::uniform_real_distribution<float> value(-12.f, 12.f);
  std::vector<B> source(n * (gate ? 2 : 1));
  for (auto& x : source) x = __float2bfloat16_rn(value(rng));
  std::vector<int2> map(rows);
  for (int i = 0; i < rows; ++i)
    map[i] = make_int2(i % 7 == 3 ? -1 : (i * 31 + 3) % rows, i);
  DeviceBuf<B> input(source), tmp(n);
  DeviceBuf<int2> indices(map);
  DeviceBuf<std::uint8_t> old_codes(bytes), new_codes(bytes);
  // Compare the allocation including alignment gaps, with identical sentinels.
  CUDA_CHECK(cudaMemset(old_codes.ptr, 0x5a, bytes));
  CUDA_CHECK(cudaMemset(new_codes.ptr, 0x5a, bytes));
  reference_rows<<<rows, 256>>>(input.ptr, tmp.ptr, indices.ptr, cols, gate);
  CUDA_CHECK(cudaGetLastError());
  auto a = nv::quantize(tela::linear::Input::plain, tmp.ptr, rows, cols, old_codes.ptr, nullptr);
  auto b = nv::quantize_expert_rows(op, input.ptr, indices.ptr, rows, new_codes.ptr, nullptr);
  check::require(a.rows == b.rows && a.cols == b.cols && a.scale_stride == b.scale_stride,
                 "different packed expert layout");
  check::require(old_codes.download() == new_codes.download(), "different expert values or scales");
}
}  // namespace

int main() {
  return test_gpu::run("magi2_expert_rows", [] {
    if (!tela::linear::device_has_fp4()) throw check::Skip{"requires native FP4"};
    for (int rows : {1, 4, 63, 128, 257, 4097}) {
      compare_rows(rows, ExpertInput::gather);
      compare_rows(rows, ExpertInput::swiglu7);
    }
  });
}
