// INT8 dot-product scores for the episodic memory (kernel v1).
//
// Layout (all tensors contiguous):
//   queries  float32 [Q, D]
//   keys     int8    [N, D]      row-major, D % 16 == 0
//   scales   float32 [N]
//   out      float32 [Q, N]
//
// Math:
//   score(q, n) = sum_d queries[q, d] * (keys[n, d] * scales[n])
//               = scales[n] * sum_d queries[q, d] * keys[n, d]
//
// The per-row scale is constant along d, so it is applied once, after the
// reduction, instead of once per element.
//
// Mapping: one warp per (query, key row) pair.
//   * lane l handles dims 4l .. 4l+3, then every 128 dims (D = 128 one pass,
//     D = 256 two passes, ...);
//   * each lane loads one 32-bit word (four int8 codes) and one float4 of the
//     query, then does four FMAs into a float accumulator;
//   * the 32 partial sums are reduced with __shfl_down_sync (5 steps);
//   * lane 0 multiplies by scales[n] and writes out[q, n].
//
// This is the correctness-first version. It is bandwidth-bound: the kernel
// reads one byte per key element and never materializes a dequantized copy.
// Tiling to reuse keys across the query batch is a separate, measured step.

#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <limits>

namespace {

constexpr int kWarpSize = 32;
constexpr int kWarpsPerBlock = 4;
constexpr int kThreadsPerBlock = kWarpSize * kWarpsPerBlock;
constexpr int kElemsPerLane = 4;  // one 32-bit word of int8 codes per load

// Extract byte `byte_index` of `packed` as a signed 8-bit integer.
// The mask is required: a plain arithmetic shift would keep the sign bits of
// the neighbouring bytes and turn 128..255 into wrong values.
__device__ __forceinline__ int unpack_signed_byte(int packed, int byte_index) {
  const int raw = (packed >> (8 * byte_index)) & 0xFF;
  return raw < 128 ? raw : raw - 256;
}

// Butterfly reduction with __shfl_down_sync. Only lane 0 ends up with the
// warp total; all lanes must execute the shuffles (the mask requires it).
__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(0xFFFFFFFFu, value, offset);
  }
  return value;
}

__global__ __launch_bounds__(kThreadsPerBlock) void qem_int8_scores_kernel(
    const float* __restrict__ queries,
    const int8_t* __restrict__ keys,
    const float* __restrict__ scales,
    float* __restrict__ out,
    int num_queries,
    int num_keys,
    int dim) {
  const int lane = threadIdx.x & (kWarpSize - 1);
  const int warp = threadIdx.x / kWarpSize;
  const int row = blockIdx.x * kWarpsPerBlock + warp;
  const int query = blockIdx.y;

  if (row >= num_keys || query >= num_queries) {
    return;
  }

  const float* __restrict__ q = queries + static_cast<size_t>(query) * dim;
  const int8_t* __restrict__ k = keys + static_cast<size_t>(row) * dim;

  float acc = 0.0f;
  for (int d = lane * kElemsPerLane; d < dim; d += kWarpSize * kElemsPerLane) {
    // Both loads are naturally aligned: D % 4 == 0 keeps rows 16-byte aligned
    // (the wrapper enforces the stronger D % 16 == 0).
    const int packed = *reinterpret_cast<const int*>(k + d);
    const float4 qv = *reinterpret_cast<const float4*>(q + d);

    acc = fmaf(qv.x, static_cast<float>(unpack_signed_byte(packed, 0)), acc);
    acc = fmaf(qv.y, static_cast<float>(unpack_signed_byte(packed, 1)), acc);
    acc = fmaf(qv.z, static_cast<float>(unpack_signed_byte(packed, 2)), acc);
    acc = fmaf(qv.w, static_cast<float>(unpack_signed_byte(packed, 3)), acc);
  }

  acc = warp_sum(acc);
  if (lane == 0) {
    out[static_cast<size_t>(query) * num_keys + row] =
        acc * __ldg(scales + row);
  }
}

}  // namespace

torch::Tensor int8_scores(
    torch::Tensor queries,
    torch::Tensor keys,
    torch::Tensor scales) {
  TORCH_CHECK(queries.is_cuda() && keys.is_cuda() && scales.is_cuda(),
              "int8_scores: all tensors must be on CUDA");
  TORCH_CHECK(queries.scalar_type() == torch::kFloat32,
              "int8_scores: queries must be float32");
  TORCH_CHECK(keys.scalar_type() == torch::kInt8,
              "int8_scores: keys must be int8");
  TORCH_CHECK(scales.scalar_type() == torch::kFloat32,
              "int8_scores: scales must be float32");
  TORCH_CHECK(queries.dim() == 2 && keys.dim() == 2,
              "int8_scores: expected 2-D queries and keys");
  TORCH_CHECK(scales.dim() == 1,
              "int8_scores: scales must be 1-D [N]");
  TORCH_CHECK(queries.size(1) == keys.size(1),
              "int8_scores: query/key dimension mismatch");
  TORCH_CHECK(scales.size(0) == keys.size(0),
              "int8_scores: expected one scale per key row");
  TORCH_CHECK(queries.is_contiguous() && keys.is_contiguous() &&
                  scales.is_contiguous(),
              "int8_scores: inputs must be contiguous");

  const int64_t num_queries = queries.size(0);
  const int64_t num_keys = keys.size(0);
  const int64_t dim = queries.size(1);

  TORCH_CHECK(dim > 0, "int8_scores: dimension must be positive");
  TORCH_CHECK(dim % 16 == 0, "int8_scores: dim must be a multiple of 16");
  TORCH_CHECK(num_queries <= std::numeric_limits<int>::max() &&
                  num_keys <= std::numeric_limits<int>::max() &&
                  dim <= std::numeric_limits<int>::max(),
              "int8_scores: sizes exceed the kernel's int range");
  TORCH_CHECK(num_queries <= 65535,
              "int8_scores: query batch too large for grid.y (max 65535)");

  const c10::cuda::CUDAGuard device_guard(queries.device());
  auto out = torch::empty({num_queries, num_keys}, queries.options());
  if (num_queries == 0 || num_keys == 0) {
    return out;
  }

  const dim3 block(kThreadsPerBlock);
  const dim3 grid(
      static_cast<unsigned>((num_keys + kWarpsPerBlock - 1) / kWarpsPerBlock),
      static_cast<unsigned>(num_queries));

  qem_int8_scores_kernel<<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
      queries.data_ptr<float>(),
      keys.data_ptr<int8_t>(),
      scales.data_ptr<float>(),
      out.data_ptr<float>(),
      static_cast<int>(num_queries),
      static_cast<int>(num_keys),
      static_cast<int>(dim));
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  return out;
}
