// INT8 kernels for quantized episodic memory.
//
// Layouts (all tensors contiguous):
//   queries  float32 [Q, D]
//   keys     int8    [N, D]      row-major, D % 16 == 0
//   scales   float32 [N]
//
// Math, shared by every kernel:
//   score(q, n) = sum_d queries[q, d] * (keys[n, d] * scales[n])
//               = scales[n] * sum_d queries[q, d] * keys[n, d]
// The per-row scale is applied once, after the reduction.
//
// Three entry points:
//   int8_scores        v1: one warp per (query, key row), no key reuse.
//   int8_scores_tiled  v1.1: one block = 8 queries x 64 key rows, keys in
//                      shared memory, query in registers.
//   int8_topk10        v2: one block = 8 queries x 4096 key rows, keys staged
//                      in shared memory, per-query top-10 kept in registers,
//                      candidates merged by the caller.

#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <limits>
#include <string>
#include <tuple>

namespace {

constexpr int kWarpSize = 32;

// v1
constexpr int kV1WarpsPerBlock = 4;
constexpr int kV1ThreadsPerBlock = kWarpSize * kV1WarpsPerBlock;

// Tiled scores / fused top-k
constexpr int kQTile = 8;
constexpr int kTiledThreads = kWarpSize * kQTile;
constexpr int kKeyTile = 64;
constexpr int kTopK = 10;
constexpr int kTopKChunk = 4096;

__device__ __forceinline__ int unpack_signed_byte(int packed, int byte_index) {
  const int raw = (packed >> (8 * byte_index)) & 0xFF;
  return raw < 128 ? raw : raw - 256;
}

__device__ __forceinline__ int imin(int a, int b) { return a < b ? a : b; }

// Butterfly reduction with __shfl_down_sync. Only lane 0 ends up with the
// warp total; all lanes must execute the shuffles (the mask requires it).
__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(0xFFFFFFFFu, value, offset);
  }
  return value;
}

// One query row held in registers: lane l owns dims 4l..4l+3 and, for D=256,
// 128+4l..128+4l+3. Only D = 128 and D = 256 are instantiated.
template <int D>
struct QueryRegs {
  static_assert(D == 128 || D == 256, "only D = 128 and D = 256 are supported");
  static constexpr int kWords = 4 * (D / 128);
  float v[kWords];

  __device__ __forceinline__ void load(const float* __restrict__ q, int lane) {
#pragma unroll
    for (int w = 0; w < D / 128; ++w) {
      const float4 x = *reinterpret_cast<const float4*>(q + 128 * w + 4 * lane);
      v[4 * w + 0] = x.x;
      v[4 * w + 1] = x.y;
      v[4 * w + 2] = x.z;
      v[4 * w + 3] = x.w;
    }
  }

  __device__ __forceinline__ float dot(const int8_t* __restrict__ k,
                                       int lane) const {
    float acc = 0.0f;
#pragma unroll
    for (int w = 0; w < D / 128; ++w) {
      const int packed = *reinterpret_cast<const int*>(k + 128 * w + 4 * lane);
      acc = fmaf(v[4 * w + 0],
                 static_cast<float>(unpack_signed_byte(packed, 0)), acc);
      acc = fmaf(v[4 * w + 1],
                 static_cast<float>(unpack_signed_byte(packed, 1)), acc);
      acc = fmaf(v[4 * w + 2],
                 static_cast<float>(unpack_signed_byte(packed, 2)), acc);
      acc = fmaf(v[4 * w + 3],
                 static_cast<float>(unpack_signed_byte(packed, 3)), acc);
    }
    return acc;
  }
};

// ---------------------------------------------------------------- v1 scores
// Kept as the reference path and for batches below the tiling threshold.

__global__ __launch_bounds__(kV1ThreadsPerBlock) void qem_int8_scores_kernel(
    const float* __restrict__ queries,
    const int8_t* __restrict__ keys,
    const float* __restrict__ scales,
    float* __restrict__ out,
    int num_queries,
    int num_keys,
    int dim) {
  const int lane = threadIdx.x & (kWarpSize - 1);
  const int warp = threadIdx.x / kWarpSize;
  const int row = blockIdx.x * kV1WarpsPerBlock + warp;
  const int query = blockIdx.y;

  if (row >= num_keys || query >= num_queries) {
    return;
  }

  const float* __restrict__ q = queries + static_cast<size_t>(query) * dim;
  const int8_t* __restrict__ k = keys + static_cast<size_t>(row) * dim;

  float acc = 0.0f;
  for (int d = lane * 4; d < dim; d += kWarpSize * 4) {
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

// --------------------------------------------------------- tiled v1.1 scores
// block = 8 warps, one query per warp, 64 key rows staged in shared memory.
// Global key traffic drops from Q passes to ceil(Q / 8) passes.

template <int D>
__global__ __launch_bounds__(kTiledThreads) void qem_int8_scores_tiled_kernel(
    const float* __restrict__ queries,
    const int8_t* __restrict__ keys,
    const float* __restrict__ scales,
    float* __restrict__ out,
    int num_queries,
    int num_keys) {
  __shared__ int4 sk_vec[kKeyTile * D / 16];
  __shared__ float ss[kKeyTile];

  const int n0 = blockIdx.x * kKeyTile;
  const int q0 = blockIdx.y * kQTile;
  const int tid = threadIdx.x;
  const int lane = tid & (kWarpSize - 1);
  const int warp = tid / kWarpSize;

  const int rows = imin(kKeyTile, num_keys - n0);
  const int total_vec = rows * D / 16;
  const int4* __restrict__ gk =
      reinterpret_cast<const int4*>(keys + static_cast<size_t>(n0) * D);

  for (int i = tid; i < total_vec; i += blockDim.x) {
    sk_vec[i] = gk[i];
  }
  for (int i = tid; i < rows; i += blockDim.x) {
    ss[i] = scales[n0 + i];
  }
  __syncthreads();

  const int q = q0 + warp;
  if (q >= num_queries) {
    return;
  }

  QueryRegs<D> qr;
  qr.load(queries + static_cast<size_t>(q) * D, lane);

  const int8_t* __restrict__ sk = reinterpret_cast<const int8_t*>(sk_vec);
  for (int r = 0; r < rows; ++r) {
    float acc = qr.dot(sk + r * D, lane);
    acc = warp_sum(acc);
    if (lane == 0) {
      out[static_cast<size_t>(q) * num_keys + n0 + r] = acc * ss[r];
    }
  }
}

// ------------------------------------------------------------- fused top-k v2
// block = 8 warps (one query each) x a 4096-row chunk of N. Keys are staged
// into shared memory in sub-tiles; each warp keeps its top-10 in registers.
// The caller merges num_blocks * 10 candidates per query with torch.topk.

__device__ __forceinline__ void topk_insert(float score, int row,
                                           float (&best_s)[kTopK],
                                           int (&best_i)[kTopK]) {
  // Sorted descending. Walk down, swapping until the new value fits; the
  // displaced value continues and the smallest entry falls off the end.
#pragma unroll
  for (int j = 0; j < kTopK; ++j) {
    if (score > best_s[j]) {
      const float old_s = best_s[j];
      const int old_i = best_i[j];
      best_s[j] = score;
      best_i[j] = row;
      score = old_s;
      row = old_i;
    }
  }
}

template <int D>
__global__ __launch_bounds__(kTiledThreads) void qem_int8_topk_kernel(
    const float* __restrict__ queries,
    const int8_t* __restrict__ keys,
    const float* __restrict__ scales,
    float* __restrict__ cand_scores,
    int64_t* __restrict__ cand_idx,
    int num_queries,
    int num_keys,
    int num_blocks) {
  constexpr int kStage = (D <= 128) ? 128 : 64;
  __shared__ int4 sk_vec[kStage * D / 16];
  __shared__ float ss[kStage];

  const int q0 = blockIdx.y * kQTile;
  const int chunk_start = static_cast<int>(blockIdx.x) * kTopKChunk;
  const int chunk_end = imin(chunk_start + kTopKChunk, num_keys);

  const int tid = threadIdx.x;
  const int lane = tid & (kWarpSize - 1);
  const int warp = tid / kWarpSize;
  const int q = q0 + warp;

  QueryRegs<D> qr;
  if (q < num_queries) {
    qr.load(queries + static_cast<size_t>(q) * D, lane);
  }

  float best_s[kTopK];
  int best_i[kTopK];
#pragma unroll
  for (int j = 0; j < kTopK; ++j) {
    best_s[j] = -1e30f;
    best_i[j] = -1;
  }

  const int8_t* __restrict__ sk = reinterpret_cast<const int8_t*>(sk_vec);

  for (int base = chunk_start; base < chunk_end; base += kStage) {
    const int rows = imin(kStage, chunk_end - base);
    const int total_vec = rows * D / 16;
    const int4* __restrict__ gk =
        reinterpret_cast<const int4*>(keys + static_cast<size_t>(base) * D);

    for (int i = tid; i < total_vec; i += blockDim.x) {
      sk_vec[i] = gk[i];
    }
    for (int i = tid; i < rows; i += blockDim.x) {
      ss[i] = scales[base + i];
    }
    __syncthreads();

    if (q < num_queries) {
      for (int r = 0; r < rows; ++r) {
        float acc = qr.dot(sk + r * D, lane);
        acc = warp_sum(acc);
        if (lane == 0) {
          const float score = acc * ss[r];
          // The list is sorted descending, so most rows fail this one check.
          if (score > best_s[kTopK - 1]) {
            topk_insert(score, base + r, best_s, best_i);
          }
        }
      }
    }
    __syncthreads();
  }

  if (q < num_queries && lane == 0) {
    const int width = num_blocks * kTopK;
    const int col = static_cast<int>(blockIdx.x) * kTopK;
#pragma unroll
    for (int j = 0; j < kTopK; ++j) {
      cand_scores[static_cast<size_t>(q) * width + col + j] = best_s[j];
      cand_idx[static_cast<size_t>(q) * width + col + j] = best_i[j];
    }
  }
}

// --------------------------------------------------------------- validation

void check_inputs(const torch::Tensor& queries, const torch::Tensor& keys,
                  const torch::Tensor& scales, const std::string& name) {
  TORCH_CHECK(queries.is_cuda() && keys.is_cuda() && scales.is_cuda(),
              name, ": all tensors must be on CUDA");
  TORCH_CHECK(queries.scalar_type() == torch::kFloat32,
              name, ": queries must be float32");
  TORCH_CHECK(keys.scalar_type() == torch::kInt8, name, ": keys must be int8");
  TORCH_CHECK(scales.scalar_type() == torch::kFloat32,
              name, ": scales must be float32");
  TORCH_CHECK(queries.dim() == 2 && keys.dim() == 2,
              name, ": expected 2-D queries and keys");
  TORCH_CHECK(scales.dim() == 1, name, ": scales must be 1-D [N]");
  TORCH_CHECK(queries.size(1) == keys.size(1),
              name, ": query/key dimension mismatch");
  TORCH_CHECK(scales.size(0) == keys.size(0),
              name, ": expected one scale per key row");
  TORCH_CHECK(queries.is_contiguous() && keys.is_contiguous() &&
                  scales.is_contiguous(),
              name, ": inputs must be contiguous");
  TORCH_CHECK(keys.device() == queries.device() &&
                  scales.device() == queries.device(),
              name, ": all tensors must be on the same device");

  const int64_t dim = queries.size(1);
  TORCH_CHECK(dim > 0, name, ": dimension must be positive");
  TORCH_CHECK(dim % 16 == 0, name, ": dim must be a multiple of 16");
  TORCH_CHECK(queries.size(0) <= std::numeric_limits<int>::max() &&
                  keys.size(0) <= std::numeric_limits<int>::max() &&
                  dim <= std::numeric_limits<int>::max(),
              name, ": sizes exceed the kernel's int range");
}

void check_small_dim(const torch::Tensor& queries, const std::string& name) {
  const int64_t dim = queries.size(1);
  TORCH_CHECK(dim == 128 || dim == 256,
              name, ": tiled/top-k kernels support only D = 128 or 256");
}

}  // namespace

// ------------------------------------------------------------------- v1 API

torch::Tensor int8_scores(torch::Tensor queries, torch::Tensor keys,
                          torch::Tensor scales) {
  check_inputs(queries, keys, scales, "int8_scores");
  const int64_t num_queries = queries.size(0);
  const int64_t num_keys = keys.size(0);
  const int64_t dim = queries.size(1);
  TORCH_CHECK(num_queries <= 65535,
              "int8_scores: query batch too large for grid.y (max 65535)");

  const c10::cuda::CUDAGuard device_guard(queries.device());
  auto out = torch::empty({num_queries, num_keys}, queries.options());
  if (num_queries == 0 || num_keys == 0) {
    return out;
  }

  const dim3 block(kV1ThreadsPerBlock);
  const dim3 grid(
      static_cast<unsigned>((num_keys + kV1WarpsPerBlock - 1) / kV1WarpsPerBlock),
      static_cast<unsigned>(num_queries));

  qem_int8_scores_kernel<<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
      queries.data_ptr<float>(), keys.data_ptr<int8_t>(),
      scales.data_ptr<float>(), out.data_ptr<float>(),
      static_cast<int>(num_queries), static_cast<int>(num_keys),
      static_cast<int>(dim));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

// --------------------------------------------------------------- tiled API

torch::Tensor int8_scores_tiled(torch::Tensor queries, torch::Tensor keys,
                                torch::Tensor scales) {
  check_inputs(queries, keys, scales, "int8_scores_tiled");
  check_small_dim(queries, "int8_scores_tiled");

  const int64_t num_queries = queries.size(0);
  const int64_t num_keys = keys.size(0);
  TORCH_CHECK(num_queries <= 65535,
              "int8_scores_tiled: query batch too large for grid.y");

  const c10::cuda::CUDAGuard device_guard(queries.device());
  auto out = torch::empty({num_queries, num_keys}, queries.options());
  if (num_queries == 0 || num_keys == 0) {
    return out;
  }

  const dim3 block(kTiledThreads);
  const dim3 grid(
      static_cast<unsigned>((num_keys + kKeyTile - 1) / kKeyTile),
      static_cast<unsigned>((num_queries + kQTile - 1) / kQTile));

  if (queries.size(1) == 128) {
    qem_int8_scores_tiled_kernel<128>
        <<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
            queries.data_ptr<float>(), keys.data_ptr<int8_t>(),
            scales.data_ptr<float>(), out.data_ptr<float>(),
            static_cast<int>(num_queries), static_cast<int>(num_keys));
  } else {
    qem_int8_scores_tiled_kernel<256>
        <<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
            queries.data_ptr<float>(), keys.data_ptr<int8_t>(),
            scales.data_ptr<float>(), out.data_ptr<float>(),
            static_cast<int>(num_queries), static_cast<int>(num_keys));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

// ---------------------------------------------------------------- top-k API

std::tuple<torch::Tensor, torch::Tensor> int8_topk10(torch::Tensor queries,
                                                     torch::Tensor keys,
                                                     torch::Tensor scales) {
  check_inputs(queries, keys, scales, "int8_topk10");
  check_small_dim(queries, "int8_topk10");

  const int64_t num_queries = queries.size(0);
  const int64_t num_keys = keys.size(0);
  TORCH_CHECK(num_queries > 0 && num_keys > 0,
              "int8_topk10: empty inputs are handled by the Python caller");
  TORCH_CHECK(num_queries <= 65535,
              "int8_topk10: query batch too large for grid.y");

  const int64_t num_blocks = (num_keys + kTopKChunk - 1) / kTopKChunk;
  const int64_t width = num_blocks * kTopK;
  TORCH_CHECK(width <= std::numeric_limits<int>::max(),
              "int8_topk10: candidate width exceeds int range");

  const c10::cuda::CUDAGuard device_guard(queries.device());
  auto cand_scores = torch::empty({num_queries, width}, queries.options());
  auto cand_idx = torch::empty(
      {num_queries, width}, queries.options().dtype(torch::kInt64));

  const dim3 block(kTiledThreads);
  const dim3 grid(
      static_cast<unsigned>(num_blocks),
      static_cast<unsigned>((num_queries + kQTile - 1) / kQTile));

  if (queries.size(1) == 128) {
    qem_int8_topk_kernel<128>
        <<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
            queries.data_ptr<float>(), keys.data_ptr<int8_t>(),
            scales.data_ptr<float>(), cand_scores.data_ptr<float>(),
            cand_idx.data_ptr<int64_t>(), static_cast<int>(num_queries),
            static_cast<int>(num_keys), static_cast<int>(num_blocks));
  } else {
    qem_int8_topk_kernel<256>
        <<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
            queries.data_ptr<float>(), keys.data_ptr<int8_t>(),
            scales.data_ptr<float>(), cand_scores.data_ptr<float>(),
            cand_idx.data_ptr<int64_t>(), static_cast<int>(num_queries),
            static_cast<int>(num_keys), static_cast<int>(num_blocks));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return std::make_tuple(cand_scores, cand_idx);
}
