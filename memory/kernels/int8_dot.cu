// Phase 3 landing pad: INT8 dot-product kernel (v1).
//
// Expected layout (all tensors contiguous):
//   queries  float32 [Q, D]
//   keys     int8    [N, D]      row-major, D % 16 == 0 (16-byte loads)
//   scales   float32 [N]
//   out      float32 [Q, N]
//
// Plan for v1 (docs/PLAN.md, Phase 3):
//   * one warp per (query, key row) pair
//   * each lane loads 16 bytes of keys (int4) and 4 float queries
//   * int32 accumulation, __shfl_down_sync reduction
//   * multiply by scales[row] once at the end
//   * __ldg for read-only loads, #pragma unroll for D = 128 / 256
//
// TODO(Person A): implement qem_int8_scores and the launch wrapper that
// memory/int8_cuda.py will call. Validate against MemoryINT8.scores first,
// then measure, then optimize.

#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

namespace {

__global__ void qem_int8_scores_kernel(
    const float* /*queries*/,
    const int8_t* /*keys*/,
    const float* /*scales*/,
    float* /*out*/,
    int /*num_queries*/,
    int /*num_keys*/,
    int /*dim*/) {
  // Not implemented yet. Keeping a compiling skeleton so the extension can be
  // built in Phase 3 without changing the build glue.
  assert(false && "qem_int8_scores_kernel is not implemented");
}

}  // namespace

torch::Tensor int8_scores(
    torch::Tensor queries,
    torch::Tensor keys,
    torch::Tensor scales) {
  TORCH_CHECK(queries.is_cuda() && keys.is_cuda() && scales.is_cuda(),
              "all tensors must be on CUDA");
  TORCH_CHECK(queries.scalar_type() == torch::kFloat32, "queries must be float32");
  TORCH_CHECK(keys.scalar_type() == torch::kInt8, "keys must be int8");
  TORCH_CHECK(scales.scalar_type() == torch::kFloat32, "scales must be float32");
  TORCH_CHECK(queries.dim() == 2 && keys.dim() == 2, "expected 2-D inputs");
  TORCH_CHECK(queries.size(1) == keys.size(1), "dim mismatch");
  TORCH_CHECK(keys.size(1) % 16 == 0, "dim must be a multiple of 16");
  TORCH_CHECK(queries.is_contiguous() && keys.is_contiguous(),
              "inputs must be contiguous");

  auto out = torch::empty({queries.size(0), keys.size(0)}, queries.options());
  TORCH_CHECK(false, "int8_scores: kernel not implemented yet (Phase 3)");
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("int8_scores", &int8_scores, "INT8 dot-product scores [Q, N]");
}
