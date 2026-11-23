# Kernel v1 → v2: implementation report

**Status:** Phase 3 (v1 + tiling) and Phase 4 (fused top-k v2) are implemented and
measured on a Tesla T4 at commit `9ed32af` (`results/retrieval.csv` now contains
v1, tiled v1.1 and fused v2 rows). v2 is 3.10× faster than v1 at
`N = 1M, D = 256, batch = 64` with identical recall, but is still 2.19× slower
than FP32 there. The local CPU suite is green; the GPU suite must still be
logged as a clean 24-pass run.

Related files:

- `results/kernel_v1_validation.md` — measured v1 numbers on T4.
- `results/retrieval.csv` — raw v1, v1.1 and v2 benchmark rows.
- `results/env.txt` — GPU / torch / CUDA fingerprint for the measured run.
- `notebooks/report.ipynb` — tables, plots and histograms for v1.1/v2.
- `memory/kernels/int8_dot.cu` — v1, tiled v1.1, fused v2 kernels.
- `memory/int8_cuda.py` — dispatch, fused merge, `int8_cuda_v1` ablation.
- `tests/test_cuda.py`, `tests/test_fused_merge.py` — correctness tests.

---

## 1. Problem and roofline

Retrieval is a dot product followed by top-k:

```
keys   X ∈ R^{N×D},  stored as int8 codes c and one scale s per row
query  q ∈ R^D,      float32
score(q, n) = Σ_d q[d] · c[n,d] · s[n]
            = s[n] · Σ_d q[d] · c[n,d]
```

The per-row scale is constant along `d`, so it is applied once after the
reduction. The kernel reads one byte per key element and performs one FMA, i.e.
`2 flop/byte`. A T4 balances about `8.1 TFLOPS / 320 GB/s ≈ 25 flop/byte`, so
the operation is firmly **memory-bound**. Every meaningful optimization must
reduce bytes read or reuse them; faster arithmetic (tensor cores, `__dp4a`)
cannot help a bandwidth-bound loop.

Two consequences drive the whole design:

1. INT8 keys cut traffic 4× versus FP32.
2. The kernel must not materialize a dequantized `[N, D]` float32 copy. The
   PyTorch INT8 reference does exactly that, which is why it is *slower* than
   FP32 at batch = 1 despite using 4× less storage.

## 2. v1: one warp per pair (measured)

v1 (`qem_int8_scores_kernel`) maps one warp to one `(query, key row)` pair:

- lane `l` handles dims `4l .. 4l+3`, then every 128 dims;
- one 32-bit load (four int8 codes), one `float4` query load, four FMAs;
- `__shfl_down_sync` reduces 32 partial sums in five steps;
- lane 0 multiplies by `scales[row]` and writes `out[q, n]`.

Measured on a T4 (`N = 1M, D = 256, k = 10`, p50):

| Variant | batch = 1 | batch = 64 |
|---|---:|---:|
| FP32 | 4.28 ms | 20.15 ms |
| FP16 | 2.43 ms | 12.01 ms |
| INT8 PyTorch (dequant + matmul) | 19.04 ms | 32.95 ms |
| INT8 CUDA v1 | **2.11 ms** | 136.66 ms |

At batch = 1 v1 wins: 2.03× over FP32 and 9.03× over the INT8 reference. At
batch = 64 it collapses to 0.15× of FP32. The reason is structural, not a bug:

- each warp reads its key row for **every query**, so keys are read `Q` times;
- the kernel writes the full `[Q, N]` score matrix (256 MB at `Q = 64, N = 1M`)
  and `torch.topk` reads it again;
- cuBLAS tiles the batch and reads keys roughly once.

At `N = 1M, D = 256, Q = 64` v1 reads `64 × 256 MB = 16 GB` of keys. At
320 GB/s that is a 51 ms lower bound before any inefficiency; 136.66 ms is
consistent with ~40% achieved bandwidth plus output/top-k traffic.

## 3. v1.1: tiling `Q_tile × N_tile`

### Idea

A block owns `Q_TILE = 8` queries and `N_TILE = 64` key rows:

```
block = 8 warps = 8 queries
shared memory = 64 key rows × D bytes + 64 scales
grid = (ceil(N / 64), ceil(Q / 8))
```

Keys are copied into shared memory once per block and reused by all eight
warps. Global key traffic drops from `Q` passes to `ceil(Q / 8)` passes:

```
v1      : Q · N · D bytes
v1.1    : ceil(Q / 8) · N · D bytes
```

At `Q = 64, N = 1M, D = 256` that is 16 GB → 2 GB, a theoretical 6.4 ms at
320 GB/s. Shared memory is 16 KB for `D = 256` (8 KB for `D = 128`), so four
256-thread blocks fit per SM on a T4.

Measured v1.1 is **54.09 ms** at that point (2.53× better than v1), not the
6.4 ms bound: achieved bandwidth, shared-memory staging, the per-row warp
reduction and the `[Q, N]` write/top-k path leave a large gap. v2 (below) cuts
it to 44.09 ms.

### Kernel walkthrough

```cpp
template <int D>
__global__ void qem_int8_scores_tiled_kernel(...) {
  __shared__ int4 sk_vec[kKeyTile * D / 16];   // 16-byte aligned key tile
  __shared__ float ss[kKeyTile];

  // cooperative, vectorized copy: one int4 (16 bytes) per thread per step
  for (int i = tid; i < rows * D / 16; i += blockDim.x) sk_vec[i] = gk[i];
  for (int i = tid; i < rows; i += blockDim.x) ss[i] = scales[n0 + i];
  __syncthreads();

  const int q = q0 + warp;            // one query per warp
  if (q >= num_queries) return;
  QueryRegs<D> qr; qr.load(queries + q * D, lane);

  for (int r = 0; r < rows; ++r) {
    float acc = qr.dot(sk + r * D, lane);   // same FMA order as v1
    acc = warp_sum(acc);
    if (lane == 0) out[q * num_keys + n0 + r] = acc * ss[r];
  }
}
```

`QueryRegs<D>` preloads the lane's query elements into registers:
`4` floats for `D = 128`, `8` for `D = 256`. The row loop then reads only keys
(from shared) and reuses the query registers. The FMA order is identical to v1
(`w = 0..D/128-1`, `j = 0..3`), so the scores are expected to be bit-identical;
tests still compare with the float32 tolerance.

### Why not 16-byte loads per lane in the inner loop?

The plan originally suggested `int4` (16 bytes) per lane. At `D = 128` that
would use only 8 of 32 lanes, and at `D = 256` only 16. The compute loop keeps
4 bytes per lane so all 32 lanes are useful. 16-byte accesses are used where
they cost nothing: the cooperative key copy into shared memory and the
`float4` query preload.

### What it does not fix

v1.1 still writes the full `[Q, N]` matrix and still calls `torch.topk` over
64M scores. That is the motivation for v2.

## 4. v2: fused top-k

### Idea

Do not materialize `[Q, N]`. Each block owns `Q_TILE = 8` queries and a
`N_CHUNK = 4096`-row chunk of memory:

- keys are staged into shared memory in sub-tiles (`64` rows for `D = 256`,
  `128` rows for `D = 128`, 16 KB either way);
- each warp computes scores for its query and maintains a **top-10 in
  registers**, sorted descending;
- lane 0 writes 10 candidates per block into
  `cand_scores/cand_idx [Q, num_blocks × 10]`;
- the host merges `num_blocks × 10` candidates per query with `torch.topk`.

```
grid = (ceil(N / 4096), ceil(Q / 8))
candidate width per query = ceil(N / 4096) · 10
```

At `N = 1M` that is 245 × 10 = 2450 candidates per query, about 1.9 MB total
for `Q = 64` — compared with a 256 MB score matrix in v1/v1.1.

### Why keeping only 10 per block is exact for k ≤ 10

Claim: the global top-k is contained in the union of per-block top-10 lists.

Proof: take an item `x` in the global top-k. At most `k - 1 ≤ 9` items in the
whole memory score higher than `x`. Therefore at most 9 items in `x`'s own
block score higher, so `x` is within that block's top-10. ∎

This is why the kernel can discard everything below the per-block 10 without
losing the answer. The merge is `torch.topk` over `[Q, 2450]`, negligible.

### Register top-10

The sorted list is held as two fixed arrays of 10. A new score is inserted by
walking down and swapping; the smallest value falls off the end:

```cpp
__device__ __forceinline__ void topk_insert(
    float score, int row, float (&best_s)[10], int (&best_i)[10]) {
#pragma unroll
  for (int j = 0; j < 10; ++j) {
    if (score > best_s[j]) {
      float ts = best_s[j]; int ti = best_i[j];
      best_s[j] = score;  best_i[j] = row;
      score = ts;         row = ti;
    }
  }
}
```

All indices are compile-time constants after unrolling, so the arrays stay in
registers. The common path is one comparison against `best_s[9]`; the full
insertion only runs when a score enters the top-10.

### Kernel walkthrough

```cpp
for (int base = chunk_start; base < chunk_end; base += kStage) {
  copy kStage key rows -> shared (int4 copy);
  copy scales -> shared;
  __syncthreads();

  if (q < num_queries) {
    for (int r = 0; r < rows; ++r) {
      float acc = qr.dot(sk + r * D, lane);
      acc = warp_sum(acc);
      if (lane == 0) {
        float score = acc * ss[r];
        if (score > best_s[9]) topk_insert(score, base + r, best_s, best_i);
      }
    }
  }
  __syncthreads();   // before the next stage overwrites shared memory
}
// lane 0 writes 10 candidates for this block
```

The score order is the same as v1/v1.1: same lane mapping, same FMA order, same
warp reduction, same scale multiply. Only the storage of the result changes.

### Traffic and complexity

```
compute:       2 · Q · N · D flops
key traffic:   ceil(Q / 8) · N · D bytes
candidates:    4 · Q · ceil(N/4096) · 10 bytes (+ indices)
```

At `Q = 64, N = 1M, D = 256` the key traffic is again 2 GB; the 256 MB score
matrix and its top-k read disappear. Measured at that point: v2 is **44.09 ms**
vs v1.1 54.09 ms (1.23×) and v1 136.66 ms (3.10×). Fusion helps, but the dot
product and per-row top-k still dominate; v2 remains 2.19× slower than FP32.
At small `N` (10k, batch = 64, D = 128) v2 is 2.69 ms vs v1.1 0.49 ms — fused
top-k overhead dominates, so the dispatch threshold should be raised to
`N ≈ 100k` (see “What remains”).

### Fallbacks

Fused top-k is used only when it is both correct and worthwhile:

```
D ∈ {128, 256},  Q ≥ 8,  N ≥ 1024,  k ≤ 10,  CUDA available
```

Otherwise `MemoryINT8CUDA.query` falls back to `scores + torch.topk`
(v1.1/v1). `QEM_DISABLE_FUSED_TOPK=1` forces the fallback for comparisons.

## 5. Python layer and ablation variants

`MemoryINT8CUDA` dispatches:

- `scores`: tiled v1.1 for `Q ≥ 8` and `D = 128/256`; v1 otherwise;
  `D % 16 != 0` falls back to `MemoryINT8`.
- `query`: fused v2 under the conditions above; otherwise
  `scores + torch.topk`.
- `merge_candidates(cand_scores, cand_idx, k)` is pure PyTorch so it can be
  unit-tested on CPU.

Two registry variants make the comparison explicit:

| Variant | Path |
|---|---|
| `int8_cuda` | tiled scores + fused top-k v2 |
| `int8_cuda_v1` | tiled scores + `torch.topk` (fusion ablation) |

Historical v1 rows in `results/retrieval.csv` (commit `b01b95c`) were produced
before tiling; comparing them with `int8_cuda_v1` isolates tiling, and
`int8_cuda_v1` versus `int8_cuda` isolates fusion.

## 6. Validation

### Local (CPU)

```
34 passed, 20 skipped
```

The 20 skipped tests are the CUDA suite (no GPU/`nvcc` here). The 9 CPU tests
cover the candidate merge and the build-cache recovery (top-k selection, sentinel filtering, `k = 0`, bad
shapes). A `g++ -fsyntax-only` pass with CUDA/torch stubs checks the C++ side
but is not a substitute for `nvcc`.

### GPU (T4)

```bash
# 1. correctness; first run compiles ~30–60 s
QEM_KERNEL_READY=1 python -m pytest tests/test_cuda.py tests/test_fused_merge.py -q -rs

# 2. benchmark all paths (this produced the rows at commit 9ed32af)
QEM_KERNEL_READY=1 python bench/run_retrieval.py \
    --n 10000 100000 500000 1000000 \
    --dim 128 256 --batch 1 64 --k 10 --iters 50 \
    --variants fp32 fp16 int8 int8_cuda_v1 int8_cuda
```

The benchmark rows are committed; the final test log still needs to be attached
to the report. Test coverage:

- v1 and tiled scores vs `MemoryINT8` on `D = 128/256`, `Q = 1/4/8/16/64`,
  grid tails, zero rows, `D = 120` fallback, empty and non-contiguous queries;
- tiled vs plain (`QEM_DISABLE_TILED=1`) — expected bit-identical;
- fused top-k vs `MemoryINT8.query` for `k = 1/5/10`, `Q = 8/16/64`,
  `N = 4096/8191/10000`; indices overlap ≥ 99.9%, scores within tolerance;
- fallbacks for `k = 20`, `N = 512`, `k > N`;
- `int8_cuda_v1` ablation.

If a fused test fails, check in this order: candidate `-1` indices in the final
top-k (should not happen for `k ≤ N`), `Q < 8` or `N < 1024` not falling back,
`k > 10` not falling back, and shared-memory staging of the last tail rows.

### Measured v1.1 / v2 (commit `9ed32af`, T4)

`N = 1M, D = 256, k = 10`, p50 ms:

| batch | FP32 | FP16 | INT8 PyTorch | v1 (`b01b95c`) | v1.1 tiled + topk | v2 fused |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4.27 | 2.37 | 18.89 | 2.11 | 1.97 | 1.98 |
| 64 | **20.15** | **11.67** | 31.57 | 136.66 | 54.09 | **44.09** |

At `N = 1M, D = 128, batch = 64`: FP32 12.28, FP16 10.22, INT8 PyTorch 19.28,
v1 89.74, v1.1 39.41, v2 29.18 ms.

Reading:

- At `batch = 1` both CUDA variants take the v1 path (`Q < 8`), so their
  numbers are the historical v1 numbers within noise: ~2.15× faster than FP32
  and ~9.5× faster than INT8 PyTorch at `N = 1M, D = 256`.
- At `batch = 64` tiling gives **2.53×** over v1 (136.66 → 54.09 ms), and
  fusion adds another **1.23×** (54.09 → 44.09 ms). Overall v2 is **3.10×**
  faster than v1.
- v2 is still **2.19× slower than FP32** and 3.78× slower than FP16 at the
  largest config. This is the honest negative result: the naive fused kernel
  closes the gap to v1, not to cuBLAS. Tiling/fusion alone do not recover the
  cuBLAS-level reuse and occupancy at batch = 64.
- At `N = 100k, D = 256, batch = 64`: v1 12.48, v1.1 4.99, v2 4.38 ms
  (2.85× over v1); nblocks = 25, candidates = 250/query.
- At `N = 10k, D = 128, batch = 64`: v1.1 0.49 ms, v2 2.69 ms. Fused top-k
  overhead is too high at small N; raise the fused threshold to ~100k.
- Recall@10 and `score_err` are identical between `int8_cuda_v1` and
  `int8_cuda` in every row (max difference 0): fusion changed selection, not
  the score math. Memory footprint is identical (251.8 MB at `N = 1M, D = 256`).
- The earlier 10–20 ms model was optimistic by ~3×; the measured 44–54 ms is
  consistent with shared-memory staging, per-row reductions, top-k insertion
  and imperfect achieved bandwidth, not with a pure 2 GB / 320 GB/s bound.

## 7. What remains

1. **Raise the fused threshold** to `N ≈ 100k` (`FUSED_MIN_N`), because v2
   loses to v1.1 at `N = 10k` (2.69 vs 0.49 ms). Add a GPU test that exercises
   fused top-k at `N = 100k` after the change.
2. **Tune `Q_TILE`** (8 vs 16), the fused stage size and the top-k insertion
   path; one change at a time, with a benchmark after each.
3. **Close the gap to cuBLAS at batch = 64** or document why it is out of
   scope. Current state: 44.09 ms vs FP32 20.15 ms at `N = 1M, D = 256`.
4. **Final grid / plots / report notebook** (Phase 5, M4): 3 repeats, median,
   latency vs N for batch 1/64, speedup, footprint, recall/error, v1 vs v1.1
   vs v2. `notebooks/report.ipynb` already builds these from the committed CSV.
5. **Phase 6**: wire `MemoryINT8CUDA` into the RL agent as a drop-in memory
   (same shapes/device, `add` on GPU, no syncs inside a step).
6. **Stretch (Phase 7)**: `__dp4a` is deliberately deferred. It quantizes the
   query as well, adds recall noise, and needs its own accuracy measurement; it
   is not on the critical path. FAISS-GPU, real embeddings and CUDA Graphs
   remain stretch items.

## 8. Why the design is shaped this way

- **Memory-bound, not compute-bound.** Investing in tensor cores or `dp4a`
  before fixing traffic would be wasted effort.
- **Correctness first.** v1 and v2 use the same per-row FMA order and reduction,
  so a mismatch points at indexing, not at a different summation tree.
- **One change per measurement.** v1 → v1.1 isolates tiling; v1.1 → v2 isolates
  fusion; `dp4a` would be a third, independent axis.
- **Honest fallbacks.** Unsupported `D`, small `N`, large `k`, no GPU and
  `D % 16 != 0` all take a correct PyTorch path instead of a silent wrong
  answer.
- **Negative results are part of the result.** v1 at batch = 64 losing to
  cuBLAS is the measurement that motivates tiling; it stays in the report.
