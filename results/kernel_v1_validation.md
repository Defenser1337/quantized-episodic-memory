# Kernel v1 validation — Tesla T4

Environment fingerprint is in `results/env.txt`: Tesla T4 (15 GB, `sm_75`),
torch `2.14.1+cu130`, CUDA 13.0, `TORCH_EXTENSIONS_DIR=/content/torch_extensions`.
The benchmark rows in `results/retrieval.csv` were written at commit
`b01b95c`; `env.txt` was captured one commit earlier (`bf3d0e5`) — the kernel
sources are identical, only the test tolerance changed.

Data: Gaussian keys/queries, `k = 10`, CUDA-event timing after warmup, p50.
The CSV is append-only, so some `(variant, N, D, batch)` rows appear twice;
the tables below use the median across repeats.

## Correctness

`tests/test_cuda.py` covers 9 cases: four `(N, D, Q)` combinations including
the grid tail, top-k indices, zero rows, the `D = 120` fallback, an empty query
batch, and non-contiguous queries.

- First run: 8/9 passed. `d256-q64-tail` failed with 15 mismatched elements out
  of 262 080; max absolute difference `1.81e-05`, max relative `0.0039` at a
  near-zero score.
- Cause: the kernel and cuBLAS use different float32 reduction orders; at a
  score of `~5e-06` the relative error is dominated by cancellation. A CPU
  replay of the kernel's lane/tree order (without FMA) gives `max |diff|`
  `~5e-05`, so the observed magnitude is expected.
- Fix: `rtol=1e-5`, `atol=1e-4`. Quantization itself moves scores by
  `~1e-01`, so the check still catches real indexing/scale bugs. Top-k
  indices remain the strict correctness test.
- At `N = 1M, D = 256` the kernel's score error against the INT8 reference is
  `max 0.398`, `mean 0.0959` — identical (within `1e-5`) to the PyTorch INT8
  reference, and recall is identical for `int8` and `int8_cuda` in every row.
- Edge cases: zero rows are exact, `D = 120` falls back to `MemoryINT8`,
  `Q = 0` returns an empty matrix, non-contiguous queries are normalized.

## Latency, batch = 1 (ms, p50)

| N | D | FP32 | FP16 | INT8 PyTorch | INT8 CUDA | vs FP32 | vs INT8 PyTorch |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10k | 128 | 0.172 | 0.192 | 0.281 | 0.200 | 0.86× | 1.41× |
| 10k | 256 | 0.174 | 0.217 | 0.350 | 0.143 | 1.21× | 2.44× |
| 100k | 128 | 0.378 | 0.328 | 1.183 | 0.272 | 1.39× | 4.34× |
| 100k | 256 | 0.504 | 0.307 | 1.971 | 0.224 | 2.25× | 8.80× |
| 500k | 128 | 1.252 | 0.756 | 4.930 | 0.667 | 1.88× | 7.39× |
| 500k | 256 | 2.179 | 1.204 | 9.511 | 0.971 | 2.24× | 9.79× |
| 1M | 128 | 2.460 | 1.593 | 9.825 | 1.405 | 1.75× | 6.99× |
| 1M | 256 | 4.277 | 2.429 | 19.042 | 2.109 | 2.03× | 9.03× |

Reading: below ~10k entries launch overhead dominates and v1 is not worth it.
From 100k up, v1 beats both FP32 and the INT8 PyTorch reference. The INT8
PyTorch reference is *slower* than FP32 at batch = 1 because it materializes
the dequantized `[N, D]` float32 keys on every query; the kernel avoids that.

## Latency, batch = 64 (ms, p50)

| N | D | FP32 | FP16 | INT8 PyTorch | INT8 CUDA | vs FP32 | vs INT8 PyTorch |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10k | 128 | 0.402 | 0.344 | 0.465 | 1.135 | 0.35× | 0.41× |
| 10k | 256 | 0.320 | 0.309 | 0.487 | 0.848 | 0.38× | 0.57× |
| 100k | 128 | 1.617 | 1.229 | 2.072 | 8.605 | 0.19× | 0.24× |
| 100k | 256 | 1.928 | 1.358 | 3.299 | 12.480 | 0.15× | 0.26× |
| 500k | 128 | 6.255 | 5.279 | 9.735 | 43.106 | 0.15× | 0.23× |
| 500k | 256 | 9.580 | 5.956 | 16.000 | 63.959 | 0.15× | 0.25× |
| 1M | 128 | 12.711 | 10.375 | 20.090 | 89.736 | 0.14× | 0.22× |
| 1M | 256 | 20.149 | 12.009 | 32.947 | 136.661 | 0.15× | 0.24× |

This is the expected negative result for v1: one warp per `(query, key row)`
pair re-reads every key row `Q` times, while cuBLAS tiles and reuses keys.
Tiling (`Q_tile × N_tile`) is the next lever; until then, batch = 64 numbers
should not be presented as a win.

## Memory (N = 1M)

| Variant | Footprint | vs FP32 |
|---|---:|---:|
| FP32 | 980.4 MB | 1.00× |
| FP16 | 492.1 MB | 0.50× |
| INT8 PyTorch | 251.8 MB | 0.26× |
| INT8 CUDA | 251.8 MB | 0.26× |

## Quality (batch = 64, more stable than a single query)

- Recall@10 for INT8 (and the kernel) ranges `0.981–0.991` at `D = 128` and
  `0.975–0.998` at `D = 256`.
- Mean `|Δscore|` is `0.060–0.097`, max `0.398` at `N = 1M, D = 256`.
- Batch = 1 recall is computed over one query and ten neighbours: one flipped
  near-tie gives `0.9`. Those numbers are noise, not a quality trend; use the
  batch = 64 rows or average over many queries.
- The original plan target `mean |Δscore| ~ 1e-3` was optimistic: that order
  corresponds to per-element error, not a `D`-term dot product. The measured
  values follow from `std(Δscore) ≈ (s/√12)·‖q‖₂`.

## Status

v1 is correct and the batch = 1 regime shows the intended win. The kernel is
not yet competitive at batch = 64 by design; that is the tiling/fused-top-k
part of the plan, not a correctness issue.

## Follow-up: tiled v1.1 and fused v2 (commit `9ed32af`)

Same T4, `N = 1M, D = 256, k = 10`, p50 ms:

| batch | FP32 | FP16 | INT8 PyTorch | v1 | v1.1 tiled + topk | v2 fused |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4.27 | 2.37 | 18.89 | 2.11 | 1.97 | 1.98 |
| 64 | 20.15 | 11.67 | 31.57 | 136.66 | 54.09 | 44.09 |

- Tiling: 136.66 → 54.09 ms (2.53×); fusion: 54.09 → 44.09 ms (1.23×);
  overall v2 is 3.10× faster than v1.
- v2 is still 2.19× slower than FP32 at batch = 64. Recall@10 and `score_err`
  are identical between v1.1 and v2 (max difference 0); memory is identical.
- At `N = 10k, D = 128, batch = 64` v2 is 2.69 ms vs v1.1 0.49 ms: fused
  overhead dominates. The follow-up Colab run in `results/v2_colab_20261201/`
  supports a batch-aware cutoff: 100k for Q=64 and 1M for Q=8.
- Raw rows: `results/retrieval.csv`; analysis:
  `report/kernel_v1_v2_report.md`, `notebooks/report.ipynb`.
