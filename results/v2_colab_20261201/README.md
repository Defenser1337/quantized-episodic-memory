# Fused v2 dispatch benchmark — Colab T4

This run used the local source archive from `codex/fused-v2-dispatch` at base
commit `0f286fa`, including the then-current 100k dispatch cutoff. It ran on a
Tesla T4 with PyTorch `2.14.1+cu130`, CUDA `13.0`, `k=10`, 3 repeats, 50 timed
iterations, and 10 warmups. `v2_median_summary.csv` reports the median of the
three per-run p50 measurements; `v2_all_runs.csv` and the repeat CSVs preserve
the raw measurements.

## Correctness

- The CUDA pytest cell completed without raising.
- At `N=100k, D=128, Q=8`, fused v2 had top-10 overlap `1.00000` against the
  PyTorch INT8 reference and maximum score error `1.53e-5`.
- INT8 recall and score error matched between tiled v1.1 and fused v2 in the
  benchmark rows.

## Dispatch findings

Speedup is tiled v1.1 p50 divided by fused v2 p50. Values above 1 mean v2 is
faster.

| Queries | Dimension | N=100k | N=500k | N=1M |
|---:|---:|---:|---:|---:|
| 64 | 128 | 1.44x | 1.45x | 1.47x |
| 64 | 256 | 1.27x | 1.27x | 1.30x |
| 8 | 128 | 0.39x | 1.06x | 1.23x |
| 8 | 256 | 0.41x | 0.98x | 1.13x |

Forced fusion at `N=10k, Q=64` was 3.0x slower at `D=128` and 4.3x slower at
`D=256`. At `Q=8`, fusion at 100k is substantially slower; it is only clearly
beneficial at 1M in this grid. This motivates a batch-aware dispatch: keep the
100k cutoff for `Q >= 64`, and use a 1M cutoff for `8 <= Q < 64`.

At `N=1M, D=256, Q=64`, v2 measured 51.58 ms versus 67.28 ms for tiled v1.1,
25.79 ms for FP32, and 12.98 ms for FP16. Fusion helps relative to v1.1 but is
still slower than the dense baselines at this batch size. The CUDA INT8 memory
footprint was 251.77 MB versus 980.38 MB for FP32.

The tested query batches were 8 and 64; thresholds for intermediate batch
sizes are conservative and should be benchmarked separately.
