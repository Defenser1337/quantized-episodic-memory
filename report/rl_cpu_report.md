# CartPole RL integration: local CPU results

Implemented locally on branch `rl-integration-local`; no commits or pushes were made. The existing memory implementations and CUDA sources were not modified.

## Protocol

CartPole-v1, seeds 0/1/2, 500 FP32 training episodes per seed followed by 100 greedy evaluation episodes per backend and seed. Each backend receives the same frozen observations and Monte Carlo return targets. Evaluation reset seeds are paired across backends and disjoint from training for this run. There are 1,500 training and 1,200 evaluation episodes in the saved CSV.

The agent has two action-specific memories, a fixed 128-dimensional random Fourier encoder, k=10, softmax temperature 0.02, RBF bandwidth 0.5, gamma 0.99, and capacity 10,000 transitions per action. Exploration decays from 1.0 to 0.05 during the first 75% of training. See `../docs/RL_EXPERIMENTS.md` for the full method and timing boundaries.

## Results

Reward and throughput are mean ± sample SD across the three seed-level means. Each seed-level reward mean uses 100 evaluation episodes. Memory sizes include keys, per-row scales where applicable, and scalar return payloads.

| Requested backend | Actual backend | Mean return | Evaluation steps/s | Stored memory (MiB) |
|---|---|---:|---:|---:|
| fp32 | fp32 | 267.22 ± 74.38 | 2551 ± 195 | 9.842 |
| fp16 | fp16 | 265.32 ± 70.06 | 1243 ± 30 | 4.959 |
| int8 | int8 | 273.65 ± 89.85 | 936 ± 294 | 2.594 |
| int8_cuda | int8 (CPU fallback) | 273.65 ± 89.85 | 932 ± 281 | 2.594 |

Per-seed evaluation return:

| Seed | FP32 | FP16 | INT8 | CUDA request (INT8 fallback) |
|---|---:|---:|---:|---:|
| 0 | 188.73 | 188.79 | 173.33 | 173.33 |
| 1 | 336.65 | 326.30 | 346.72 | 346.72 |
| 2 | 276.29 | 280.86 | 300.89 | 300.89 |

## Interpretation and limitations

- INT8 uses 3.79× less resident memory than FP32 (73.6% lower). The key-only ratio is 4×; scales and return payloads reduce the overall ratio.
- The aggregate INT8 mean differs from FP32 by +6.42 return (+2.4%). The direction differs between seeds. Three seeds with large variation do not establish statistical equivalence or an improvement.
- Training is unstable and this controller does not reliably solve CartPole. A short pilot had higher return on seed 0 than the longer run; no claim of monotonic learning is made. Hyperparameters were fixed before the full run.
- CPU INT8 retrieval is slower than FP32 here because the reference dequantizes keys on every query. CPU FP16 uses FP32 arithmetic over half storage. These timings cannot predict CUDA speedups.
- Every `int8_cuda` row is an explicitly recorded INT8 PyTorch fallback. The duplicated reward values are expected from the same frozen inputs and deterministic CPU backend, not additional evidence about CUDA.
- Shared training isolates retrieval precision at evaluation. It does not measure quantization effects throughout training. Independent mode was smoke-tested, but its full three-seed experiment was not run.
- CPU replay storage, encoder state, allocator overhead and transient rebuild/dequantization allocations are excluded from the resident-memory metric. Host replay payload is logged separately.
- The representative-query microbenchmark is not a full rollout latency distribution. Full rollout steps/s includes environment and Python overhead.

## Validation

- Full CPU suite passed: 44 tests. The 20 existing CUDA tests skipped without a GPU. After adding a dedicated CUDA agent/reference comparison, the targeted agent suite passed 10 CPU tests and skipped its GPU test. The final collection contains 65 tests (44 CPU, 21 CUDA).
- Both shared and independent CPU CLI modes completed smoke tests for all four requested backends.
- Strict CUDA mode fails before training on CPU; non-strict mode records the requested/actual backend and fallback reason.
- Full output checks: 12 metric rows, 1,500 training rows, 1,200 evaluation rows, three source snapshots, and matching source fingerprints.
- Reward and comparison plots were rendered and visually inspected.

## Reproduction

```bash
python bench/run_agent.py --episodes 500 --eval-episodes 100 --seeds 0 1 2 \
  --memory fp32 fp16 int8 int8_cuda --device cpu --out-dir results/new_cpu_run
python bench/plot_agent.py --input-dir results/new_cpu_run
```

The saved local run is in `results/cpu_reference/rl_metrics.csv`, `rl_rewards.csv`, `rl_config.json`, and `rl_snapshot_fp32_seed*.npz`. The source fingerprint includes uncommitted source; a HEAD hash alone does not identify this local implementation.

- Base commit: `7470dfc092868d726997ac48fb3b95a5dddf422d`
- Source SHA-256: `6920f43e16d9810fa8111e223f057d799d0c6f2cb30b775b23b3122084115206`
- Platform: macOS-26.7.2-arm64-arm-64bit
- PyTorch: 2.15.0; Gymnasium: 1.4.0; CUDA: unavailable; PyTorch CPU threads: 1.

## Remaining GPU validation

On an NVIDIA host with CUDA-enabled PyTorch and a toolkit:

```bash
export QEM_KERNEL_READY=1
export TORCH_EXTENSIONS_DIR="$PWD/.torch_extensions"
python -m pytest tests/test_cuda.py tests/test_fused_merge.py tests/test_agent.py -q -rs
python bench/run_agent.py --device cuda --strict-cuda --seeds 0 1 2 \
  --memory fp32 fp16 int8 int8_cuda --out-dir results/gpu_shared
python bench/plot_agent.py --input-dir results/gpu_shared
```

The per-action single-state queries use the v1 score kernel plus `torch.topk`; this demo does not exercise fused v2, which requires at least eight queries. Kernel compilation/probing happens before measured evaluation.

![Reward curves](../results/cpu_reference/rl_figures/rl_reward_curves.png)

![Return, throughput, and stored memory](../results/cpu_reference/rl_figures/rl_comparison.png)
