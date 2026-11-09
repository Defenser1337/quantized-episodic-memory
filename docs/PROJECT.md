# Quantized Episodic Memory with a Custom CUDA Top-k Kernel for RL Agents

## Overview

Episodic memory lets an RL agent store embeddings of past states and retrieve similar ones at every step. On large memories, this nearest-neighbor search is bound by GPU memory bandwidth. This project stores memory keys in INT8 and reads them with a custom CUDA kernel, aiming to make retrieval faster and smaller without hurting agent behavior.

## Hypothesis

Storing keys in INT8 (4x smaller than FP32) and dequantizing them in registers inside a custom kernel speeds up top-k search on large memories, while recall@k and agent reward stay close to the FP32 baseline.

## Method

- **Quantization:** symmetric INT8 with one scale per key vector (`scale = max|x| / 127`). Queries stay in FP16/FP32.
- **CUDA kernel v1:** one warp per key row, vectorized INT8 loads, warp-shuffle reduction, per-row scale applied at the end. Top-k via `torch.topk`.
- **CUDA kernel v2:** fused top-k, where each block keeps a local top-k in shared memory and candidates are merged in a second pass.
- **Optional:** INT8 queries with `__dp4a`.

## Shared Interface

```python
class Memory:
    def add(self, keys, values): ...      # keys: [B, D], values: [B]
    def query(self, q, k): ...            # returns values, scores, idx
```

Implementations: `MemoryFP32`, `MemoryFP16`, `MemoryINT8` (PyTorch reference), `MemoryINT8CUDA` (custom kernel), optionally `MemoryFAISS`.

## Experiments

**1. Retrieval benchmark (memory side)**
- Memory size N: 10k to 1M; dimension D: 128 and 256; batch size 1 and 64; k = 10.
- Baselines: FP32 and FP16 `matmul + topk`, INT8 in PyTorch, FAISS (if available).
- Metrics: latency (median, after warmup, CUDA events), memory footprint, recall@k vs. exact FP32 search, score error.
- Data: random vectors and real agent state embeddings.

**2. RL demo (agent side)**
- Environment: CartPole or LunarLander (Gymnasium).
- Agent: kNN policy in the style of Neural Episodic Control (Q-value as a weighted average over k nearest memories), with a small encoder or random projection to reach D = 128.
- Runs: FP32 / FP16 / INT8 memory, at least 3 seeds.
- Metrics: mean reward, step time, steps/s.

## Team Split

| | Memory (Person A) | RL (Person B) |
|---|---|---|
| Work | Storage, quantization, CUDA kernel, retrieval benchmark | Environment, agent, memory integration, reward evaluation |
| Output | Latency / recall / memory plots | Reward and steps/s tables |

## Scope Levels

- **Minimum:** INT8 memory in PyTorch, kernel v1, recall@k, reward table FP32 vs. INT8.
- **Target:** fused top-k (v2), latency vs. N plots, FP16 comparison.
- **Stretch:** FAISS comparison, `__dp4a`, real embeddings.

## Expected Results and Caveats

- No speedup expected for small memories (N below roughly 50k) because kernel launch overhead dominates.
- A naive kernel may lose to cuBLAS at large query batch sizes; this is reported as a finding.
- Memory in CartPole/LunarLander stays small, so the RL speedup will be modest. The main contribution is Experiment 1; Experiment 2 shows that quantization does not break agent behavior.

## Work Plan

About 7-8 hours, two people working in parallel (A = memory and kernel, B = RL agent).

| Time | A (memory) | B (RL) |
|---|---|---|
| 0:00-0:30 | Together: repo setup, `Memory` interface, result format (CSV), fixed params (D = 128, k = 10, seeds 0-2) | |
| 0:30-2:00 | `MemoryFP32/FP16`, benchmark script, first latency numbers | CartPole + kNN agent on `MemoryFP32`, encoder/projection to D = 128 |
| 2:00-3:00 | `MemoryINT8` in PyTorch, recall@k and score error | Plug in FP16/INT8 memory, first runs |
| 3:00-6:00 | CUDA kernel v1, correctness check, then fused top-k (v2) | Full runs: FP32 / FP16 / INT8 / INT8-CUDA, 3 seeds, plots |
| 6:00-7:00 | Full benchmark (N, D, batch grid), plots, optional FAISS | Final reward and steps/s tables |
| 7:00-8:00 | Together: report, conclusions, README | |

**Checkpoint at 5:00:** if kernel v1 does not yet pass the correctness check, fall back to the minimum scope (INT8 in PyTorch + unoptimized v1).

**Fallbacks:** keep `torch.topk` if fused top-k is not finished; use `faiss-cpu` or skip FAISS if GPU build is unavailable; save every run to CSV and commit hourly.

## Tech Stack

PyTorch, CUDA (`torch.utils.cpp_extension.load_inline`), Gymnasium, FAISS (optional), Google Colab T4 or equivalent GPU.
