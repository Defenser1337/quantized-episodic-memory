# Phase 6 — RL integration guide

This document is the hand-off for Person B (RL side). It explains what the
memory component does, how it is implemented, how to plug it into an RL agent,
and what to deliver for Phase 6. You should not need to modify the CUDA kernels.

Repository: `quantized-episodic-memory` (private).
Owner of the memory/CUDA part: Ivan (`Defenser1337`).
Owner of the RL part: Darweshi.

Pinned handoff version: git tag `phase6-handoff`. Start from that tag (or its
branch) so the API and experiment protocol match this document.

---

## 0. What Phase 6 means

`MemoryINT8CUDA` must be a **drop-in replacement** for the other memory
variants:

- same `Memory` contract and tensor shapes;
- `add()` works on GPU;
- `query()` returns CUDA tensors and does not synchronize inside the step;
- results are the same shape/dtype as `MemoryFP32`/`MemoryINT8`;
- if the custom kernel is unavailable, the factory falls back to the INT8
  PyTorch reference instead of crashing.

Phase 6 is done when an RL agent can run with
`fp32`, `fp16`, `int8`, and `int8_cuda` memories through the same code path, for
at least 3 seeds, and you have reward / steps-per-second / memory numbers.

---

## 1. Project in one page

Episodic memory stores embeddings of past experience and retrieves the `k`
nearest entries at every step. For `N` keys of dimension `D`, retrieval is a dot
product plus top-k:

```
scores[q, n] = sum_d q[q, d] * key[n, d]
idx           = top-k(scores)
values        = payload[idx]
```

The operation is memory-bound (2 flops per byte for INT8; a T4 balances ~25
flops/byte), so the project stores keys in **symmetric per-row INT8** and reads
them with custom CUDA kernels. Queries stay FP32.

Quantization:

```
scale[n] = max_d |key[n, d]| / 127
code[n, d] = clamp(round(key[n, d] / scale[n]), -127, 127)
key_hat[n, d] = scale[n] * code[n, d]
score = scale[n] * sum_d q[d] * code[n, d]
```

The memory footprint is `N*D` bytes for codes plus `4*N` bytes for scales,
about 4× smaller than FP32. No dequantized `[N, D]` copy is materialized.

Measured on a Tesla T4 (`N = 1M, D = 256, k = 10`):

| Variant | batch=1 | batch=64 |
|---|---:|---:|
| FP32 | 4.27 ms | 20.15 ms |
| FP16 | 2.37 ms | 11.67 ms |
| INT8 PyTorch | 18.89 ms | 31.57 ms |
| INT8 CUDA (fused v2) | 1.98 ms | 44.09 ms |

At `batch=1` the CUDA path is ~2.15× faster than FP32 and ~9.5× faster than the
PyTorch INT8 reference, with identical recall. At `batch=64` v2 beats the old
v1 kernel (136.66 → 44.09 ms) but is still slower than cuBLAS. This is an honest
limitation, not a bug.

For RL, the agent usually queries **one state at a time** (`batch=1`). In that
regime the fused top-k path is not used (it requires `batch >= 8`), and the main
benefit is the **4× memory saving**, not raw latency. If you evaluate batched
rollouts (`batch >= 8`), the tiled/fused paths activate.

---

## 2. Repository map

```
memory/
  base.py          Memory contract, QueryResult, topk_from_scores
  quant.py         quantize_int8 / dequantize_int8 / max_quant_error
  fp32.py          MemoryFP32
  fp16.py          MemoryFP16
  int8.py          MemoryINT8 (PyTorch reference: dequant + matmul)
  int8_cuda.py     MemoryINT8CUDA, MemoryINT8CUDAV1, dispatch, fused merge
  kernels/
    int8_dot.cu    v1, tiled v1.1, fused top-k v2
bench/
  run_retrieval.py retrieval benchmark (latency / memory / recall)
  timing.py        CUDA-event timing
  data.py          synthetic data, load_embeddings placeholder
tests/
  test_quant.py, test_memory.py
  test_cuda.py           20 GPU cases
  test_fused_merge.py    9 CPU tests (merge + cache)
notebooks/
  colab.ipynb     experiment runner (tests + benchmark)
  report.ipynb    tables, plots, error histograms
results/
  retrieval.csv   benchmark rows
  env.txt         GPU / torch / CUDA fingerprint
report/
  kernel_v1_v2_report.md
docs/
  PLAN.md
  PHASE6_RL_INTEGRATION.md  (this file)
```

There is **no `bench/run_agent.py` yet**; the README mentions it as a
placeholder. You will create the RL runner (or use your own script) and write
`results/rl_metrics.csv`.

---

## 3. The Memory contract

```python
class Memory:
    def add(self, keys, values): ...      # keys [N, D] float; values [N] or [N, ...]
    def query(self, q, k): ...            # q [Q, D] float
    def scores(self, q): ...              # [Q, N] float32
    def clear(self): ...
    def footprint_bytes(self) -> int: ...
    def __len__(self): ...
```

`query` returns a `QueryResult`:

```python
values, scores, idx = memory.query(q, k)
# values: payload gathered from add(), shape [Q, k, ...]
# scores: float32 [Q, k], sorted descending
# idx:    int64 [Q, k]
```

Important semantics:

- `add()` **replaces** the current contents. It is not an append. `N == 0`
  clears the memory.
- `k` is clipped to `len(memory)`. An empty memory returns tensors with shape
  `[Q, 0]`.
- Scores are dot products, sorted descending. For cosine similarity, normalize
  keys and queries before `add`/`query`.
- `values` can be scalar `[N]` or per-action `[N, A]`; `query` gathers the same
  trailing shape.
- `prepare_queries` (inside every variant) moves queries to the memory device
  and casts them to float32.

Example:

```python
import torch
from memory import build_memory

mem = build_memory("int8_cuda", device="cuda", allow_fallback=True)
mem.add(keys, q_values)              # keys [N, D], q_values [N, A]

q = torch.randn(1, D, device="cuda")
values, scores, idx = mem.query(q, k=10)
# values [1, 10, A], scores [1, 10], idx [1, 10]
```

---

## 4. Variants

| `build_memory(...)` | Storage | Backend | Use |
|---|---|---|---|
| `fp32` | float32 | matmul + topk | baseline |
| `fp16` | float16 | half matmul + topk | precision/latency baseline |
| `int8` | int8 + scales | dequant + FP32 matmul | reference / CPU fallback |
| `int8_cuda` | int8 + scales | custom CUDA kernels, fused top-k | main variant |
| `int8_cuda_v1` | int8 + scales | tiled scores + `torch.topk` | ablation |

`build_memory(kind, device=None, allow_fallback=True)`:

- if `int8_cuda`/`int8_cuda_v1` is unavailable (no GPU, kernel not built,
  `KERNEL_READY` off), it warns and returns `MemoryINT8`;
- `allow_fallback=False` turns that into a hard error.

Always log the actual implementation:

```python
print(type(mem).__name__, mem.name, mem.device)
```

`available_variants()` returns the variants that can run right now.

### Kernel gate

`KERNEL_READY` is a module constant, read from `QEM_KERNEL_READY` at import
time:

```bash
# in a shell / Colab cell, before importing memory
export QEM_KERNEL_READY=1
python your_agent.py
```

In a notebook, set `os.environ["QEM_KERNEL_READY"] = "1"` **before**
`import memory`, or run the agent as a subprocess. Unit tests and direct
`MemoryINT8CUDA` construction bypass the flag.

### Dispatch (what actually runs)

- `scores`: tiled v1.1 for `Q >= 8` and `D in {128, 256}`; v1 otherwise.
- `query`: fused v2 when `Q >= 64` and `N >= 100000`, or when
  `8 <= Q < 64` and `N >= 1000000`, with `k <= 10` and `D in {128, 256}`;
  otherwise `scores + torch.topk`. The cutoffs reflect T4 measurements at
  `Q=8` and `Q=64`; intermediate batches need separate measurements.
- `D % 16 != 0` falls back to `MemoryINT8`.
- For RL per-step `Q = 1`, you get the v1 kernel + `torch.topk`; this is
  expected and does not use fused v2.

Useful environment switches for experiments:

```bash
QEM_DISABLE_TILED=1        # force v1 scores
QEM_DISABLE_FUSED_TOPK=1   # force scores + torch.topk
```

At small `N` (e.g. CartPole memories, `N` in the thousands) fused top-k
overhead can dominate. If you batch queries (`Q >= 8`) with small `N`, use
`int8_cuda_v1` or set `QEM_DISABLE_FUSED_TOPK=1`. At `Q = 1` this does not
matter.

---

## 5. Quick start (Colab, GPU)

```bash
# 1. clone / pull the private repo (same GH_TOKEN setup as colab.ipynb)
# 2. install
pip install -q -r requirements.txt
pip install -q gymnasium

# 3. cache the kernel build
export TORCH_EXTENSIONS_DIR=/content/torch_extensions

# 4. verify the kernels (20 GPU + 9 CPU tests)
QEM_KERNEL_READY=1 python -m pytest tests/test_cuda.py tests/test_fused_merge.py -q -rs
# expected: 29 passed; first run compiles ~30-60 s
```

Local CPU check (no kernels):

```bash
pip install -r requirements.txt
pytest -q          # CUDA tests skip, merge tests run
```

---

## 6. Integrating into the agent

### 6.1. Embedding

The memory dimension must be `D = 128` or `256` for the CUDA paths. CartPole
observations are 4-D; use a fixed random projection or a small encoder:

```python
import torch
import torch.nn.functional as F

D = 128
proj = torch.nn.Linear(4, D, bias=False).to(device)
torch.nn.init.orthogonal_(proj.weight)
# optionally normalize for cosine-like scores
def embed(obs):
    x = torch.as_tensor(obs, dtype=torch.float32, device=device)
    return F.normalize(proj(x).unsqueeze(0), dim=-1)   # [1, D]
```

Use the **same** projection for keys and queries. If you train an encoder, keep
it fixed during memory evaluation so the stored codes and queries stay
consistent.

### 6.2. Storing values

For a kNN policy, store per-action Q-values or returns:

```python
values_buf = []   # each element [A], A = n_actions
keys_buf = []     # each element [D]
```

`Memory` does not care what `values` mean; it just gathers them.

### 6.3. Acting

```python
def act(obs, k=10, temperature=0.1):
    if len(mem) == 0:
        return env.action_space.sample()

    q = embed(obs)                         # [1, D], CUDA
    values, scores, idx = mem.query(q, k)  # [1, k, A], [1, k], [1, k]
    weights = torch.softmax(scores / temperature, dim=1)  # [1, k]
    q_sa = (values * weights.unsqueeze(-1)).sum(dim=1)    # [1, A]
    return int(q_sa.argmax(dim=1).item())  # one sync at the env boundary
```

Notes:

- `values` may be `[1, k]` if you stored scalar values; adapt the weighted sum.
- If you need epsilon-greedy, do it in Python before the memory query; the
  memory call itself should stay on GPU.
- Avoid `.cpu()`, `.item()`, `print(tensor)`, and `torch.cuda.synchronize()`
  inside the memory step. A single `.item()` at the Gym boundary is fine.

### 6.4. Memory growth — the most important caveat

`add()` **replaces** the memory. Calling

```python
mem.add(embed(obs), q_values)   # WRONG for incremental memory
```

every step throws away all previous entries.

Use one of these patterns:

1. **Rebuild at episode boundaries** (simplest):

   ```python
   keys_buf.append(embed(obs).squeeze(0))
   values_buf.append(q_values)
   if done:
       mem.add(torch.stack(keys_buf), torch.stack(values_buf))
   ```

2. **Refresh every M steps**:

   ```python
   if step % 100 == 0:
       mem.add(torch.stack(keys_buf), torch.stack(values_buf))
   ```

   Queries use the memory as of the last refresh; `add` re-quantizes all keys,
   so measure `add_ms`.

3. **Append extension (optional, coordinate with Ivan):** implement
   `append(keys, values)` in `MemoryINT8`/`MemoryINT8CUDA` by quantizing only
   the new keys and concatenating `_keys`, `scales`, `_values`. The current
   contract does not provide this.

For small CartPole memories (a few thousand entries) rebuilding per episode is
usually fine. Do not call `add` with only the newest transition.

### 6.5. Cold start

`query` on an empty memory returns `[Q, 0]`; handle it with a random action or
a heuristic. Do not call `topk` on an empty result.

---

## 7. Phase 6 checklist

- [ ] `build_memory("int8_cuda", device="cuda")` works; log `type(mem).__name__`
      and `mem.name` (to detect fallback).
- [ ] `add()` accepts CUDA float keys/values; shapes are `[N, D]` and `[N]` or
      `[N, A]`.
- [ ] `query(q, k)` returns `[Q, k]` values/scores/idx; scores sorted
      descending; `k` clipped; empty memory handled.
- [ ] No synchronization inside the memory step (no `.cpu()`, `.item()`,
      `synchronize()` except the env action).
- [ ] Fallback path works: run on CPU or with `KERNEL_READY=0` and get
      `MemoryINT8` with a warning.
- [ ] Agent runs with `fp32`, `fp16`, `int8`, `int8_cuda` via the same code.
- [ ] 3 seeds per variant; reward curves + metrics recorded.
- [ ] `results/rl_metrics.csv` and `results/rl_rewards.csv` committed.
- [ ] GPU, torch, CUDA, commit recorded.
- [ ] Short note on which memory was actually used per run.

---

## 8. Experiments to run

Suggested grid (keep it small; Colab time is limited):

- envs: `CartPole-v1` (required), optionally `LunarLander-v3`
  (`pip install "gymnasium[box2d]"`);
- variants: `fp32`, `fp16`, `int8`, `int8_cuda`;
- seeds: `0, 1, 2`;
- `D = 128`, `k = 10` (or 5), `temperature` fixed across variants;
- evaluation: greedy policy, mean reward over the last 100 episodes; measure
  `steps/s` over evaluation rollouts, not training.

Metrics CSV (`results/rl_metrics.csv`):

```csv
env,variant,seed,k,episodes,mean_reward,std_reward,steps_per_s,mean_episode_len,memory_mb,add_ms,query_ms,actual_variant,gpu,torch,commit
CartPole-v1,fp32,0,10,500,...
CartPole-v1,int8_cuda,0,10,500,...
```

Per-episode curves (`results/rl_rewards.csv`):

```csv
env,variant,seed,episode,reward,steps,epsilon
```

- `actual_variant` = `mem.name` (so a fallback is visible).
- `memory_mb` = `mem.footprint_bytes() / 2**20`.
- `add_ms` / `query_ms`: CUDA events, median after warmup; `bench/timing.py`
  has `timeit`.
- Record `commit`, `gpu`, `torch`.

Expected outcome:

- reward should be close to FP32; quantization noise is small at `D = 128/256`
  and `k = 10`;
- memory footprint should be ~4× smaller for INT8;
- speedup is modest because RL memories are small and the environment dominates
  step time; at `Q = 1` the fused kernel is not used;
- if reward degrades, check normalization/projection and `k` before blaming
  quantization.

---

## 9. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `int8_cuda` warns and returns `MemoryINT8` | `KERNEL_READY` is off, no GPU, or build failed; set `QEM_KERNEL_READY=1` before `import memory`; check `MemoryINT8CUDA.available()` |
| Build error `nvcc` / `CUDA_HOME` | CPU runtime or missing toolkit; use Colab GPU; set `TORCH_EXTENSIONS_DIR` |
| `.so: cannot open shared object file` | stale/incomplete build cache; rerun (the loader clears and rebuilds once) or set `QEM_FORCE_REBUILD=1` |
| Rebuilds every run | `TORCH_EXTENSIONS_DIR` not persistent |
| `D % 16 != 0` fallback | CUDA kernels need `D = 128/256` (multiple of 16); project to 128 |
| `k > 10` | fused path falls back to `scores + torch.topk`; still correct |
| Memory seems to forget old entries | `add()` replaces; rebuild with cumulative buffers (section 6.4) |
| Slow `add` | it re-quantizes all keys; rebuild less often or use an append extension |
| Different latencies across runs | different GPU/session; run the whole grid in one session |
| Reward collapses with INT8 | check normalization, projection scale, `k`; compare `int8` vs `int8_cuda` (should be identical) |

Kernel tests:

```bash
QEM_KERNEL_READY=1 python -m pytest tests/test_cuda.py tests/test_fused_merge.py -q -rs
```

If a kernel test fails, send the failing case, the seed, and `results/env.txt`
to Ivan. Do not change the kernels without coordinating.

---

## 10. What to hand back

1. `results/rl_metrics.csv` and `results/rl_rewards.csv`.
2. Plots: reward vs episode (mean ± std over seeds), final mean reward per
   variant, steps/s, memory footprint.
3. A short note: env, episodes, hyperparameters, what actually ran
   (`actual_variant`), any fallback warnings.
4. The commit hash and `results/env.txt`.
5. Any code changes (ideally only the RL runner; memory code stays shared).

Ivan will add the RL section to `notebooks/report.ipynb` and the final report.

---

## 11. Pointers

- `docs/PLAN.md` — phase status and remaining work.
- `report/kernel_v1_v2_report.md` — kernel design, math, measured results.
- `results/kernel_v1_validation.md` — v1/v1.1/v2 measurements on T4.
- `notebooks/colab.ipynb` — runner: tests + retrieval benchmark.
- `notebooks/report.ipynb` — tables, plots, histograms.
- `memory/base.py` — the contract you must preserve.
