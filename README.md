# quantized-episodic-memory

> Course project: INT8-quantized episodic memory with a custom CUDA top-k kernel for fast, compact retrieval in AI and RL agents.

## Motivation

Agents with episodic memory store embeddings of past experience and retrieve the most similar entries at every step. On large memories this nearest-neighbor search is bound by GPU memory bandwidth. This project stores memory keys in INT8 (4x smaller than FP32) and reads them with a custom CUDA kernel that dequantizes in registers, aiming for faster and smaller retrieval with little loss in recall and agent behavior.

The same memory component serves two use cases:
- **AI agents (LLM harness):** long-term memory over text embeddings (notes, dialogue history, tool outputs).
- **RL agents:** a kNN-style episodic memory (Neural Episodic Control style) in a lightweight environment.

No model is trained from scratch: quantization is post-training, embeddings come from a pretrained encoder, and the RL demo uses a gradient-free kNN policy.

## Method

- **Quantization:** symmetric INT8, one scale per key vector (`scale = max|x| / 127`). Queries stay in FP16/FP32.
- **Kernel v1:** one warp per key row, vectorized INT8 loads, warp-shuffle reduction, per-row scale applied at the end; top-k via `torch.topk`.
- **Kernel v2:** fused top-k with per-block candidates in shared memory, merged in a second pass.
- **Optional:** INT8 queries with `__dp4a`.

## Memory interface

```python
class Memory:
    def add(self, keys, values): ...   # keys: [B, D], values: [B]
    def query(self, q, k): ...         # returns values [B, k], scores [B, k], idx [B, k]
```

| Class | Description |
|---|---|
| `MemoryFP32` | Baseline, `matmul + topk` |
| `MemoryFP16` | Half-precision baseline |
| `MemoryINT8` | INT8 keys, PyTorch reference |
| `MemoryINT8CUDA` | INT8 keys, tiled CUDA scores + fused top-k v2 |
| `MemoryINT8CUDAV1` | Ablation: tiled CUDA scores + `torch.topk` |
| `MemoryFAISS` | Optional external reference |

## Repository structure

```
quantized-episodic-memory/
├── memory/            # Memory contract, FP32/FP16/INT8 variants, quantization
│   └── kernels/       # CUDA sources (int8_dot.cu, top-k later)
├── bench/             # Retrieval benchmark and timing utilities
├── rl/                # Fixed state encoder and Monte Carlo episodic agent
├── tests/             # Contract, quantization and kernel-vs-reference tests
├── notebooks/         # colab.ipynb (runner), report.ipynb (tables/plots), demo.ipynb (final demo)
├── results/           # CSV files (plots are regenerated locally)
├── report/            # Final report
├── docs/PLAN.md       # Ordered work plan (quantization + CUDA kernel)
├── docs/PHASE6_RL_INTEGRATION.md  # RL hand-off: API, usage, experiment protocol
└── README.md
```

## Project status

Phases 0–4 are implemented: shared `Memory` contract, FP32 / FP16 / INT8
PyTorch references, symmetric per-row INT8 quantization, retrieval benchmark,
kernel v1 (one warp per pair), tiled v1.1 (8 queries per block, keys staged in
shared memory) and fused top-k v2 (per-query top-10 candidates in registers,
merged on the host). On a T4, at `N = 1M, D = 256, batch = 64` v2 is 3.10×
faster than v1 and 1.23× faster than v1.1, with identical recall; it is still
2.19× slower than FP32 there. At `batch = 1` both CUDA variants take the v1
path and beat FP32 by ~2.15× and INT8 PyTorch by ~9.5×. See
`report/kernel_v1_v2_report.md` and `notebooks/report.ipynb`.

The fused path uses a batch-aware cutoff based on a three-repeat T4 run:
`Q >= 64` uses v2 from `N >= 100k`; `8 <= Q < 64` uses v2 from `N >= 1M`.
Below each cutoff, tiled scores plus `torch.topk` avoid fused-kernel overhead.
Raw measurements and environment details are in `results/v2_colab_20261201/`.

The RL runner is implemented in `bench/run_agent.py`; see
`docs/RL_EXPERIMENTS.md` for the protocol, CPU results, and strict GPU commands.

## Development

```bash
pip install -r requirements.txt
pip install torch              # Colab already ships a CUDA build
pytest                         # works on CPU; CUDA tests skip automatically

python bench/run_retrieval.py --n 10000 --dim 128 --batch 1 4 --iters 20
```

For the focused v2 dispatch and crossover benchmark, open
`notebooks/v2_tuning_colab.ipynb`. Upload a ZIP of the local checkout; it
validates the dispatch boundaries, compares v1.1 with v2, and downloads the CSV
results and plots without requiring a GitHub clone in Colab.

For the broader retrieval grid, open `notebooks/colab.ipynb` and set the
repository owner, name, and branch. Set `TORCH_EXTENSIONS_DIR` to a persistent
directory so `load_inline` caches the compiled kernel between sessions.

For the RL GPU experiment, open `notebooks/rl_cuda_colab.ipynb`. It uses a
source ZIP, strict CUDA checks, the full three-seed run, result validation,
plots, and a downloadable result archive.

## Setup

```bash
git clone https://github.com/<user>/quantized-episodic-memory.git
cd quantized-episodic-memory
pip install torch gymnasium numpy pandas matplotlib ninja
# optional
pip install faiss-cpu sentence-transformers
```

Requirements: NVIDIA GPU with CUDA toolkit (Google Colab T4 is enough). The kernel is compiled on first import via `torch.utils.cpp_extension.load_inline`.

## Usage

```bash
# Retrieval benchmark (latency, memory, recall@k)
python bench/run_retrieval.py --n 10000 100000 500000 1000000 --dim 128 --k 10

# RL agent with different memory types
python bench/run_agent.py --env CartPole-v1 --memory fp32 fp16 int8 int8_cuda --seeds 0 1 2
python bench/plot_agent.py --input-dir results
```

The agent defaults to shared FP32 training and frozen, paired evaluation across
backends. To train each backend separately, pass `--training-mode independent`.
For an actual custom-kernel comparison, use
`QEM_KERNEL_READY=1 python bench/run_agent.py --device cuda --strict-cuda`.
CPU runs label CUDA requests as INT8 reference fallbacks. Use a fresh
`--out-dir` for each experiment; existing RL result files are never overwritten.

## Experiments

**1. Retrieval benchmark**
- Memory size N: 10k to 1M; dimension D: 128, 256, 384; query batch: 1 and 64; k = 10.
- Data: random vectors and real text embeddings.
- Metrics: median latency (after warmup, CUDA events), memory footprint, recall@k vs. exact FP32 search, score error.

**2. RL demo**
- Environment: CartPole or LunarLander (Gymnasium), kNN policy over episodic memory.
- Runs: FP32 / FP16 / INT8 memory, 3 seeds.
- Metrics: mean reward, step time, steps/s.

## Results

### RL-интеграция: результаты на GPU

RL-часть реализована и проверена на Tesla T4 с настоящим
`MemoryINT8CUDA`, без fallback. Контролируемый эксперимент использует одинаковые
замороженные воспоминания для всех backend-вариантов: 3 seed, 500 обучающих и
100 оценочных эпизодов на seed.

| Backend | Средняя награда | Query, мс | Шагов/с | Память, MiB |
|---|---:|---:|---:|---:|
| FP32 | 320.25 ± 51.59 | 0.217 | 1486 | 9.842 |
| FP16 | 315.13 ± 45.76 | 0.379 | 1298 | 4.959 |
| INT8 PyTorch | 322.95 ± 56.27 | 0.418 | 1320 | 2.594 |
| INT8 CUDA | 321.71 ± 55.34 | 0.233 | 1459 | 2.594 |

CUDA-ядро ускоряет запрос относительно PyTorch INT8 в **1.79×** и сохраняет
качество агента, используя в **3.79×** меньше памяти, чем FP32. На небольшой
памяти CartPole FP32 всё ещё быстрее CUDA-ядра примерно на 7% по времени одного
query; это ожидаемое ограничение проекта. Полный разбор на русском:
[`report/rl_gpu_report_ru.md`](report/rl_gpu_report_ru.md). Исходные GPU-результаты:
[`results/gpu_shared/`](results/gpu_shared/).

Финальный демо-ноутбук для защиты: [`notebooks/demo.ipynb`](notebooks/demo.ipynb).
Он показывает квантование, retrieval-результаты, live-проверку CUDA-ядра,
RL-метрики и короткий live-прогон агента на замороженной памяти.

### Retrieval benchmark

Preliminary, Tesla T4 (`sm_75`), `N = 1M`, `D = 256`, `k = 10`. Latency is
median p50; recall@10 is measured at `batch = 64` (one query is too noisy: one
flipped near-tie reads as recall 0.9). Raw rows: `results/retrieval.csv`;
analysis: `results/kernel_v1_validation.md` and
`report/kernel_v1_v2_report.md`.

`batch = 1`:

| Variant | Memory (MB) | Latency (ms) | Recall@10 | Mean reward |
|---|---:|---:|---:|---|
| FP32 | 980.4 | 4.27 | 1.000 | — |
| FP16 | 492.1 | 2.37 | 0.992 | — |
| INT8 (PyTorch) | 251.8 | 18.89 | 0.975 | — |
| INT8 CUDA v1 (historical) | 251.8 | 2.11 | 0.975 | — |
| INT8 CUDA v1.1 (tiled + topk) | 251.8 | 1.97 | 0.975 | — |
| INT8 CUDA v2 (fused top-k) | 251.8 | 1.98 | 0.975 | — |

`batch = 64`, where tiling and fusion matter:

| Variant | Latency (ms) | vs FP32 |
|---|---:|---:|
| FP32 | **20.15** | 1.00× |
| FP16 | **11.67** | 1.73× faster |
| INT8 (PyTorch) | 31.57 | 0.64× |
| INT8 CUDA v1 (historical) | 136.66 | 0.15× |
| INT8 CUDA v1.1 (tiled + topk) | 54.09 | 0.37× |
| INT8 CUDA v2 (fused top-k) | 44.09 | 0.46× |

v2 is 3.10× faster than v1 and 1.23× faster than v1.1 in the earlier run, but still loses to
cuBLAS at batch = 64. At `N = 10k, D = 128, batch = 64` fused overhead
dominates (2.69 ms vs v1.1 0.49 ms), so fusion is not used at 10k. The later
three-repeat T4 run supports the 100k cutoff for `Q=64` but shows that `Q=8`
needs a higher 1M cutoff. The detailed batch-aware results are in
`results/v2_colab_20261201/README.md`.

![Latency vs N, D=256](report/figures/latency_d256.png)

![Error histograms for tiled v1.1 and fused v2](report/figures/error_histograms.png)

## Expected findings and limitations

- No speedup is expected for small memories (below roughly 50k entries) because kernel launch overhead dominates.
- A naive kernel may lose to cuBLAS at large query batch sizes; this is reported as a finding.
- Typical agent memories are small, so the main benefits at that scale are the 4x memory saving and scalability, not raw latency.
- RL environments used here keep the memory small, so the RL speedup is modest; the demo mainly shows that quantization does not break behavior.

## Team

- **Memory, quantization, CUDA kernel, retrieval benchmark:** Ivan (Defenser1337)
- **RL agent, environment, reward evaluation:** Darweshi (...)

## License

_TBD_
