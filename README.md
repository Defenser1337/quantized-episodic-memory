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
├── tests/             # Contract, quantization and kernel-vs-reference tests
├── notebooks/         # colab.ipynb (runner), report.ipynb (tables/plots/histograms)
├── results/           # CSV files (plots are regenerated locally)
├── report/            # Final report
├── docs/PLAN.md       # Ordered work plan (quantization + CUDA kernel)
└── README.md
```

## Project status

Phases 0–4 are implemented: shared `Memory` contract, FP32 / FP16 / INT8
PyTorch references, symmetric per-row INT8 quantization, retrieval benchmark,
kernel v1 (one warp per pair), tiled v1.1 (8 queries per block, keys staged in
shared memory) and fused top-k v2 (per-query top-10 candidates in registers,
merged on the host). On a T4, v1 gives 1.2–2.25× over FP32 and 4.3–9.8× over
the INT8 PyTorch reference at `batch = 1` and `N ≥ 100k`, with identical
recall. Tiling and v2 target the `batch = 64` regression where v1 re-reads keys
per query. The v1.1/v2 GPU validation and final grid are the next step; see
`report/kernel_v1_v2_report.md`.

This branch covers the memory/quantization/CUDA part only.

## Development

```bash
pip install -r requirements.txt
pip install torch              # Colab already ships a CUDA build
pytest                         # works on CPU; CUDA tests skip automatically

python bench/run_retrieval.py --n 10000 --dim 128 --batch 1 4 --iters 20
```

On Colab open `notebooks/colab.ipynb` and set `REPO_URL` to your fork. Set
`TORCH_EXTENSIONS_DIR` to a persistent directory so `load_inline` caches the
compiled kernel between sessions.

## Setup

```bash
git clone https://github.com/<user>/quantized-episodic-memory.git
cd quantized-episodic-memory
pip install torch gymnasium numpy pandas matplotlib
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
```

> Script names are placeholders and may change as the project develops.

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

Preliminary, Tesla T4 (`sm_75`), `N = 1M`, `D = 256`, `k = 10`. Latency is
median p50 at `batch = 1`; recall@10 is measured at `batch = 64` (one query is
too noisy: one flipped near-tie reads as recall 0.9). Raw rows:
`results/retrieval.csv`; analysis: `results/kernel_v1_validation.md`.

| Variant | Memory (MB) | Latency, N=1M, bs=1 (ms) | Recall@10 | Mean reward |
|---|---:|---:|---:|---|
| FP32 | 980.4 | 4.28 | 1.000 | — |
| FP16 | 492.1 | 2.43 | 0.992 | — |
| INT8 (PyTorch) | 251.8 | 19.04 | 0.975 | — |
| INT8 (CUDA kernel) | 251.8 | 2.11 | 0.975 | — |

At `batch = 64` the original v1 was slower than FP32 (0.15× at `N = 1M`): it
re-read every key row per query. Tiling and fused top-k v2 are implemented to
fix this; their measured numbers are pending. The negative v1 result stays in
the report because it motivates the optimization.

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
