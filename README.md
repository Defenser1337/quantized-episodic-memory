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
| `MemoryINT8CUDA` | INT8 keys, custom CUDA kernel |
| `MemoryFAISS` | Optional external reference |

## Repository structure

```
quantized-episodic-memory/
├── memory/     # Memory interface, FP32/FP16/INT8 variants, CUDA kernel
├── agent/      # RL agent and environment
├── bench/      # Retrieval benchmarks and agent runs
├── results/    # CSV files and plots
├── report/     # Final report
└── README.md
```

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

_To be filled in after the experiments._

| Variant | Memory (MB) | Latency, N=1M, bs=1 (ms) | Recall@10 | Mean reward |
|---|---|---|---|---|
| FP32 | | | | |
| FP16 | | | | |
| INT8 (PyTorch) | | | | |
| INT8 (CUDA kernel) | | | | |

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
