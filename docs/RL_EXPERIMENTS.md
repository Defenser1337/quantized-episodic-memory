# RL integration and experiment protocol

The RL implementation uses the existing `Memory` interface without modifying
the memory implementations or CUDA sources. It runs on CPU for development and
uses the custom CUDA kernel when a compatible GPU and toolkit are available.

## Setup

Use Python 3.12 (or another version with a PyTorch wheel):

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install torch -r requirements.txt
python -m pytest
```

For NVIDIA hosts, install a PyTorch build matching that host's CUDA setup.
No CUDA compiler or GPU is required for CPU tests or the reference experiment.

## Agent

`rl/agent.py` implements a gradient-free, NEC-style episodic controller. It
does not implement the trained neural encoder, differentiable dictionary, or
TD updates of full Neural Episodic Control.

- A fixed, seeded random Fourier encoder maps observations to 128 dimensions.
  Paired sine/cosine features have unit norm. Their dot product approximates an
  RBF kernel and retains information about observation magnitude. The encoder
  is identical for all backends within a seed and never changes during training.
- CartPole observation scales are `[2.4, 2.0, 0.2095, 2.0]`, in Gymnasium's
  observation order. RBF bandwidth is 0.5. These are fixed feature scales, not
  statistics fit on evaluation states.
- Each action has its own memory of `(state embedding, discounted return)`.
  The value of an action is the softmax-weighted mean of its k nearest returns
  (`k=10`, temperature `0.02`). The greedy action maximizes this estimate.
  Separate action memories avoid assigning fake zero targets to unobserved
  actions. An action with no experience is tried before querying values.
- Training uses Monte Carlo returns with gamma 0.99. Both true termination and
  the environment time limit end the finite-horizon return; there is no
  bootstrapping across truncation. Episodes update all visited action targets.
- Epsilon decays linearly from 1.0 to 0.05 over the first 75% of training
  episodes, then stays at 0.05. No heuristic or expert actions are used.
- CPU experience buffers keep the latest 10,000 transitions per action. After
  each episode, memories are rebuilt from the retained buffers because `add`
  replaces contents. There is no per-step replacement with a single sample.
  Eviction is FIFO; duplicate observations are retained as separate samples.
- The environment must have vector observations and zero-based discrete
  actions. CartPole-v1 is the default. Other environments require explicit
  `--obs-scales`; LunarLander also requires Gymnasium's optional Box2D extras.

## Controlled and independent experiments

The default `--training-mode shared` trains one FP32 source agent per seed and
evaluates the *same frozen observations and returns* with FP32, FP16, INT8, and
INT8 CUDA memories. This isolates retrieval/storage precision effects from
differences in training data. It is a frozen-policy precision experiment, not
four independent training runs. Training curves contain the FP32 source only.

`--training-mode independent` trains a separate agent with each backend and
then evaluates its frozen memory. This measures the effect of quantization
throughout learning as well as during evaluation. It can produce different
memory contents, sizes and trajectories across backends. Keep these two
protocols in separate output directories.

For each seed, all backends use the same projection and evaluation reset seeds.
Evaluation seeds are disjoint from training seeds for the default protocol.
Evaluation uses epsilon zero and performs no memory updates. Returns are
reported over 100 new evaluation episodes, rather than over exploratory
training episodes. Closed-loop trajectories can diverge after a tiny retrieval
change; paired reset seeds do not make later observations identical.

```bash
# Full local reference experiment: 500 training episodes, 100 eval, three seeds.
python bench/run_agent.py --device cpu --seeds 0 1 2 \
  --out-dir results/cpu_reference
python bench/plot_agent.py --input-dir results/cpu_reference

# Independent training, same defaults, fresh output directory.
python bench/run_agent.py --device cpu --training-mode independent \
  --out-dir results/cpu_independent

# Fast correctness smoke test (not a reward-performance result).
python bench/run_agent.py --device cpu --episodes 5 --eval-episodes 3 \
  --seeds 0 --timing-iters 3 --out-dir results/smoke
```

## Actual CUDA experiment

Run on an NVIDIA machine or a Colab GPU runtime:

For Colab, `notebooks/rl_cuda_colab.ipynb` is the complete runner. Upload the
provided local project ZIP when prompted; it refuses CUDA fallbacks, validates
the result grid, records the GPU environment, and downloads a result archive.
The upload step is necessary while the RL implementation has not been pushed.

```bash
export QEM_KERNEL_READY=1
export TORCH_EXTENSIONS_DIR="$PWD/.torch_extensions"
python -m pytest tests/test_cuda.py tests/test_fused_merge.py -q -rs
python bench/run_agent.py --device cuda --strict-cuda --seeds 0 1 2 \
  --memory fp32 fp16 int8 int8_cuda --out-dir results/gpu_shared
python bench/plot_agent.py --input-dir results/gpu_shared
```

The runner probes the kernel before training/evaluation so compilation is
outside timing. `--strict-cuda` fails before shared training if a requested
custom backend cannot run. Without strict mode, missing GPU, a disabled kernel
gate, or a build failure produces an explicitly labeled INT8 PyTorch fallback.
Each metric row records the requested variant, actual variant, class, and reason.

A decision queries each action memory separately with batch size one. That
uses the existing v1 score kernel plus `torch.topk`; the fused v2 path requires
a query batch of at least eight. This demo does not claim to exercise fused v2.

## Outputs and measurement boundaries

- `rl_metrics.csv`: one row per backend/seed, including evaluation reward mean
  and population SD, rollout steps/s, step time, memory MiB, timings, actual
  implementation, fallback reason, device, GPU, torch/CUDA versions and source.
- `rl_rewards.csv`: episode-level train/eval returns, epsilon and reset seeds.
- `rl_config.json`: full CLI configuration, feature scales, Python/platform,
  package versions, HEAD, dirty status and a hash over RL, benchmark and memory
  source files. The hash includes uncommitted source. HEAD alone does not
  identify a local implementation.
- `rl_snapshot_<training-backend>_seed<seed>.npz`: raw observation and return
  buffers per action, used to reproduce the frozen memories. Reconstruct the
  encoder using that seed and `rl_config.json`.
- `rl_figures/rl_summary.csv`, `rl_reward_curves.png`, `rl_comparison.png`:
  mean and sample SD across seed-level results. Training curves first apply a
  rolling mean within each seed. Plot legends explicitly label fallbacks.

`steps_per_s` measures the full evaluation rollout: reset, encoding, retrieval,
policy, action transfer, environment step and Python trajectory collection.
Logging and disk I/O, training, memory rebuilds, kernel compilation, and timing
warmups are excluded. CUDA is synchronized only at rollout timing boundaries;
the policy does one `.item()` per decision at the Gymnasium action boundary.
No synchronization is inserted inside `Memory.query`.

`query_ms` is the warmup-adjusted median to query all action memories for one
pre-encoded, fixed representative state. It excludes encoding and policy math;
it is a microbenchmark, not the distribution of queries along the rollout.
`add_ms` is the median to replace all action memories with pre-encoded data,
including quantization. CUDA uses events; CPU uses a monotonic wall clock.
Neither metric includes episode-level CPU buffer maintenance or encoding.

`memory_mb` sums resident keys, scales and scalar FP32 return payloads across
action memories. It excludes encoder tensors, allocator/workspace overhead,
transient full-precision rebuild inputs and CPU replay buffers. `host_buffer_mb`
separately reports one copy of the raw observations/returns payload; source
snapshots and restore copies can temporarily increase host memory. INT8 does
not retain an additional full FP32 embedding cache on the device. Reference
INT8 still materializes dequantized keys transiently on each query.

CPU FP16 uses the existing implementation's FP32 arithmetic over half storage.
CPU results therefore do not compare half-precision GPU compute performance.
CUDA fallback rows are not evidence of custom kernel latency or correctness.

Existing output files are never silently overwritten or mixed with another
experiment. Use a new directory for each run. On interruption, CSVs contain
completed episodes/backend evaluations; there is no automatic resume.

## Validation

`tests/test_agent.py` covers finite-horizon return assignment, action-specific
value estimates, deterministic embeddings, preserving cumulative history under
replacement semantics, capacity limits, frozen evaluation, both Gymnasium
episode boundary conditions, full CPU runner output, paired evaluation seeds,
fallback labeling and strict-CUDA failure before training. Existing memory and
CUDA correctness tests remain unchanged.

The local machine has no NVIDIA GPU. CPU experiments validate integration and
reference behavior; an actual custom-kernel RL run remains required on a GPU
host. Interpret reward differences from the saved CSVs, without assuming that
quantization preserves closed-loop reward or that a small RL memory is faster.
