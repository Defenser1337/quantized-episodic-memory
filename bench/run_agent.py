"""Train Monte Carlo episodic control and compare frozen retrieval backends.

Example: QEM_KERNEL_READY=1 python bench/run_agent.py --device cuda --strict-cuda
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
import time
import warnings
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.run_retrieval import resolve_device
from bench.timing import timeit
from memory import build_memory
from rl.agent import EpisodicAgent, StateEncoder

VARIANTS = ["fp32", "fp16", "int8", "int8_cuda", "int8_cuda_v1"]
METRIC_FIELDS = [
    "env", "variant", "seed", "k", "episodes", "eval_episodes", "dim",
    "mean_reward", "std_reward", "steps_per_s", "step_ms", "mean_episode_len",
    "memory_mb", "memory_entries", "host_buffer_mb", "add_ms", "query_ms",
    "actual_variant", "implementation", "fallback", "fallback_reason",
    "training_mode", "training_variant", "device", "gpu", "torch", "cuda",
    "commit", "source_sha256",
]
REWARD_FIELDS = ["env", "variant", "actual_variant", "seed", "phase",
                 "episode", "env_seed", "reward", "steps", "epsilon", "training_mode"]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", default="CartPole-v1")
    parser.add_argument("--memory", nargs="+", choices=VARIANTS, default=VARIANTS[:4])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--episodes", type=int, default=500, help="training episodes")
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--training-mode", choices=["shared", "independent"], default="shared",
                        help="shared trains FP32 once per seed; independent trains every backend")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--strict-cuda", action="store_true", help="fail instead of falling back")
    parser.add_argument("--dim", type=int, choices=[128, 256], default=128)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--capacity", type=int, default=10_000, help="entries per action")
    parser.add_argument("--temperature", type=float, default=0.02)
    parser.add_argument("--bandwidth", type=float, default=0.5)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-end", type=float, default=0.05)
    parser.add_argument("--epsilon-decay", type=float, default=0.75,
                        help="fraction of training episodes used for linear epsilon decay")
    parser.add_argument("--obs-scales", nargs="+", type=float,
                        help="required for environments other than CartPole-v1")
    parser.add_argument("--threads", type=int, default=1, help="PyTorch CPU threads")
    parser.add_argument("--timing-iters", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args(argv)
    for name in ("episodes", "eval_episodes", "k", "capacity", "threads", "timing_iters"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if not (0 <= args.epsilon_end <= args.epsilon_start <= 1 and 0 < args.epsilon_decay <= 1):
        parser.error("require 0 <= epsilon-end <= epsilon-start <= 1 and 0 < epsilon-decay <= 1")
    if not (0 <= args.gamma <= 1 and args.temperature > 0 and args.bandwidth > 0):
        parser.error("gamma must be in [0,1]; temperature and bandwidth must be positive")
    if args.warmup < 0 or any(seed < 0 for seed in args.seeds):
        parser.error("warmup and seeds must be non-negative")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.memory)) != len(args.memory):
        parser.error("seeds and memory variants must be unique")
    return args


def append_csv(path, row, fields):
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def provenance():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()
    try:
        commit = git("rev-parse", "HEAD")
        dirty = bool(git("status", "--porcelain"))
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = "unknown", True
    # Include uncommitted source in the fingerprint; HEAD alone is insufficient.
    digest = hashlib.sha256()
    for folder in ("rl", "memory", "bench"):
        for path in sorted((ROOT / folder).rglob("*")):
            if path.suffix in {".py", ".cu"}:
                digest.update(str(path.relative_to(ROOT)).encode())
                digest.update(path.read_bytes())
    return {"commit": commit, "dirty": dirty, "source_sha256": digest.hexdigest()}


def make_agent(args, seed, kind, device, n_actions, scales):
    """Compile/probe outside rollouts; capture factory and build-time fallbacks."""
    fallback_reason = ""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        try:
            if kind.startswith("int8_cuda") and device.type != "cuda":
                if args.strict_cuda:
                    raise RuntimeError("custom CUDA requested on a non-CUDA device")
                memory = build_memory("int8", device=device)
                fallback_reason = "selected device is not CUDA"
            else:
                memory = build_memory(kind, device=device, allow_fallback=not args.strict_cuda)
            if memory.name.startswith("int8_cuda"):
                memory.add(torch.ones(2, args.dim, device=device), torch.ones(2, device=device))
                memory.query(torch.ones(1, args.dim, device=device), args.k)
                torch.cuda.synchronize(device)
                memory.clear()
        except Exception as exc:
            if not kind.startswith("int8_cuda") or args.strict_cuda:
                raise
            fallback_reason = f"{type(exc).__name__}: {exc}"
            memory = build_memory("int8", device=device)
        if caught:
            fallback_reason = "; ".join(filter(None, [fallback_reason, *(str(w.message) for w in caught)]))
    if fallback_reason:
        print(f"[fallback] {kind} -> {memory.name}: {fallback_reason}", flush=True)
    memories = [memory] + [type(memory)(device=device) for _ in range(n_actions - 1)]
    encoder = StateEncoder(scales, args.dim, args.bandwidth, seed, device)
    agent = EpisodicAgent(memories, encoder, k=args.k, temperature=args.temperature,
                          capacity=args.capacity, gamma=args.gamma, seed=seed)
    return agent, fallback_reason


def rollout(env, agent, env_seed, epsilon):
    observation, _ = env.reset(seed=env_seed)
    observations, actions, rewards = [], [], []
    while True:
        action = agent.act(observation, epsilon)
        next_observation, reward, terminated, truncated, _ = env.step(action)
        observations.append(observation.copy())
        actions.append(action)
        rewards.append(float(reward))
        observation = next_observation
        if terminated or truncated:
            return observations, actions, rewards


def save_episode(args, kind, actual, seed, phase, episode, env_seed, rewards, epsilon):
    append_csv(args.out_dir / "rl_rewards.csv", {
        "env": args.env, "variant": kind, "actual_variant": actual, "seed": seed,
        "phase": phase, "episode": episode, "env_seed": env_seed,
        "reward": sum(rewards), "steps": len(rewards), "epsilon": epsilon,
        "training_mode": args.training_mode,
    }, REWARD_FIELDS)


def train(args, seed, kind, device, n_actions, scales):
    torch.manual_seed(seed)
    agent, _ = make_agent(args, seed, kind, device, n_actions, scales)
    env = gym.make(args.env)
    try:
        for episode in range(args.episodes):
            fraction = min(1.0, episode / max(1, args.episodes * args.epsilon_decay - 1))
            epsilon = args.epsilon_start + fraction * (args.epsilon_end - args.epsilon_start)
            env_seed = seed * 100_000 + episode
            observations, actions, rewards = rollout(env, agent, env_seed, epsilon)
            agent.learn_episode(observations, actions, rewards)
            save_episode(args, kind, agent.memories[0].name, seed, "train", episode,
                         env_seed, rewards, epsilon)
            if episode == 0 or (episode + 1) % 50 == 0:
                print(f"train {kind} seed={seed} episode={episode + 1} reward={sum(rewards):.0f}", flush=True)
    finally:
        env.close()
    snapshot = agent.snapshot()
    arrays = {f"{name}_{action}": value for action, pair in enumerate(snapshot)
              for name, value in zip(("observations", "returns"), pair)}
    np.savez_compressed(args.out_dir / f"rl_snapshot_{kind}_seed{seed}.npz", **arrays)
    return snapshot


def measure_retrieval(args, agent, device):
    # Pre-encode outside the add timer. Time all action memories per decision.
    payloads = [(memory, agent.encoder(obs), torch.as_tensor(values, device=device))
                for memory, obs, values in zip(agent.memories, agent.observations, agent.returns)
                if len(values)]
    query = agent.encoder(next(obs[0] for obs in agent.observations if len(obs)))
    def add():
        for memory, keys, values in payloads:
            memory.add(keys, values)
    def retrieve():
        for memory, _, _ in payloads:
            memory.query(query, args.k)
    with torch.inference_mode():
        add_ms = timeit(add, device, warmup=args.warmup, iters=args.timing_iters)["p50"]
        query_ms = timeit(retrieve, device, warmup=args.warmup, iters=args.timing_iters)["p50"]
    return add_ms, query_ms


def evaluate(args, seed, kind, snapshot, device, n_actions, scales, source):
    agent, fallback_reason = make_agent(args, seed, kind, device, n_actions, scales)
    agent.restore(snapshot)
    add_ms, query_ms = measure_retrieval(args, agent, device)
    env = gym.make(args.env)
    episodes = []
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    try:
        for episode in range(args.eval_episodes):
            env_seed = 1_000_000_000 + seed * 100_000 + episode
            _, _, rewards = rollout(env, agent, env_seed, 0.0)
            episodes.append((env_seed, rewards))
    finally:
        env.close()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    # Disk I/O and logging are outside throughput measurements. Memory is frozen.
    for episode, (env_seed, rewards) in enumerate(episodes):
        save_episode(args, kind, agent.memories[0].name, seed, "eval", episode,
                     env_seed, rewards, 0.0)
    rewards = np.array([sum(rewards) for _, rewards in episodes])
    lengths = np.array([len(rewards) for _, rewards in episodes])
    row = dict(env=args.env, variant=kind, seed=seed, k=args.k, episodes=args.episodes,
               eval_episodes=args.eval_episodes, dim=args.dim,
               mean_reward=float(rewards.mean()), std_reward=float(rewards.std()),
               steps_per_s=float(lengths.sum() / elapsed), step_ms=elapsed * 1000 / lengths.sum(),
               mean_episode_len=float(lengths.mean()), memory_mb=agent.footprint_bytes() / 2**20,
               memory_entries=sum(map(len, agent.memories)),
               host_buffer_mb=sum(obs.nbytes + values.nbytes for obs, values in snapshot) / 2**20,
               add_ms=add_ms, query_ms=query_ms, actual_variant=agent.memories[0].name,
               implementation=type(agent.memories[0]).__name__,
               fallback=kind != agent.memories[0].name, fallback_reason=fallback_reason,
               training_mode=args.training_mode,
               training_variant="fp32" if args.training_mode == "shared" else kind,
               device=str(device), gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else "none",
               torch=torch.__version__, cuda=torch.version.cuda or "none",
               commit=source["commit"], source_sha256=source["source_sha256"])
    append_csv(args.out_dir / "rl_metrics.csv", row, METRIC_FIELDS)
    print(f"eval {kind} ({row['actual_variant']}) seed={seed}: "
          f"reward={row['mean_reward']:.1f}±{row['std_reward']:.1f}, "
          f"steps/s={row['steps_per_s']:.0f}, memory={row['memory_mb']:.3f} MiB", flush=True)
    return row


def main(argv=None):
    args = parse_args(argv)
    device = resolve_device(args.device)
    torch.set_num_threads(args.threads)
    env = gym.make(args.env)
    try:
        if not isinstance(env.action_space, gym.spaces.Discrete) or env.action_space.start != 0:
            raise ValueError("the episodic agent requires zero-based discrete actions")
        if not isinstance(env.observation_space, gym.spaces.Box) or len(env.observation_space.shape) != 1:
            raise ValueError("the episodic agent requires vector observations")
        scales = args.obs_scales
        if scales is None:
            if args.env != "CartPole-v1":
                raise ValueError("supply --obs-scales for environments other than CartPole-v1")
            scales = [2.4, 2.0, 0.2095, 2.0]
        if len(scales) != env.observation_space.shape[0]:
            raise ValueError("--obs-scales must match the observation dimension")
        StateEncoder(scales, args.dim, args.bandwidth)  # validate before creating outputs
        n_actions = env.action_space.n
    finally:
        env.close()
    # Fail early for strict CUDA before spending time training a shared source.
    if args.strict_cuda:
        for kind in args.memory:
            make_agent(args, args.seeds[0], kind, device, n_actions, scales)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for filename in ("rl_metrics.csv", "rl_rewards.csv", "rl_config.json"):
        if (args.out_dir / filename).exists():
            raise FileExistsError(f"{filename} exists; choose a fresh --out-dir to avoid mixing runs")
    source = provenance()
    metadata = {"args": vars(args), "scales": scales, "source": source,
                "platform": platform.platform(), "python": sys.version,
                "packages": {name: importlib.metadata.version(name) for name in
                             ("torch", "gymnasium", "numpy", "pandas", "matplotlib")}}
    (args.out_dir / "rl_config.json").write_text(json.dumps(metadata, indent=2, default=str) + "\n")
    for seed in args.seeds:
        shared = train(args, seed, "fp32", device, n_actions, scales) if args.training_mode == "shared" else None
        for kind in args.memory:
            snapshot = shared if shared is not None else train(args, seed, kind, device, n_actions, scales)
            evaluate(args, seed, kind, snapshot, device, n_actions, scales, source)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
