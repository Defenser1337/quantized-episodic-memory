"""Summarize an RL experiment directory and plot rewards/throughput/storage."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("results"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--window", type=int, default=20)
    args = parser.parse_args(argv)
    if args.window <= 0:
        parser.error("--window must be positive")
    metrics = pd.read_csv(args.input_dir / "rl_metrics.csv")
    rewards = pd.read_csv(args.input_dir / "rl_rewards.csv")
    output = args.output_dir or args.input_dir / "rl_figures"
    output.mkdir(parents=True, exist_ok=True)
    keys = ["env", "variant", "actual_variant", "training_mode", "device"]
    summary = metrics.groupby(keys, sort=False).agg(
        seeds=("seed", "nunique"), mean_reward=("mean_reward", "mean"),
        reward_std_across_seeds=("mean_reward", "std"),
        steps_per_s=("steps_per_s", "mean"), steps_per_s_std=("steps_per_s", "std"),
        memory_mb=("memory_mb", "mean"), memory_mb_std=("memory_mb", "std"),
        query_ms=("query_ms", "mean"), add_ms=("add_ms", "mean"),
    ).reset_index()
    summary.to_csv(output / "rl_summary.csv", index=False)
    print(summary.to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    for axis, phase in zip(axes, ("train", "eval")):
        data = rewards[rewards.phase == phase].copy()
        for (variant, actual), group in data.groupby(["variant", "actual_variant"], sort=False):
            table = group.pivot(index="episode", columns="seed", values="reward").sort_index()
            if phase == "train":
                table = table.rolling(args.window, min_periods=1).mean()
            mean, std = table.mean(axis=1), table.std(axis=1).fillna(0)
            label = variant if variant == actual else f"{variant} → {actual} (fallback)"
            axis.plot(mean.index + 1, mean, label=label)
            axis.fill_between(mean.index + 1, mean - std, mean + std, alpha=0.15)
        axis.set(xlabel="Episode", ylabel="Return",
                 title=(f"Training ({args.window}-episode rolling mean)" if phase == "train"
                        else "Frozen greedy evaluation"))
        axis.legend(fontsize=8)
        axis.grid(alpha=0.2)
    fig.suptitle(f"{metrics.env.iloc[0]} · {metrics.training_mode.iloc[0]} training · "
                 f"{metrics.device.iloc[0]} · bands: SD across seeds")
    fig.savefig(output / "rl_reward_curves.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    labels = [row.variant if row.variant == row.actual_variant else
              f"{row.variant}\n→ {row.actual_variant} fallback" for row in summary.itertuples()]
    for axis, (column, error, title) in zip(axes, [
        ("mean_reward", "reward_std_across_seeds", "Mean evaluation return"),
        ("steps_per_s", "steps_per_s_std", "Evaluation steps/s"),
        ("memory_mb", "memory_mb_std", "Stored keys + scales + values (MiB)"),
    ]):
        axis.bar(np.arange(len(summary)), summary[column],
                 yerr=summary[error].fillna(0), capsize=4)
        axis.set_xticks(np.arange(len(summary)), labels, rotation=20, ha="right", fontsize=8)
        axis.set_title(title, fontsize=10)
        axis.grid(axis="y", alpha=0.2)
    fig.suptitle(f"{metrics.env.iloc[0]} · {metrics.device.iloc[0]} · mean ± SD across seeds")
    fig.savefig(output / "rl_comparison.png", dpi=160)
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
