"""Retrieval benchmark: latency + footprint + recall@k for every memory variant.

Examples
--------
Small smoke run (works on CPU too)::

    python bench/run_retrieval.py --n 10000 --dim 64 --batch 4 --iters 10 \
        --variants fp32 fp16 int8

Colab T4 grid from the project plan::

    python bench/run_retrieval.py --n 10000 100000 500000 1000000 \
        --dim 128 256 --batch 1 64 --k 10

Each (variant, N, D, batch) combination appends one row to
``results/retrieval.csv``; the script never overwrites previous runs.
"""

from __future__ import annotations

import argparse
import csv
import platform
import subprocess
import sys
import time
import warnings
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.data import make_retrieval_data  # noqa: E402
from bench.timing import timeit  # noqa: E402
from memory import build_memory, available_variants  # noqa: E402

CSV_FIELDS = [
    "variant",
    "n",
    "dim",
    "batch",
    "k",
    "add_ms",
    "latency_ms_p50",
    "latency_ms_p90",
    "latency_ms_mean",
    "footprint_mb",
    "recall_at_k",
    "score_err_max",
    "score_err_mean",
    "gpu",
    "torch",
    "commit",
]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, nargs="+", default=[10_000, 100_000, 500_000, 1_000_000])
    parser.add_argument("--dim", type=int, nargs="+", default=[128, 256])
    parser.add_argument("--batch", type=int, nargs="+", default=[1, 64])
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--variants", nargs="+", default=None,
                        help="default: every variant available on this device")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-recall", action="store_true",
                        help="skip exact FP32 reference (saves time and memory)")
    parser.add_argument("--out", default=str(ROOT / "results" / "retrieval.csv"))
    return parser.parse_args(argv)


def resolve_device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("--device cuda requested, but CUDA is not available")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def exact_topk(keys: torch.Tensor, queries: torch.Tensor, k: int, chunk: int = 16):
    """Exact FP32 top-k indices, chunked over queries to bound memory."""
    k = min(k, keys.shape[0])
    chunks = []
    for start in range(0, queries.shape[0], chunk):
        sim = queries[start:start + chunk] @ keys.t()
        chunks.append(torch.topk(sim, k, dim=1).indices)
    return torch.cat(chunks, dim=0)


def scores_at(keys: torch.Tensor, queries: torch.Tensor, idx: torch.Tensor, chunk: int = 16):
    """Exact FP32 scores for the given indices (same shape as ``idx``)."""
    chunks = []
    for start in range(0, queries.shape[0], chunk):
        sim = queries[start:start + chunk] @ keys.t()
        chunks.append(sim.gather(1, idx[start:start + chunk]))
    return torch.cat(chunks, dim=0)


def recall_at_k(pred: torch.Tensor, exact: torch.Tensor) -> float:
    hits = 0.0
    for row_pred, row_exact in zip(pred.tolist(), exact.tolist()):
        hits += len(set(row_pred) & set(row_exact))
    return hits / (pred.shape[0] * pred.shape[1])


def append_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def measure_add(kind: str, keys: torch.Tensor, values: torch.Tensor, device) -> tuple[float, object]:
    """Build the memory with ``add`` and time it once (includes quantization)."""
    if device.type == "cuda":
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        memory = build_memory(kind, device=device)
        memory.add(keys, values)
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end), memory

    t0 = time.perf_counter()
    memory = build_memory(kind, device=device)
    memory.add(keys, values)
    return (time.perf_counter() - t0) * 1e3, memory


def main(argv=None) -> int:
    args = parse_args(argv)
    device = resolve_device(args.device)
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else platform.processor() or "cpu"

    variants = args.variants or available_variants()
    max_batch = max(args.batch)

    print(f"device={device} gpu={gpu} torch={torch.__version__}")
    print(f"variants={variants} n={args.n} dim={args.dim} batch={args.batch} k={args.k}")
    print(f"results -> {args.out}")

    rows: list[dict] = []
    for n in args.n:
        for d in args.dim:
            data = make_retrieval_data(n, d, max_batch, device, seed=args.seed)
            exact_idx = None
            if not args.no_recall:
                exact_idx = exact_topk(data.keys, data.queries, args.k)

            for batch in args.batch:
                queries = data.queries[:batch]

                for kind in variants:
                    try:
                        add_ms, memory = measure_add(kind, data.keys, data.values, device)
                        timing = timeit(
                            lambda: memory.query(queries, args.k),
                            device,
                            warmup=args.warmup,
                            iters=args.iters,
                        )
                        result = memory.query(queries, args.k)

                        recall = float("nan")
                        err_max = float("nan")
                        err_mean = float("nan")
                        if exact_idx is not None:
                            recall = recall_at_k(result.idx, exact_idx[:batch])
                            if result.idx.numel():
                                ref = scores_at(data.keys, queries, result.idx)
                                diff = (result.scores - ref).abs()
                                err_max = float(diff.max())
                                err_mean = float(diff.mean())
                    except Exception as exc:  # unavailable variant -> warn and continue
                        warnings.warn(f"{kind} skipped (n={n}, d={d}, batch={batch}): {exc}")
                        continue

                    row = {
                        "variant": kind,
                        "n": n,
                        "dim": d,
                        "batch": batch,
                        "k": args.k,
                        "add_ms": round(add_ms, 4),
                        "latency_ms_p50": round(timing["p50"], 4),
                        "latency_ms_p90": round(timing["p90"], 4),
                        "latency_ms_mean": round(timing["mean"], 4),
                        "footprint_mb": round(memory.footprint_bytes() / 2**20, 3),
                        "recall_at_k": round(recall, 5) if recall == recall else "nan",
                        "score_err_max": round(err_max, 6) if err_max == err_max else "nan",
                        "score_err_mean": round(err_mean, 8) if err_mean == err_mean else "nan",
                        "gpu": gpu,
                        "torch": torch.__version__,
                        "commit": git_commit(),
                    }
                    append_row(Path(args.out), row)
                    rows.append(row)
                    print(
                        f"n={n:>8} d={d:>3} b={batch:>3} {kind:<10} "
                        f"p50={timing['p50']:8.3f} ms  "
                        f"mem={row['footprint_mb']:8.2f} MB  "
                        f"recall@k={recall:.4f}  err={err_mean:.2e}"
                    )
                    del memory

            del data
            if device.type == "cuda":
                torch.cuda.empty_cache()

    if rows:
        print("\nMarkdown summary (median latency):")
        print("| variant | n | d | batch | p50 ms | MB | recall@k |")
        print("|---|---|---|---|---|---|---|")
        for row in rows:
            print(
                f"| {row['variant']} | {row['n']} | {row['dim']} | {row['batch']} | "
                f"{row['latency_ms_p50']} | {row['footprint_mb']} | {row['recall_at_k']} |"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
