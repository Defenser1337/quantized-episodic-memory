"""CUDA-event timing utilities (with a CPU fallback for local smoke tests)."""

from __future__ import annotations

import statistics
import time
from typing import Callable

import torch


def _is_cuda(device) -> bool:
    if isinstance(device, str):
        return device == "cuda" or device.startswith("cuda:")
    return torch.device(device).type == "cuda"


def timeit(
    fn: Callable[[], object],
    device,
    *,
    warmup: int = 10,
    iters: int = 50,
) -> dict[str, float]:
    """Time ``fn`` and return ``p50``/``p90``/``mean``/``min`` in milliseconds.

    Warmup calls are not measured. On CUDA every iteration is bracketed by its
    own pair of events; a single ``synchronize`` at the end keeps overhead low.
    """
    if iters <= 0:
        raise ValueError("iters must be positive")
    for _ in range(max(0, warmup)):
        fn()

    if _is_cuda(device):
        torch.cuda.synchronize()
        pairs = []
        for _ in range(iters):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            pairs.append((start, end))
        torch.cuda.synchronize()
        samples = [start.elapsed_time(end) for start, end in pairs]
    else:
        samples = []
        for _ in range(iters):
            t0 = time.perf_counter()
            fn()
            samples.append((time.perf_counter() - t0) * 1e3)

    return summarize(samples)


def summarize(samples: list[float]) -> dict[str, float]:
    ordered = sorted(samples)
    n = len(ordered)
    p90_index = min(n - 1, max(0, int(round(0.9 * (n - 1)))))
    return {
        "p50": statistics.median(ordered),
        "p90": ordered[p90_index],
        "mean": statistics.fmean(ordered),
        "min": ordered[0],
    }
