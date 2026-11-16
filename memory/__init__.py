"""Memory variants and the factory used by the retrieval benchmarks.

Contract and semantics live in :mod:`memory.base`.

    >>> from memory import build_memory
    >>> mem = build_memory("int8", device="cuda")
    >>> mem.add(keys, values)
    >>> values_k, scores_k, idx_k = mem.query(queries, k=10)
"""

from __future__ import annotations

import warnings

import torch

from .base import Memory, QueryResult
from .fp16 import MemoryFP16
from .fp32 import MemoryFP32
from .int8 import MemoryINT8
from .int8_cuda import KERNEL_READY, MemoryINT8CUDA
from .quant import dequantize_int8, quantize_int8

__all__ = [
    "Memory",
    "QueryResult",
    "MemoryFP32",
    "MemoryFP16",
    "MemoryINT8",
    "MemoryINT8CUDA",
    "build_memory",
    "available_variants",
    "quantize_int8",
    "dequantize_int8",
    "KERNEL_READY",
]

_REGISTRY: dict[str, type[Memory]] = {
    "fp32": MemoryFP32,
    "fp16": MemoryFP16,
    "int8": MemoryINT8,
    "int8_cuda": MemoryINT8CUDA,
}


def normalize_kind(kind: str) -> str:
    return kind.strip().lower().replace("-", "_")


def available_variants() -> list[str]:
    """Variants that can actually run right now, in registry order."""
    available = ["fp32", "fp16", "int8"]
    try:
        if MemoryINT8CUDA.available():
            available.append("int8_cuda")
    except Exception:  # pragma: no cover - defensive
        pass
    return available


def build_memory(kind: str, device=None, *, allow_fallback: bool = True) -> Memory:
    """Create a memory variant by name.

    ``int8_cuda`` falls back to the PyTorch INT8 reference (with a warning)
    when the custom kernel is unavailable, so downstream experiments keep
    running -- set ``allow_fallback=False`` to get a hard error instead.
    """
    key = normalize_kind(kind)
    cls = _REGISTRY.get(key)
    if cls is None:
        raise ValueError(
            f"unknown memory kind {kind!r}; choose from {sorted(_REGISTRY)}"
        )

    if key == "int8_cuda" and not MemoryINT8CUDA.available():
        message = (
            "int8_cuda is unavailable "
            f"(torch.cuda.is_available()={torch.cuda.is_available()}, "
            f"KERNEL_READY={KERNEL_READY})"
        )
        if not allow_fallback:
            raise RuntimeError(message)
        warnings.warn(f"{message}; using int8 PyTorch reference", RuntimeWarning)
        return MemoryINT8(device=device)

    return cls(device=device)
