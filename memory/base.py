"""Shared contract for every memory variant.

Contract (do not change without updating every variant and the tests):

``add(keys, values)``
    * ``keys``   -- ``[N, D]`` floating point tensor on any device.
    * ``values`` -- ``[N]`` or ``[N, ...]``; first dimension must be ``N``.
    * Replaces the current contents. ``N == 0`` clears the memory.

``query(q, k)``
    * ``q`` -- ``[Q, D]`` floating point tensor.
    * Returns ``QueryResult(values [Q, k], scores [Q, k] float32,
      idx [Q, k] int64)``.
    * Scores are dot products, sorted descending. ``k`` is clipped to
      ``len(memory)``; an empty memory returns tensors with shape ``[Q, 0]``.

``scores(q)`` returns the raw ``[Q, N]`` float32 score matrix. Only variants
that fuse top-k into a custom kernel override :meth:`Memory.query`; everything
else gets top-k for free from the shared implementation below.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import NamedTuple

import torch


class QueryResult(NamedTuple):
    """Result of :meth:`Memory.query`; unpacks as ``values, scores, idx``."""

    values: torch.Tensor
    scores: torch.Tensor
    idx: torch.Tensor


def empty_result(num_queries: int, device, values_dtype: torch.dtype) -> QueryResult:
    return QueryResult(
        values=torch.empty((num_queries, 0), dtype=values_dtype, device=device),
        scores=torch.empty((num_queries, 0), dtype=torch.float32, device=device),
        idx=torch.empty((num_queries, 0), dtype=torch.int64, device=device),
    )


def validate_keys(keys: torch.Tensor) -> torch.Tensor:
    if not torch.is_tensor(keys):
        raise TypeError(f"keys must be a tensor, got {type(keys).__name__}")
    if keys.dim() != 2:
        raise ValueError(f"keys must be [N, D], got shape {tuple(keys.shape)}")
    if not keys.is_floating_point():
        raise TypeError(f"keys must be floating point, got {keys.dtype}")
    return keys


def prepare_queries(q: torch.Tensor, dim: int, device) -> torch.Tensor:
    if not torch.is_tensor(q):
        raise TypeError(f"queries must be a tensor, got {type(q).__name__}")
    if q.dim() != 2:
        raise ValueError(f"queries must be [Q, D], got shape {tuple(q.shape)}")
    if q.shape[1] != dim:
        raise ValueError(f"query dim {q.shape[1]} does not match memory dim {dim}")
    if not q.is_floating_point():
        raise TypeError(f"queries must be floating point, got {q.dtype}")
    return q.detach().to(device=device, dtype=torch.float32).contiguous()


def topk_from_scores(scores: torch.Tensor, values: torch.Tensor, k: int) -> QueryResult:
    """Top-k along dim 1 of ``scores``, gathering payload from ``values``."""
    if scores.dim() != 2:
        raise ValueError(f"scores must be [Q, N], got shape {tuple(scores.shape)}")
    num_queries, n = scores.shape
    k = int(k)
    if k < 0:
        raise ValueError(f"k must be non-negative, got {k}")
    k = min(k, n)
    if k == 0:
        return empty_result(num_queries, scores.device, values.dtype)

    top_scores, idx = torch.topk(scores.float(), k, dim=1, largest=True, sorted=True)
    return QueryResult(values=values[idx], scores=top_scores, idx=idx)


class Memory(ABC):
    """Base class. Subclasses implement :meth:`add` and :meth:`scores`."""

    name: str = "memory"
    storage_dtype: torch.dtype = torch.float32

    def __init__(self, device=None):
        self.device = None if device in (None, "auto") else torch.device(device)
        self._keys: torch.Tensor | None = None
        self._values: torch.Tensor | None = None

    # ------------------------------------------------------------------ state
    @property
    def keys(self) -> torch.Tensor:
        self._require_ready()
        return self._keys

    @property
    def values(self) -> torch.Tensor:
        self._require_ready()
        return self._values

    @property
    def dim(self) -> int:
        return 0 if self._keys is None else int(self._keys.shape[1])

    def __len__(self) -> int:
        return 0 if self._keys is None else int(self._keys.shape[0])

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(n={len(self)}, dim={self.dim}, "
            f"device={self.device}, dtype={self.storage_dtype})"
        )

    def clear(self) -> None:
        self._keys = None
        self._values = None

    def footprint_bytes(self) -> int:
        """Bytes of GPU/CPU memory used by the stored keys and values."""
        total = 0
        for tensor in (self._keys, self._values):
            if tensor is not None:
                total += tensor.numel() * tensor.element_size()
        return total

    def _require_ready(self) -> None:
        if self._keys is None:
            raise RuntimeError(f"{type(self).__name__}: memory is empty, call add() first")

    def _store(self, keys: torch.Tensor, values) -> None:
        """Convert and keep ``keys``/``values``; used by every subclass."""
        device = self.device if self.device is not None else keys.device
        self.device = device

        keys = keys.detach().to(device=device, dtype=self.storage_dtype).contiguous()
        if not torch.is_tensor(values):
            values = torch.as_tensor(values)
        values = values.detach().to(device=device)
        if values.dim() == 0 or values.shape[0] != keys.shape[0]:
            raise ValueError(
                f"values must have leading dimension {keys.shape[0]}, "
                f"got shape {tuple(values.shape)}"
            )

        self._keys = keys
        self._values = values

    # ------------------------------------------------------------- interface
    @abstractmethod
    def add(self, keys: torch.Tensor, values) -> None:
        """Replace the memory contents with ``keys``/``values``."""

    @abstractmethod
    def scores(self, q: torch.Tensor) -> torch.Tensor:
        """Raw similarity matrix ``[Q, N]`` in float32 (dot products)."""

    def query(self, q: torch.Tensor, k: int) -> QueryResult:
        if not torch.is_tensor(q) or q.dim() != 2:
            raise ValueError(f"queries must be a [Q, D] tensor, got {q!r}")
        if len(self) == 0:
            values_dtype = self._values.dtype if self._values is not None else torch.float32
            return empty_result(q.shape[0], q.device, values_dtype)
        return topk_from_scores(self.scores(q), self._values, k)
