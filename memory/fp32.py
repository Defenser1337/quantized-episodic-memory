"""Exact FP32 baseline: ``matmul + topk``. This is the ground truth."""

from __future__ import annotations

import torch

from .base import Memory, prepare_queries, validate_keys


class MemoryFP32(Memory):
    name = "fp32"
    storage_dtype = torch.float32

    def add(self, keys: torch.Tensor, values) -> None:
        self._store(validate_keys(keys), values)

    def scores(self, q: torch.Tensor) -> torch.Tensor:
        self._require_ready()
        q = prepare_queries(q, self.dim, self.device)
        return q @ self._keys.t()
