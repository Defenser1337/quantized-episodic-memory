"""INT8 keys scored in PyTorch.

This is the *reference* implementation and the honest PyTorch baseline:
storage is INT8 (4x smaller than FP32), but every query dequantizes the keys
on the fly and runs a float32 matmul. It exists to define correctness and to
show what a kernel has to beat -- not to be fast.
"""

from __future__ import annotations

import torch

from .base import Memory, prepare_queries, validate_keys
from .quant import dequantize_int8, quantize_int8


class MemoryINT8(Memory):
    name = "int8"
    storage_dtype = torch.int8

    def __init__(self, device=None):
        super().__init__(device=device)
        self.scales: torch.Tensor | None = None

    def add(self, keys: torch.Tensor, values) -> None:
        keys = validate_keys(keys)
        device = self.device if self.device is not None else keys.device
        codes, scales = quantize_int8(keys.to(device))
        self._store(codes, values)
        self.scales = scales

    def clear(self) -> None:
        super().clear()
        self.scales = None

    def footprint_bytes(self) -> int:
        total = super().footprint_bytes()
        if self.scales is not None:
            total += self.scales.numel() * self.scales.element_size()
        return total

    def dequantized_keys(self) -> torch.Tensor:
        """Float32 view of the keys (materializes ``[N, D]``; tests only)."""
        self._require_ready()
        return dequantize_int8(self._keys, self.scales)

    def scores(self, q: torch.Tensor) -> torch.Tensor:
        self._require_ready()
        q = prepare_queries(q, self.dim, self.device)
        return q @ self.dequantized_keys().t()
