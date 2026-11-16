"""FP16 baseline: keys stored in half precision, ``matmul + topk``.

cuBLAS accumulates half GEMMs in FP32 internally; the result is cast back to
half by PyTorch, which is why scores are converted to float32 only afterwards.
That is the intended baseline behavior -- do not add a manual upcast here.
"""

from __future__ import annotations

import torch

from .base import Memory, prepare_queries, validate_keys


class MemoryFP16(Memory):
    name = "fp16"
    storage_dtype = torch.float16

    def add(self, keys: torch.Tensor, values) -> None:
        self._store(validate_keys(keys), values)

    def scores(self, q: torch.Tensor) -> torch.Tensor:
        self._require_ready()
        q = prepare_queries(q, self.dim, self.device)
        if self._keys.device.type == "cpu":
            # CPU half matmul is not available in every torch build; the
            # storage is still half, only the reference math is upcast.
            return q @ self._keys.float().t()
        return (q.to(torch.float16) @ self._keys.t()).float()
