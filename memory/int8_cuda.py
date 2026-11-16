"""INT8 keys scored by the custom CUDA kernel.

Phase 3 of ``docs/PLAN.md`` fills this in. The storage/quantization half is
already inherited from :class:`MemoryINT8`, so only :meth:`scores` (and later
a fused :meth:`query`) has to be implemented.

Implementation checklist for Person A (Phase 3):

1. Flatten to ``q [Q, D]`` x ``keys int8 [N, D]`` -> ``out float32 [Q, N]``.
2. One warp per ``(query, key row)`` pair, 16-byte ``int4`` loads, ``int32``
   accumulation, ``warp shuffle`` reduction, one ``scales[row]`` multiply.
3. Require ``D % 16 == 0`` and contiguous inputs (``TORCH_CHECK``).
4. Validate against ``MemoryINT8.scores`` on the same tensors before touching
   performance; then flip ``KERNEL_READY`` to ``True``.
5. Optional ``__dp4a`` path with INT8 queries -- separate flag, separate
   accuracy measurement (it adds quantization noise on the query side).
"""

from __future__ import annotations

from pathlib import Path

import torch

from .base import prepare_queries
from .int8 import MemoryINT8

# Flip to True in Phase 3, once bench/tests pass against the PyTorch reference.
KERNEL_READY = False

KERNEL_SOURCE = Path(__file__).with_name("kernels") / "int8_dot.cu"


class MemoryINT8CUDA(MemoryINT8):
    name = "int8_cuda"

    def __init__(self, device=None, *, require_cuda: bool = True):
        super().__init__(device=device)
        if self.device is not None and self.device.type != "cuda":
            raise ValueError(f"MemoryINT8CUDA needs a CUDA device, got {self.device}")
        if require_cuda and not self.available():
            raise RuntimeError(
                "custom CUDA kernel is not available: "
                f"torch.cuda.is_available()={torch.cuda.is_available()}, "
                f"KERNEL_READY={KERNEL_READY} (set memory/int8_cuda.py:KERNEL_READY "
                "after implementing kernels/int8_dot.cu)"
            )

    @classmethod
    def available(cls) -> bool:
        return torch.cuda.is_available() and KERNEL_READY

    def scores(self, q: torch.Tensor) -> torch.Tensor:
        self._require_ready()
        if not self.available():
            raise NotImplementedError(
                "MemoryINT8CUDA.scores: kernel not implemented yet "
                "(docs/PLAN.md, Phase 3). Use MemoryINT8 for now, or "
                "build_memory('int8_cuda') with allow_fallback=True."
            )
        q = prepare_queries(q, self.dim, self.device)

        # TODO(Person A): load the extension once (cache the module on the
        # class, not per instance) and launch the kernel here. Sketch:
        #
        #   module = _load_extension()          # torch.utils.cpp_extension.load_inline
        #   out = torch.empty((q.shape[0], len(self)), dtype=torch.float32,
        #                     device=self.device)
        #   module.int8_scores(q, self._keys, self.scales, out)
        #   return out
        raise NotImplementedError("kernel launch is not wired up yet")
