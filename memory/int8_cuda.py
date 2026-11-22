"""INT8 keys scored by the custom CUDA dot-product kernel (v1).

The storage/quantization half is inherited from :class:`MemoryINT8`; only
:meth:`scores` changes. The kernel is compiled once with
``torch.utils.cpp_extension.load_inline`` and cached in-process; the on-disk
build cache is controlled by ``TORCH_EXTENSIONS_DIR``.

Correctness contract (``docs/PLAN.md``, Phase 3):

* ``D % 16 != 0`` -- honest fallback to the PyTorch INT8 reference, never a
  silent wrong answer;
* the kernel must match ``MemoryINT8.scores`` on the same tensors
  (``rtol = atol = 1e-5``) and reproduce top-k indices;
* ``KERNEL_READY`` gates the benchmark/factory, not the unit tests. Flip it to
  ``True`` (or set ``QEM_KERNEL_READY=1`` before importing ``memory``) only
  after ``tests/test_cuda.py`` is green on a GPU.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any

import torch

from .base import prepare_queries
from .int8 import MemoryINT8

# Gate for build_memory()/benchmarks. Tests exercise the kernel directly, so
# they work before this flag is flipped.
KERNEL_READY = os.environ.get("QEM_KERNEL_READY", "0").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}

KERNEL_SOURCE = Path(__file__).with_name("kernels") / "int8_dot.cu"

# load_inline only auto-generates bindings for functions declared in
# ``cpp_sources``; the definition itself lives in the .cu translation unit.
_CPP_DECLARATION = """
torch::Tensor int8_scores(
    torch::Tensor queries, torch::Tensor keys, torch::Tensor scales);
"""

_MODULE: Any | None = None
_MODULE_LOCK = threading.Lock()


def _load_extension():
    """Build (once) and return the compiled ``int8_scores`` extension."""
    global _MODULE
    if _MODULE is not None:
        return _MODULE

    with _MODULE_LOCK:
        if _MODULE is not None:
            return _MODULE
        if not KERNEL_SOURCE.is_file():
            raise RuntimeError(f"kernel source not found: {KERNEL_SOURCE}")

        from torch.utils.cpp_extension import load_inline

        verbose = os.environ.get("QEM_KERNEL_VERBOSE", "0").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        try:
            _MODULE = load_inline(
                name="qem_int8_dot",
                cpp_sources=_CPP_DECLARATION,
                cuda_sources=KERNEL_SOURCE.read_text(),
                functions=["int8_scores"],
                extra_cuda_cflags=["-O3"],
                with_cuda=True,
                verbose=verbose,
            )
        except Exception as exc:  # pragma: no cover - depends on the GPU host
            raise RuntimeError(
                "failed to build the INT8 CUDA kernel. Check that nvcc and "
                "CUDA_HOME are available to this Python process, and set "
                "TORCH_EXTENSIONS_DIR to a persistent directory to reuse the "
                f"build cache. Source: {KERNEL_SOURCE}. Original error: {exc}"
            ) from exc

    return _MODULE


class MemoryINT8CUDA(MemoryINT8):
    name = "int8_cuda"

    def __init__(self, device=None, *, require_cuda: bool = True):
        super().__init__(device=device)
        if self.device is not None and self.device.type != "cuda":
            raise ValueError(f"MemoryINT8CUDA needs a CUDA device, got {self.device}")
        if require_cuda and not torch.cuda.is_available():
            raise RuntimeError(
                "MemoryINT8CUDA needs a CUDA build of PyTorch and a visible GPU "
                f"(torch.cuda.is_available()={torch.cuda.is_available()})"
            )

    @classmethod
    def available(cls) -> bool:
        """Whether the benchmark/factory may use this variant.

        Unit tests bypass this gate on purpose: they must be able to build and
        validate the kernel before ``KERNEL_READY`` is flipped.
        """
        return torch.cuda.is_available() and KERNEL_READY

    def scores(self, q: torch.Tensor) -> torch.Tensor:
        self._require_ready()
        if self.device is None or self.device.type != "cuda":
            raise RuntimeError(
                "MemoryINT8CUDA stores keys on CPU; create it with device='cuda' "
                "or add CUDA tensors"
            )

        q = prepare_queries(q, self.dim, self.device)

        # "Inconvenient" D: stay correct with the PyTorch reference instead of
        # failing or reading misaligned data.
        if self.dim % 16 != 0 or q.shape[0] > 65535:
            return super().scores(q)

        module = _load_extension()
        return module.int8_scores(q, self._keys, self.scales)
