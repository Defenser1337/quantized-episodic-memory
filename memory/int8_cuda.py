"""INT8 keys scored by the custom CUDA kernels.

Kernel selection (``docs/PLAN.md``, Phases 3–4):

* ``scores``: v1 (one warp per pair) for ``Q < 8``; tiled v1.1 (8 queries per
  block, keys staged in shared memory) for ``Q >= 8`` and ``D = 128/256``.
* ``query``: fused top-k v2 when ``Q >= 64`` and ``N >= 100000``, or when
  ``8 <= Q < 64`` and ``N >= 1000000``, with ``k <= 10`` and ``D = 128/256``;
  otherwise the generic ``scores`` + ``torch.topk`` path.
* ``MemoryINT8CUDAV1`` is the ablation: tiled scores + ``torch.topk`` only.

The extension is compiled once with ``torch.utils.cpp_extension.load_inline``
and cached in-process; the on-disk build cache is controlled by
``TORCH_EXTENSIONS_DIR``.

Correctness contract:

* ``D % 16 != 0`` -- honest fallback to the PyTorch INT8 reference;
* kernel scores match ``MemoryINT8.scores`` within float32 reduction noise
  (``rtol=1e-5``, ``atol=1e-4``) and reproduce top-k indices;
* ``KERNEL_READY`` gates the benchmark/factory, not the unit tests.
"""

from __future__ import annotations

import os
import shutil
import threading
from pathlib import Path
from typing import Any

import torch

from .base import QueryResult, empty_result, prepare_queries
from .int8 import MemoryINT8

# Gate for build_memory()/benchmarks. Tests exercise the kernels directly.
KERNEL_READY = os.environ.get("QEM_KERNEL_READY", "0").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}

KERNEL_SOURCE = Path(__file__).with_name("kernels") / "int8_dot.cu"

# Tiling / fusion thresholds. They mirror the kernel constants.
TILED_MIN_Q = 8
# T4 measurements: at Q=64, fusion wins from N=100k; at Q=8 it is only
# consistently faster at N=1M. Use a more conservative cutoff for Q < 64.
FUSED_MIN_N = 100_000
FUSED_MIN_N_SMALL_BATCH = 1_000_000
FUSED_MAX_K = 10

# load_inline only auto-generates bindings for functions declared in
# ``cpp_sources``; the definitions live in the .cu translation unit.
_CPP_DECLARATION = """
#include <tuple>
torch::Tensor int8_scores(
    torch::Tensor queries, torch::Tensor keys, torch::Tensor scales);
torch::Tensor int8_scores_tiled(
    torch::Tensor queries, torch::Tensor keys, torch::Tensor scales);
std::tuple<torch::Tensor, torch::Tensor> int8_topk10(
    torch::Tensor queries, torch::Tensor keys, torch::Tensor scales);
"""

_MODULE: Any | None = None
_MODULE_LOCK = threading.Lock()
_MODULE_NAME = "qem_int8_dot"


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "0").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _build_directory() -> Path:
    """Where load_inline puts the compiled extension."""
    base = os.environ.get("TORCH_EXTENSIONS_DIR")
    if base:
        return Path(base).expanduser() / _MODULE_NAME
    try:
        from torch.utils.cpp_extension import _get_build_directory
        return Path(_get_build_directory(_MODULE_NAME, False))
    except Exception:  # pragma: no cover - torch internals changed
        return Path.home() / ".cache" / "torch_extensions" / _MODULE_NAME


def _has_shared_library(build_dir: Path) -> bool:
    return any(build_dir.glob(f"{_MODULE_NAME}*.so")) or any(
        build_dir.glob(f"{_MODULE_NAME}*.pyd")
    )


def _reset_jit_versioner() -> None:
    """Forget torch's in-process 'this extension is built' state.

    ``load_inline`` keeps a JIT_EXTENSION_VERSIONER entry per module name. If a
    build directory is deleted after a failed import, a retry in the same
    process would otherwise skip the build and fail on the missing .so again.
    """
    try:
        from torch.utils.cpp_extension import JIT_EXTENSION_VERSIONER

        JIT_EXTENSION_VERSIONER.entries.pop(_MODULE_NAME, None)
    except Exception:  # pragma: no cover - torch internals changed
        pass


def _build_kernel(verbose: bool):
    from torch.utils.cpp_extension import load_inline

    return load_inline(
        name=_MODULE_NAME,
        cpp_sources=_CPP_DECLARATION,
        cuda_sources=KERNEL_SOURCE.read_text(),
        functions=["int8_scores", "int8_scores_tiled", "int8_topk10"],
        extra_cuda_cflags=["-O3"],
        with_cuda=True,
        verbose=verbose,
    )


def _build_error(exc: BaseException) -> RuntimeError:
    message = (
        "failed to build the INT8 CUDA kernels. Check that nvcc and "
        "CUDA_HOME are available to this Python process, and set "
        "TORCH_EXTENSIONS_DIR to a persistent directory to reuse the "
        f"build cache. Source: {KERNEL_SOURCE}."
    )
    if "ninja" in str(exc).lower():
        message += " Ninja is missing: run `pip install ninja`."
    return RuntimeError(f"{message} Original error: {exc}")


def _stale_cache(build_dir: Path, exc: BaseException) -> bool:
    if not build_dir.is_dir():
        return False
    if not _has_shared_library(build_dir):
        return True
    message = str(exc).lower()
    return (
        "cannot open shared object file" in message
        or "no such file or directory" in message
    )


def _load_extension():
    """Build (once) and return the compiled kernel extension."""
    global _MODULE
    if _MODULE is not None:
        return _MODULE

    with _MODULE_LOCK:
        if _MODULE is not None:
            return _MODULE
        if not KERNEL_SOURCE.is_file():
            raise RuntimeError(f"kernel source not found: {KERNEL_SOURCE}")

        verbose = _env_flag("QEM_KERNEL_VERBOSE")
        build_dir = _build_directory()
        force = _env_flag("QEM_FORCE_REBUILD")
        if force or (build_dir.exists() and not _has_shared_library(build_dir)):
            shutil.rmtree(build_dir, ignore_errors=True)
            _reset_jit_versioner()

        try:
            _MODULE = _build_kernel(verbose)
        except Exception as exc:  # pragma: no cover - depends on the GPU host
            if not _stale_cache(build_dir, exc):
                raise _build_error(exc) from exc

            # A previous session can leave a version-stamped build directory
            # without a .so (interrupted compile, changed ABI, deleted file).
            # load_inline then trusts the cache and fails on import; clear the
            # directory and its in-process version entry, then rebuild once.
            print(f"[qem] stale kernel cache at {build_dir}; rebuilding")
            shutil.rmtree(build_dir, ignore_errors=True)
            _reset_jit_versioner()
            try:
                _MODULE = _build_kernel(verbose)
            except Exception as retry_exc:  # pragma: no cover
                raise _build_error(retry_exc) from retry_exc

    return _MODULE


def merge_candidates(
    cand_scores: torch.Tensor, cand_idx: torch.Tensor, k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge per-block top-k candidates into the global top-k.

    ``cand_scores``/``cand_idx`` are ``[Q, num_blocks * per_block]``. Returns
    ``(idx, scores)`` sorted descending along dim 1. Pure PyTorch so it can be
    unit-tested without CUDA.
    """
    if cand_scores.dim() != 2 or cand_idx.shape != cand_scores.shape:
        raise ValueError("candidate scores and indices must have the same 2-D shape")
    k = int(k)
    if k < 0 or k > cand_scores.shape[1]:
        raise ValueError(f"k={k} outside [0, {cand_scores.shape[1]}]")
    scores, positions = torch.topk(
        cand_scores, k, dim=1, largest=True, sorted=True
    )
    idx = cand_idx.gather(1, positions)
    return idx, scores


class MemoryINT8CUDA(MemoryINT8):
    name = "int8_cuda"
    use_fused_topk = True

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
        validate the kernels before ``KERNEL_READY`` is flipped.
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
        if (
            self.dim in (128, 256)
            and q.shape[0] >= TILED_MIN_Q
            and not _env_flag("QEM_DISABLE_TILED")
        ):
            return module.int8_scores_tiled(q, self._keys, self.scales)
        return module.int8_scores(q, self._keys, self.scales)

    def _can_fuse(self, q: torch.Tensor, n: int, k: int) -> bool:
        return (
            self.use_fused_topk
            and self.device is not None
            and self.device.type == "cuda"
            and self.dim in (128, 256)
            and q.shape[0] >= TILED_MIN_Q
            and n >= (
                FUSED_MIN_N
                if q.shape[0] >= 64
                else FUSED_MIN_N_SMALL_BATCH
            )
            and k <= FUSED_MAX_K
            and not _env_flag("QEM_DISABLE_FUSED_TOPK")
        )

    def query(self, q: torch.Tensor, k: int) -> QueryResult:
        if not torch.is_tensor(q) or q.dim() != 2:
            raise ValueError(f"queries must be a [Q, D] tensor, got {q!r}")

        n = len(self)
        values_dtype = (
            self._values.dtype if self._values is not None else torch.float32
        )
        if n == 0:
            return empty_result(q.shape[0], q.device, values_dtype)

        k = int(k)
        if k < 0:
            raise ValueError(f"k must be non-negative, got {k}")
        k = min(k, n)
        if k == 0:
            return empty_result(q.shape[0], q.device, values_dtype)

        if self._can_fuse(q, n, k):
            q = prepare_queries(q, self.dim, self.device)
            cand_scores, cand_idx = _load_extension().int8_topk10(
                q, self._keys, self.scales
            )
            idx, scores = merge_candidates(cand_scores, cand_idx, k)
            return QueryResult(values=self._values[idx], scores=scores, idx=idx)

        return super().query(q, k)


class MemoryINT8CUDAV1(MemoryINT8CUDA):
    """Ablation: tiled v1.1 scores followed by ``torch.topk``."""

    name = "int8_cuda_v1"
    use_fused_topk = False
