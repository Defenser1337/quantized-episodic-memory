"""CPU tests for the fused candidate merge and the kernel build cache."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from memory.int8_cuda import (  # noqa: E402
    _MODULE_NAME,
    _build_directory,
    _has_shared_library,
    _stale_cache,
    merge_candidates,
)


def test_merge_picks_global_topk():
    cand_scores = torch.tensor(
        [[1.0, 5.0, 3.0, 4.0], [9.0, 2.0, 8.0, 7.0]], dtype=torch.float32
    )
    cand_idx = torch.tensor(
        [[10, 11, 12, 13], [20, 21, 22, 23]], dtype=torch.int64
    )

    idx, scores = merge_candidates(cand_scores, cand_idx, 2)

    assert idx.tolist() == [[11, 13], [20, 22]]
    torch.testing.assert_close(
        scores, torch.tensor([[5.0, 4.0], [9.0, 8.0]], dtype=torch.float32)
    )
    assert idx.dtype == torch.int64


def test_merge_ignores_padding_sentinels():
    cand_scores = torch.tensor([[5.0, -1e30, 3.0]], dtype=torch.float32)
    cand_idx = torch.tensor([[7, -1, 9]], dtype=torch.int64)

    idx, scores = merge_candidates(cand_scores, cand_idx, 2)

    assert idx.tolist() == [[7, 9]]
    torch.testing.assert_close(scores, torch.tensor([[5.0, 3.0]]))


def test_merge_k_zero_is_empty():
    cand_scores = torch.zeros((2, 4), dtype=torch.float32)
    cand_idx = torch.arange(8, dtype=torch.int64).reshape(2, 4)

    idx, scores = merge_candidates(cand_scores, cand_idx, 0)

    assert idx.shape == (2, 0)
    assert scores.shape == (2, 0)


def test_merge_rejects_bad_shapes_and_k():
    cand_scores = torch.zeros((2, 4), dtype=torch.float32)
    cand_idx = torch.zeros((2, 3), dtype=torch.int64)

    with pytest.raises(ValueError):
        merge_candidates(cand_scores, cand_idx, 2)
    with pytest.raises(ValueError):
        merge_candidates(torch.zeros((2, 4)), torch.zeros((2, 4), dtype=torch.int64), 5)


def test_build_directory_uses_torch_extensions_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path))
    assert _build_directory() == tmp_path / _MODULE_NAME


def test_stale_cache_detects_missing_shared_library(tmp_path):
    build_dir = tmp_path / _MODULE_NAME
    build_dir.mkdir()

    assert _stale_cache(build_dir, RuntimeError("boom")) is True

    (build_dir / f"{_MODULE_NAME}.so").write_bytes(b"")
    assert _has_shared_library(build_dir) is True
    assert _stale_cache(build_dir, RuntimeError("boom")) is False
    assert (
        _stale_cache(build_dir, RuntimeError("cannot open shared object file"))
        is True
    )


def test_stale_cache_ignores_missing_directory(tmp_path):
    assert _stale_cache(tmp_path / "does-not-exist", RuntimeError("boom")) is False


def test_load_extension_clears_incomplete_cache(monkeypatch, tmp_path):
    import memory.int8_cuda as ic

    build_dir = tmp_path / ic._MODULE_NAME
    build_dir.mkdir()  # version-stamped directory, but no shared library

    calls = []
    resets = []

    def fake_build(verbose):
        calls.append(verbose)
        return object()

    monkeypatch.setattr(ic, "_MODULE", None)
    monkeypatch.setattr(ic, "_build_directory", lambda: build_dir)
    monkeypatch.setattr(ic, "_build_kernel", fake_build)
    monkeypatch.setattr(ic, "_reset_jit_versioner", lambda: resets.append(True))

    assert ic._load_extension() is not None
    assert len(calls) == 1
    assert resets
    assert not build_dir.exists()


def test_load_extension_rebuilds_after_stale_cache(monkeypatch, tmp_path):
    import memory.int8_cuda as ic

    build_dir = tmp_path / ic._MODULE_NAME
    build_dir.mkdir()
    (build_dir / f"{ic._MODULE_NAME}.so").write_bytes(b"")  # corrupt/stale .so

    calls = []
    resets = []

    def fake_build(verbose):
        calls.append(verbose)
        if len(calls) == 1:
            raise ImportError(
                "cannot open shared object file: No such file or directory"
            )
        return object()

    monkeypatch.setattr(ic, "_MODULE", None)
    monkeypatch.setattr(ic, "_build_directory", lambda: build_dir)
    monkeypatch.setattr(ic, "_build_kernel", fake_build)
    monkeypatch.setattr(ic, "_reset_jit_versioner", lambda: resets.append(True))

    module = ic._load_extension()

    assert module is not None
    assert len(calls) == 2
    assert resets
    assert not build_dir.exists()
