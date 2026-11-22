"""CPU tests for the fused top-k candidate merge."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from memory.int8_cuda import merge_candidates  # noqa: E402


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
