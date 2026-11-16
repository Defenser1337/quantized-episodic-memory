"""Custom kernel tests. Everything here is skipped until Phase 3 lands."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from memory import KERNEL_READY, MemoryINT8, MemoryINT8CUDA

pytestmark = [
    pytest.mark.cuda,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available"),
    pytest.mark.skipif(not KERNEL_READY, reason="kernel not implemented yet (Phase 3)"),
]


def make_data(device="cuda", n=4096, d=128, q=8, seed=0):
    torch.manual_seed(seed)
    keys = torch.randn(n, d, device=device)
    values = torch.arange(n, device=device, dtype=torch.float32)
    queries = torch.randn(q, d, device=device)
    return keys, values, queries


def test_kernel_scores_match_pytorch_reference():
    keys, values, queries = make_data()
    reference = MemoryINT8(device="cuda")
    reference.add(keys, values)
    candidate = MemoryINT8CUDA(device="cuda")
    candidate.add(keys, values)

    expected = reference.scores(queries)
    actual = candidate.scores(queries)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


def test_kernel_topk_matches_reference_indices():
    keys, values, queries = make_data(q=16)
    reference = MemoryINT8(device="cuda")
    reference.add(keys, values)
    candidate = MemoryINT8CUDA(device="cuda")
    candidate.add(keys, values)

    expected = reference.query(queries, 10)
    actual = candidate.query(queries, 10)
    matches = (actual.idx == expected.idx).float().mean()
    assert float(matches) > 0.999
    torch.testing.assert_close(actual.scores, expected.scores, rtol=1e-5, atol=1e-5)


def test_non_multiple_of_16_dim_is_rejected_or_handled():
    keys, values, queries = make_data(d=120)
    memory = MemoryINT8CUDA(device="cuda")
    memory.add(keys, values)
    with pytest.raises((RuntimeError, ValueError)):
        memory.query(queries, 5)
