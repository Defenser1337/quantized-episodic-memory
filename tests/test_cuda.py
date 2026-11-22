"""Custom INT8 dot-product kernel vs the PyTorch reference.

These tests need a CUDA build of PyTorch and ``nvcc``. They deliberately do
not depend on ``KERNEL_READY``: that flag only gates the benchmark/factory so
an unvalidated kernel never lands in experiments. Run the suite first, then
flip the flag.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from memory import MemoryINT8, MemoryINT8CUDA  # noqa: E402

pytestmark = [
    pytest.mark.cuda,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available"),
]


@pytest.fixture(autouse=True)
def _strict_fp32_matmul():
    """Compare against an honest FP32 reference, not TF32 approximations."""
    if torch.cuda.is_available() and hasattr(torch.backends.cuda.matmul, "allow_tf32"):
        previous = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            yield
        finally:
            torch.backends.cuda.matmul.allow_tf32 = previous
    else:
        yield


def make_data(device="cuda", n=4096, d=128, q=8, seed=0):
    torch.manual_seed(seed)
    keys = torch.randn(n, d, device=device)
    values = torch.arange(n, device=device, dtype=torch.float32)
    queries = torch.randn(q, d, device=device)
    return keys, values, queries


def two_memories(keys, values):
    reference = MemoryINT8(device="cuda")
    reference.add(keys, values)
    candidate = MemoryINT8CUDA(device="cuda")
    candidate.add(keys, values)
    return reference, candidate


@pytest.mark.parametrize(
    ("n", "d", "q"),
    [
        pytest.param(4096, 128, 1, id="d128-q1"),
        pytest.param(4096, 128, 64, id="d128-q64"),
        pytest.param(4095, 256, 1, id="d256-q1-tail"),
        pytest.param(4095, 256, 64, id="d256-q64-tail"),
    ],
)
def test_kernel_scores_match_pytorch_reference(n, d, q):
    keys, values, queries = make_data(n=n, d=d, q=q)
    reference, candidate = two_memories(keys, values)

    expected = reference.scores(queries)
    actual = candidate.scores(queries)

    assert actual.shape == (q, n)
    assert actual.dtype == torch.float32
    # Two independent float32 summations over D=128/256 differ by ~1e-5 in
    # absolute terms; near-zero scores (cancellation) make the relative error
    # meaningless. Quantization itself moves scores by ~1e-1, so 1e-4 still
    # catches a real indexing/scale bug by orders of magnitude. Exact
    # equivalence with cuBLAS is not achievable: it uses its own reduction
    # order, the kernel uses per-lane FMA + a shuffle tree.
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-4)


def test_kernel_topk_matches_reference_indices():
    keys, values, queries = make_data(q=16)
    reference, candidate = two_memories(keys, values)

    expected = reference.query(queries, 10)
    actual = candidate.query(queries, 10)

    matches = (actual.idx == expected.idx).float().mean()
    assert float(matches) > 0.999
    torch.testing.assert_close(actual.scores, expected.scores, rtol=1e-5, atol=1e-4)
    torch.testing.assert_close(actual.values, expected.values)


def test_zero_rows_match_reference():
    keys, values, queries = make_data(n=1024, d=128, q=4)
    keys[0].zero_()
    keys[17].zero_()
    reference, candidate = two_memories(keys, values)

    expected = reference.scores(queries)
    actual = candidate.scores(queries)

    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    # Zero rows have scale=1 and all-zero codes, so dequantization is exact.
    torch.testing.assert_close(
        actual[:, [0, 17]], expected[:, [0, 17]], rtol=0.0, atol=0.0
    )


def test_dim_not_multiple_of_16_falls_back_to_reference():
    keys, values, queries = make_data(n=1024, d=120, q=4)
    reference, candidate = two_memories(keys, values)

    expected = reference.scores(queries)
    actual = candidate.scores(queries)

    # Same code path by construction: the fallback must be indistinguishable.
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)


def test_empty_query_batch_returns_empty_scores():
    keys, values, _ = make_data(n=512, d=128, q=1)
    reference, candidate = two_memories(keys, values)
    queries = torch.empty(0, 128, device="cuda")

    assert candidate.scores(queries).shape == (0, 512)
    torch.testing.assert_close(
        candidate.scores(queries), reference.scores(queries), rtol=0.0, atol=0.0
    )


def test_non_contiguous_queries_are_normalized():
    keys, values, queries = make_data(n=1024, d=128, q=8)
    queries = queries.t().contiguous().t()  # same values, non-contiguous view
    assert not queries.is_contiguous()
    reference, candidate = two_memories(keys, values)

    torch.testing.assert_close(
        candidate.scores(queries), reference.scores(queries), rtol=1e-5, atol=1e-4
    )
