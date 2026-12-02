"""Custom INT8 kernels vs the PyTorch reference.

Needs a CUDA build of PyTorch and ``nvcc``. These tests do not depend on
``KERNEL_READY``: that flag only gates the benchmark/factory so unvalidated
kernels never land in experiments.

Coverage:
* v1 scores (Q < 8) and tiled v1.1 scores (Q >= 8), D = 128/256, grid tails;
* fused top-k v2 correctness and batch-aware dispatch thresholds;
* the ``int8_cuda_v1`` ablation (tiled scores + torch.topk);
* zero rows, D = 120 fallback, empty batch, non-contiguous queries.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
import memory.int8_cuda as int8_cuda_impl  # noqa: E402

from memory import (  # noqa: E402
    MemoryINT8,
    MemoryINT8CUDA,
    MemoryINT8CUDAV1,
)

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


def memories(keys, values, *, include_v1=True):
    reference = MemoryINT8(device="cuda")
    reference.add(keys, values)
    candidate = MemoryINT8CUDA(device="cuda")
    candidate.add(keys, values)
    if not include_v1:
        return reference, candidate, None
    ablation = MemoryINT8CUDAV1(device="cuda")
    ablation.add(keys, values)
    return reference, candidate, ablation


def topk_overlap(a: torch.Tensor, b: torch.Tensor) -> float:
    """Mean per-row set overlap (order-insensitive, robust to ties)."""
    hits = 0
    for row_a, row_b in zip(a.tolist(), b.tolist()):
        hits += len(set(row_a) & set(row_b))
    return hits / (a.shape[0] * a.shape[1])


@pytest.mark.parametrize(
    ("n", "d", "q"),
    [
        pytest.param(4096, 128, 1, id="v1-d128-q1"),
        pytest.param(4096, 128, 4, id="v1-d128-q4"),
        pytest.param(4095, 256, 1, id="v1-d256-q1-tail"),
        pytest.param(4095, 128, 8, id="tiled-d128-q8-tail"),
        pytest.param(8191, 256, 16, id="tiled-d256-q16-tail"),
        pytest.param(8192, 128, 64, id="tiled-d128-q64"),
    ],
)
def test_scores_match_pytorch_reference(n, d, q):
    keys, values, queries = make_data(n=n, d=d, q=q)
    reference, candidate, _ = memories(keys, values)

    expected = reference.scores(queries)
    actual = candidate.scores(queries)

    assert actual.shape == (q, n)
    assert actual.dtype == torch.float32
    # Two independent float32 summations over D terms differ by ~1e-5; near
    # zero scores make relative error meaningless. Quantization moves scores
    # by ~1e-1, so 1e-4 still catches real indexing/scale bugs.
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-4)


def test_tiled_and_plain_scores_agree(monkeypatch):
    keys, values, queries = make_data(n=4095, d=128, q=16)
    reference, candidate, _ = memories(keys, values, include_v1=False)

    monkeypatch.setenv("QEM_DISABLE_TILED", "1")
    plain = candidate.scores(queries)
    monkeypatch.delenv("QEM_DISABLE_TILED")
    tiled = candidate.scores(queries)

    torch.testing.assert_close(plain, tiled, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(tiled, reference.scores(queries), rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize(
    ("n", "d", "q", "k"),
    [
        pytest.param(4096, 128, 16, 10, id="fused-d128-q16"),
        pytest.param(10000, 256, 64, 10, id="fused-d256-q64"),
        pytest.param(8191, 128, 8, 10, id="fused-d128-q8-tail"),
        pytest.param(4096, 128, 16, 5, id="fused-k5"),
        pytest.param(4096, 128, 16, 1, id="fused-k1"),
    ],
)
def test_fused_topk_matches_reference(n, d, q, k, monkeypatch):
    # Exercise the fused kernel itself independently of production dispatch.
    monkeypatch.setattr(int8_cuda_impl, "FUSED_MIN_N", 1024)
    monkeypatch.setattr(int8_cuda_impl, "FUSED_MIN_N_SMALL_BATCH", 1024)
    keys, values, queries = make_data(n=n, d=d, q=q)
    reference, candidate, _ = memories(keys, values, include_v1=False)

    expected = reference.query(queries, k)
    actual = candidate.query(queries, k)

    assert actual.idx.shape == (q, k)
    assert actual.idx.dtype == torch.int64
    assert bool((actual.idx >= 0).all()) and bool((actual.idx < n).all())
    assert bool((actual.scores[:, 1:] <= actual.scores[:, :-1]).all())

    assert topk_overlap(actual.idx, expected.idx) > 0.999
    torch.testing.assert_close(actual.scores, expected.scores, rtol=1e-5, atol=1e-4)
    # values are 0..N-1 in make_data, so this checks the gather path without
    # requiring identical indices when scores are tied.
    torch.testing.assert_close(actual.values, actual.idx.to(actual.values.dtype))


def test_fused_dispatch_threshold():
    candidate = MemoryINT8CUDA(device="cuda")
    # _can_fuse only needs the stored key dimension; no kernel is launched.
    candidate._keys = torch.empty((1, 128), dtype=torch.int8, device="cuda")
    q8 = torch.empty((8, 128), device="cuda")
    q64 = torch.empty((64, 128), device="cuda")
    q7 = torch.empty((7, 128), device="cuda")

    assert not candidate._can_fuse(q64, 99_999, 10)
    assert candidate._can_fuse(q64, 100_000, 10)
    assert not candidate._can_fuse(q8, 100_000, 10)
    assert not candidate._can_fuse(q8, 999_999, 10)
    assert candidate._can_fuse(q8, 1_000_000, 10)
    assert not candidate._can_fuse(q7, 1_000_000, 10)


def test_fused_topk_matches_reference_at_dispatch_threshold():
    keys, values, queries = make_data(n=100_000, d=128, q=64)
    reference, candidate, _ = memories(keys, values, include_v1=False)

    assert candidate._can_fuse(queries, 100_000, 10)
    expected = reference.query(queries, 10)
    actual = candidate.query(queries, 10)

    assert topk_overlap(actual.idx, expected.idx) > 0.999
    torch.testing.assert_close(actual.scores, expected.scores, rtol=1e-5, atol=1e-4)


def test_v1_ablation_matches_reference():
    keys, values, queries = make_data(n=10000, d=256, q=16)
    reference, _, ablation = memories(keys, values)

    expected = reference.query(queries, 10)
    actual = ablation.query(queries, 10)

    assert topk_overlap(actual.idx, expected.idx) > 0.999
    torch.testing.assert_close(actual.scores, expected.scores, rtol=1e-5, atol=1e-4)
    # values are 0..N-1 in make_data, so this checks the gather path without
    # requiring identical indices when scores are tied.
    torch.testing.assert_close(actual.values, actual.idx.to(actual.values.dtype))


def test_fused_falls_back_for_large_k():
    keys, values, queries = make_data(n=4096, d=128, q=16)
    reference, candidate, _ = memories(keys, values, include_v1=False)

    expected = reference.query(queries, 20)
    actual = candidate.query(queries, 20)

    assert topk_overlap(actual.idx, expected.idx) > 0.999
    torch.testing.assert_close(actual.scores, expected.scores, rtol=1e-5, atol=1e-4)


def test_fused_falls_back_for_small_memory():
    keys, values, queries = make_data(n=512, d=128, q=16)
    reference, candidate, _ = memories(keys, values, include_v1=False)

    expected = reference.query(queries, 10)
    actual = candidate.query(queries, 10)

    assert topk_overlap(actual.idx, expected.idx) > 0.999
    torch.testing.assert_close(actual.scores, expected.scores, rtol=1e-5, atol=1e-4)


def test_fused_handles_k_larger_than_memory():
    keys, values, queries = make_data(n=2000, d=128, q=8)
    reference, candidate, _ = memories(keys, values, include_v1=False)

    expected = reference.query(queries, 5000)
    actual = candidate.query(queries, 5000)

    assert actual.idx.shape == (8, 2000)
    assert topk_overlap(actual.idx, expected.idx) > 0.999
    torch.testing.assert_close(actual.scores, expected.scores, rtol=1e-5, atol=1e-4)


def test_zero_rows_match_reference():
    keys, values, queries = make_data(n=1024, d=128, q=4)
    keys[0].zero_()
    keys[17].zero_()
    reference, candidate, _ = memories(keys, values, include_v1=False)

    expected = reference.scores(queries)
    actual = candidate.scores(queries)

    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-4)
    # Zero rows have scale=1 and all-zero codes, so dequantization is exact.
    torch.testing.assert_close(
        actual[:, [0, 17]], expected[:, [0, 17]], rtol=0.0, atol=0.0
    )


def test_dim_not_multiple_of_16_falls_back_to_reference():
    keys, values, queries = make_data(n=1024, d=120, q=4)
    reference, candidate, _ = memories(keys, values, include_v1=False)

    expected = reference.scores(queries)
    actual = candidate.scores(queries)

    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)


def test_empty_query_batch_returns_empty_scores():
    keys, values, _ = make_data(n=512, d=128, q=1)
    reference, candidate, _ = memories(keys, values, include_v1=False)
    queries = torch.empty(0, 128, device="cuda")

    assert candidate.scores(queries).shape == (0, 512)
    torch.testing.assert_close(
        candidate.scores(queries), reference.scores(queries), rtol=0.0, atol=0.0
    )


def test_non_contiguous_queries_are_normalized():
    keys, values, queries = make_data(n=4095, d=128, q=8)
    queries = queries.t().contiguous().t()  # same values, non-contiguous view
    assert not queries.is_contiguous()
    reference, candidate, _ = memories(keys, values, include_v1=False)

    torch.testing.assert_close(
        candidate.scores(queries), reference.scores(queries), rtol=1e-5, atol=1e-4
    )
