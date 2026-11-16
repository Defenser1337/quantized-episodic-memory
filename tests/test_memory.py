"""Interface contract and correctness of the PyTorch variants."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from memory import MemoryFP16, MemoryFP32, MemoryINT8


def make_memory(kind: str, device):
    return {
        "fp32": MemoryFP32,
        "fp16": MemoryFP16,
        "int8": MemoryINT8,
    }[kind](device=device)


def make_data(device, n=2000, d=64, q=8, seed=0):
    torch.manual_seed(seed)
    keys = torch.randn(n, d, device=device)
    values = torch.arange(n, device=device, dtype=torch.float32)
    queries = torch.randn(q, d, device=device)
    return keys, values, queries


@pytest.mark.parametrize("kind", ["fp32", "fp16", "int8"])
@pytest.mark.parametrize("k", [1, 10])
def test_contract(device, kind, k):
    keys, values, queries = make_data(device)
    mem = make_memory(kind, device)
    mem.add(keys, values)

    result = mem.query(queries, k)
    assert result.values.shape == (queries.shape[0], k)
    assert result.scores.shape == result.values.shape
    assert result.idx.shape == result.values.shape
    assert result.idx.dtype == torch.int64
    assert result.scores.dtype == torch.float32
    assert result.values.dtype == values.dtype

    assert torch.all(result.idx >= 0)
    assert torch.all(result.idx < len(mem))
    assert torch.all(result.scores[:, :-1] >= result.scores[:, 1:]), "scores not sorted"
    assert torch.equal(result.values, values[result.idx])
    assert torch.equal(result.scores, mem.scores(queries).gather(1, result.idx))


@pytest.mark.parametrize("kind", ["fp32", "fp16", "int8"])
def test_k_is_clipped_to_size(device, kind):
    keys, values, queries = make_data(device, n=5, d=16, q=3)
    mem = make_memory(kind, device)
    mem.add(keys, values)
    result = mem.query(queries, 100)
    assert result.idx.shape == (3, 5)


@pytest.mark.parametrize("kind", ["fp32", "fp16", "int8"])
def test_empty_memory_returns_empty_result(device, kind):
    mem = make_memory(kind, device)
    queries = torch.randn(4, 16, device=device)
    result = mem.query(queries, 10)
    assert result.values.shape == (4, 0)
    assert result.scores.shape == (4, 0)
    assert result.idx.shape == (4, 0)
    assert len(mem) == 0


@pytest.mark.parametrize("kind", ["fp32", "fp16", "int8"])
def test_add_replaces_contents_and_clear(device, kind):
    keys, values, queries = make_data(device, n=100, d=32)
    mem = make_memory(kind, device)
    mem.add(keys, values)
    assert len(mem) == 100

    mem.add(keys[:10], values[:10])
    assert len(mem) == 10
    assert torch.all(mem.query(queries, 5).idx < 10)

    mem.clear()
    assert len(mem) == 0
    with pytest.raises(RuntimeError):
        _ = mem.keys


def test_fp16_matches_fp32_scores(device):
    keys, values, queries = make_data(device, n=500, d=64)
    fp32 = MemoryFP32(device=device)
    fp16 = MemoryFP16(device=device)
    fp32.add(keys, values)
    fp16.add(keys, values)
    diff = (fp32.scores(queries) - fp16.scores(queries)).abs()
    assert float(diff.max()) < 0.05


def test_int8_recall_and_score_error(device):
    keys, values, queries = make_data(device, n=4000, d=64, q=16)
    fp32 = MemoryFP32(device=device)
    int8 = MemoryINT8(device=device)
    fp32.add(keys, values)
    int8.add(keys, values)

    ref = fp32.query(queries, 10)
    got = int8.query(queries, 10)

    hits = sum(len(set(a) & set(b)) for a, b in zip(got.idx.tolist(), ref.idx.tolist()))
    recall = hits / (queries.shape[0] * 10)
    assert recall >= 0.95, f"INT8 recall too low: {recall:.4f}"

    ref_scores = fp32.scores(queries).gather(1, got.idx)
    assert float((ref_scores - got.scores).abs().mean()) < 0.05


def test_int8_footprint_is_about_four_times_smaller(device):
    keys, values, _ = make_data(device, n=10_000, d=128)
    fp32 = MemoryFP32(device=device)
    int8 = MemoryINT8(device=device)
    fp32.add(keys, values)
    int8.add(keys, values)
    ratio = fp32.footprint_bytes() / int8.footprint_bytes()
    assert 3.5 < ratio < 4.5


def test_dim_and_device_validation(device):
    mem = MemoryFP32(device=device)
    with pytest.raises(ValueError):
        mem.add(torch.randn(4, 8, device=device)[0], torch.zeros(4))
    mem.add(torch.randn(4, 8, device=device), torch.zeros(4))
    with pytest.raises(ValueError):
        mem.query(torch.randn(2, 7, device=device), 1)
    with pytest.raises(ValueError):
        mem.query(torch.randn(2, 8, device=device), -1)
    with pytest.raises(ValueError):
        mem.add(torch.randn(4, 8, device=device), torch.zeros(3))
