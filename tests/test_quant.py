"""Quantization round-trip, zero rows, clipping and shape checks."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from memory.quant import INT8_MAX, dequantize_int8, max_quant_error, quantize_int8


def test_roundtrip_error_is_half_scale():
    torch.manual_seed(0)
    x = torch.randn(64, 128)
    codes, scales = quantize_int8(x)
    assert codes.dtype == torch.int8
    assert codes.shape == x.shape
    assert scales.shape == (64,)

    err = (x - dequantize_int8(codes, scales)).abs()
    assert torch.all(err <= (scales.unsqueeze(1) / 2) + 1e-7)


def test_codes_are_clipped_to_int8_range():
    torch.manual_seed(0)
    x = torch.randn(8, 16) * 1000
    codes, scales = quantize_int8(x)
    assert int(codes.min()) >= -INT8_MAX
    assert int(codes.max()) <= INT8_MAX
    assert torch.allclose(scales, x.abs().amax(dim=1) / INT8_MAX)


def test_zero_rows_are_safe():
    x = torch.randn(4, 32)
    x[1] = 0.0
    codes, scales = quantize_int8(x)
    assert torch.all(codes[1] == 0)
    assert scales[1] == 1.0
    dequantized = dequantize_int8(codes, scales)
    assert torch.isfinite(dequantized).all()
    assert torch.all(dequantized[1] == 0)


def test_max_quant_error_matches_manual_computation():
    torch.manual_seed(1)
    x = torch.randn(16, 24)
    manual = (x - dequantize_int8(*quantize_int8(x))).abs().amax(dim=1)
    assert torch.allclose(max_quant_error(x), manual)


def test_rejects_bad_input():
    with pytest.raises(TypeError):
        quantize_int8(torch.zeros(4, 4, dtype=torch.int64))
    with pytest.raises(TypeError):
        quantize_int8("not a tensor")
    with pytest.raises(ValueError):
        quantize_int8(torch.tensor(1.0))


def test_dequantize_rejects_wrong_shapes():
    codes = torch.zeros(4, 8, dtype=torch.int8)
    with pytest.raises(ValueError):
        dequantize_int8(codes.unsqueeze(0), torch.ones(4))
    with pytest.raises(ValueError):
        dequantize_int8(codes, torch.ones(3))
