"""Symmetric per-row INT8 quantization.

Layout: one float32 scale per key vector, ``scale = max|x| / 127``.
Zero rows are stored as all-zero codes with ``scale = 1.0`` so that
dequantization stays exact and division is always safe.

Rounding uses ``torch.round`` (round-half-to-even). The CUDA kernel must use
``__float2int_rn`` / ``rintf`` (also nearest-even) so that the kernel and the
PyTorch reference agree bit-for-bit on the same input.
"""

from __future__ import annotations

import torch

INT8_MAX = 127


def quantize_int8(x: torch.Tensor, dim: int = -1) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``x`` along ``dim``.

    Returns ``(codes int8, scales float32)`` with the quantized dimension
    squeezed out of ``scales``: for ``x [N, D]`` and ``dim=-1`` this is
    ``codes [N, D]`` and ``scales [N]``.
    """
    if not torch.is_tensor(x):
        raise TypeError(f"x must be a tensor, got {type(x).__name__}")
    if not x.is_floating_point():
        raise TypeError(f"x must be floating point, got {x.dtype}")
    if x.dim() == 0:
        raise ValueError("x must have at least one dimension")

    x = x.detach().float().contiguous()
    amax = x.abs().amax(dim=dim, keepdim=True)
    scale = amax / INT8_MAX
    safe_scale = torch.where(scale > 0, scale, torch.ones_like(scale))

    codes = torch.round(x / safe_scale).clamp_(-INT8_MAX, INT8_MAX).to(torch.int8)
    return codes, safe_scale.squeeze(dim)


def dequantize_int8(
    codes: torch.Tensor, scales: torch.Tensor, dim: int = -1
) -> torch.Tensor:
    """Inverse of :func:`quantize_int8`; returns float32."""
    if codes.dtype != torch.int8:
        raise TypeError(f"codes must be int8, got {codes.dtype}")
    if codes.dim() != 2:
        raise ValueError(f"codes must be [N, D], got shape {tuple(codes.shape)}")
    if scales.shape[0] != codes.shape[0]:
        raise ValueError(
            f"expected {codes.shape[0]} scales, got {scales.shape[0]}"
        )
    return codes.float() * scales.float().unsqueeze(dim)


def max_quant_error(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Per-row ``|x - dequant(quant(x))|.max()``; useful in tests."""
    codes, scales = quantize_int8(x, dim=dim)
    return (x.float() - dequantize_int8(codes, scales, dim=dim)).abs().amax(dim=dim)
