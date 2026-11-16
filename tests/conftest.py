from __future__ import annotations

import pytest


@pytest.fixture
def device():
    """Run on CUDA when present, otherwise CPU (local syntax/smoke checks)."""
    torch = pytest.importorskip("torch")
    return "cuda" if torch.cuda.is_available() else "cpu"
