"""Synthetic and real retrieval data.

Keys are ``float32 [N, D]``. Values are ``float32 [N]`` payloads (here simply
``0..N-1``, which makes correctness checks and gathers easy to read). Queries
are ``[Q, D]`` and are generated once per dataset so every variant sees the
exact same inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F


@dataclass
class RetrievalData:
    keys: torch.Tensor     # [N, D] float32
    values: torch.Tensor   # [N]
    queries: torch.Tensor  # [Q, D] float32


def make_retrieval_data(
    n: int,
    d: int,
    num_queries: int,
    device,
    *,
    seed: int = 0,
    normalize: bool = False,
) -> RetrievalData:
    """Gaussian keys/values/queries, deterministic for a given seed."""
    if n <= 0 or d <= 0 or num_queries <= 0:
        raise ValueError("n, d and num_queries must be positive")

    torch.manual_seed(seed)
    keys = torch.randn(n, d, device=device, dtype=torch.float32)
    values = torch.arange(n, device=device, dtype=torch.float32)
    torch.manual_seed(seed + 1)
    queries = torch.randn(num_queries, d, device=device, dtype=torch.float32)

    if normalize:
        keys = F.normalize(keys, dim=-1)
        queries = F.normalize(queries, dim=-1)
    return RetrievalData(keys=keys, values=values, queries=queries)


def load_embeddings(
    path: str | Path,
    num_queries: int,
    device,
    *,
    seed: int = 0,
    normalize: bool = True,
) -> RetrievalData:
    """Load real embeddings (``.npy`` or ``.pt``) and split off queries.

    NOT IMPLEMENTED YET (stretch goal, Phase 7). Expected file: a ``[N, D]``
    float array. The last ``num_queries`` rows become queries. Normalization is
    on by default because text embeddings are typically compared by cosine.
    """
    raise NotImplementedError(
        "load_embeddings is a stretch-goal stub: export a [N, D] .npy/.pt file "
        "and implement the split here (docs/PLAN.md, Phase 7)"
    )
