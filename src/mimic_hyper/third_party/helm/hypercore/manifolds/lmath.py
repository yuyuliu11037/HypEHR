"""
Minimal Lorentz math utilities (vendored from HELM/HyperCore).

Only the operations required by the vendored transformer stack are included.
"""

from __future__ import annotations

import torch


def _inner(u: torch.Tensor, v: torch.Tensor, keepdim: bool = False, dim: int = -1) -> torch.Tensor:
    """Minkowski inner product <u, v>_L = -u0*v0 + sum_{i>=1} ui*vi."""
    d = u.size(dim) - 1
    uv = u * v
    if not keepdim:
        return -uv.narrow(dim, 0, 1).squeeze(dim) + uv.narrow(dim, 1, d).sum(dim=dim, keepdim=False)
    return -uv.narrow(dim, 0, 1) + uv.narrow(dim, 1, d).sum(dim=dim, keepdim=True)


def cinner(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Batch Lorentz inner product via matrix multiply, used in attention."""
    x = x.clone()
    x.narrow(-1, 0, 1).mul_(-1)
    return x @ y.transpose(-1, -2)

