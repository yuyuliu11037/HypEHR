from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch


@dataclass(frozen=True)
class LorentzManifold:
    """Lorentz/hyperboloid model utilities (skeleton).

    Convention (typical):
      - Points x in R^{d+1} satisfy <x, x>_L = -1/c, x0 > 0
      - Minkowski inner product: <x, y>_L = -x0*y0 + sum_{i=1..d} xi*yi
    """

    curvature: float = 1.0
    eps: float = 1e-6

    def minkowski_dot(self, x: torch.Tensor, y: torch.Tensor, keepdim: bool = False) -> torch.Tensor:
        # TODO: implement Minkowski inner product along last dim.
        raise NotImplementedError

    def project(self, x: torch.Tensor) -> torch.Tensor:
        # TODO: project arbitrary points to hyperboloid constraint surface.
        raise NotImplementedError

    def expmap0(self, v: torch.Tensor) -> torch.Tensor:
        # TODO: exponential map at the origin.
        raise NotImplementedError

    def logmap0(self, x: torch.Tensor) -> torch.Tensor:
        # TODO: logarithmic map at the origin.
        raise NotImplementedError

    def distance(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        # TODO: implement Lorentz distance.
        raise NotImplementedError

    def parallel_transport0(self, x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        # TODO: parallel transport from origin to x.
        raise NotImplementedError


