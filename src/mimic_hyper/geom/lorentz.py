from __future__ import annotations

import torch

from mimic_hyper.third_party.helm.hypercore.manifolds import Lorentz as _HelmLorentz


class LorentzManifold:
    """
    Small adapter around HELM/HyperCore's Lorentz manifold implementation.

    We interpret `curvature` here as the positive constant `c` in the hyperboloid
    constraint:  -x0^2 + ||x_space||^2 = -c  (so curvature is -1/c).
    """

    def __init__(self, curvature: float = 1.0, eps: float = 1e-6) -> None:
        self.curvature = float(curvature)
        self.eps = float(eps)
        self._m = _HelmLorentz(c=self.curvature, learnable=False)

    @property
    def c(self) -> torch.Tensor:
        return self._m.c

    @property
    def raw(self) -> _HelmLorentz:
        return self._m

    def minkowski_dot(self, x: torch.Tensor, y: torch.Tensor, keepdim: bool = False) -> torch.Tensor:
        return self._m.l_inner(x, y, keep_dim=keepdim, dim=-1)

    def project(self, x: torch.Tensor) -> torch.Tensor:
        return self._m.projx(x, dim=-1)

    def expmap0(self, v: torch.Tensor) -> torch.Tensor:
        return self._m.expmap0(v)

    def logmap0(self, x: torch.Tensor) -> torch.Tensor:
        return self._m.logmap0(x)

    def distance(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self._m.induced_distance(x, y)

    def parallel_transport0(self, x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        # HELM's ptransp0 expects 2D tensors; we reshape to support arbitrary batch shapes.
        orig_shape = v.shape
        if v.ndim == 2:
            return self._m.ptransp0(x, v)
        v2 = v.reshape(-1, orig_shape[-1])
        x2 = x.reshape(-1, x.shape[-1])
        out2 = self._m.ptransp0(x2, v2)
        return out2.reshape(orig_shape)

