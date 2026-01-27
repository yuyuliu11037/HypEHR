"""
Lorentz (hyperboloid) manifold.

Vendored (and lightly trimmed) from HELM/HyperCore:
https://github.com/Graph-and-Geometric-Learning/helm
"""

from __future__ import annotations

from typing import Optional, Tuple

import geoopt
import numpy as np
import torch
from geoopt import Lorentz as LorentzOri

from ..utils import artanh, tanh
from . import lmath as math


def arcosh(x: torch.Tensor) -> torch.Tensor:
    z = torch.sqrt(torch.clamp_min(x.double().pow(2) - 1.0, 1e-6))
    return torch.log(x + z).to(x.dtype)


class Lorentz(LorentzOri):
    """
    Hyperboloid manifold in (d+1)-dim ambient space:
      -x0^2 + x1^2 + ... + xd^2 = -c, x0 > 0, c > 0

    Curvature = -1/c.
    """

    def __init__(self, c: float = 1.0, learnable: bool = False):
        super().__init__(c, learnable=learnable)
        self.max_norm = 50.0
        self.min_norm = 1e-6
        self.eps = {torch.float32: 1e-6, torch.float64: 1e-8}
        self.name = "Lorentz"
        self.c = self.k

    def l_inner(self, x: torch.Tensor, y: torch.Tensor, keep_dim: bool = False, dim: int = -1) -> torch.Tensor:
        return math._inner(x, y, keepdim=keep_dim, dim=dim)

    def sqdist(self, x: torch.Tensor, y: torch.Tensor, norm_control: bool = True) -> torch.Tensor:
        return self.lorentzian_distance(x, y)

    def induced_distance(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        xy_inner = self.l_inner(x, y)
        sqrt_c = self.c**0.5
        return sqrt_c * arcosh((xy_inner / self.c).clamp_min(1 + self.eps[x.dtype]))

    def lorentzian_distance(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        # squared Lorentzian distance proxy used by attention
        xy_inner = self.l_inner(x, y)
        return -2 * (self.c + xy_inner)

    def proj(self, p: torch.Tensor, dim: int = -1) -> torch.Tensor:  # geoopt API compatibility
        return self.projx(p, dim)

    def proj_tan_zero(self, u: torch.Tensor) -> torch.Tensor:
        zeros = torch.zeros_like(u)
        zeros[:, 0] = self.c**0.5
        return self.proju(zeros, u)

    def proj_tan0(self, u: torch.Tensor) -> torch.Tensor:
        return self.proj_tan_zero(u)

    def normalize_input(self, x: torch.Tensor) -> torch.Tensor:
        num_nodes = x.size(0)
        zeros = torch.zeros(num_nodes, 1, dtype=x.dtype, device=x.device)
        x_tan = torch.cat((zeros, x), dim=1)
        return self.expmap0(x_tan)

    def normalize_tan0(self, p_tan: torch.Tensor) -> torch.Tensor:
        zeros = torch.zeros_like(p_tan)
        zeros[:, 0] = self.c**0.5
        return self.proju(zeros, p_tan)

    def matvec_regular(self, m: torch.Tensor, x: torch.Tensor, b: torch.Tensor, use_bias: bool) -> torch.Tensor:
        d = x.size(1) - 1
        x_tan = self.logmap0(x)
        x_head = x_tan.narrow(1, 0, 1)
        x_tail = x_tan.narrow(1, 1, d)
        mx = x_tail @ m.transpose(-1, -2)
        mx_b = mx + b if use_bias else mx
        mx = torch.cat((x_head, mx_b), dim=1)
        mx = self.normalize_tan0(mx)
        mx = self.expmap0(mx)
        cond = (mx == 0).prod(-1, keepdim=True, dtype=torch.uint8)
        res = torch.zeros(1, dtype=mx.dtype, device=mx.device)
        return torch.where(cond, res, mx)

    def lorentzian_centroid(self, x: torch.Tensor, weight: Optional[torch.Tensor] = None, dim: int = -1) -> torch.Tensor:
        if weight is not None:
            ave = weight @ x
        else:
            ave = x.mean(dim=-2)
        denom = (-self.l_inner(ave, ave, dim=dim, keep_dim=True)).abs().clamp_min(self.eps[x.dtype]).sqrt()
        return self.c.sqrt() * ave / denom

    def ptransp0(self, y: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        zeros = torch.zeros_like(v)
        zeros[:, 0] = self.c**0.5
        v = self.normalize_tan0(v)
        return self.ptransp(zeros, y, v)

    def ptransp(self, x: torch.Tensor, y: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        # transport v from x to y
        K = 1.0 / self.c
        yv = self.l_inner(y, v, keep_dim=True)
        xy = self.l_inner(x, y, keep_dim=True)
        frac = K * yv / (1 - K * xy).clamp_min(1e-6)
        return v + frac * (x + y)

    def cinner(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return math.cinner(x, y)

    def random_normal(self, *size, mean=0, std=1, dtype=None, device=None) -> "geoopt.ManifoldTensor":
        if device is not None and device != self.c.device:
            raise ValueError("`device` does not match manifold device, set device=None")
        if dtype is not None and dtype != self.c.dtype:
            raise ValueError("`dtype` does not match manifold dtype, set dtype=None")
        tens = torch.randn(*size, device=self.c.device, dtype=self.c.dtype) * std + mean
        tens /= tens.norm(dim=-1, keepdim=True)
        return geoopt.ManifoldTensor(self.expmap0(tens), manifold=self)

    def origin(self, *size, dtype=None, device=None, seed: int = 42) -> "geoopt.ManifoldTensor":
        if dtype is None:
            dtype = self.c.dtype
        if device is None:
            device = self.c.device
        zero_point = torch.zeros(*size, dtype=dtype, device=device)
        zero_point[..., 0] = torch.sqrt(self.c)
        return geoopt.ManifoldTensor(zero_point, manifold=self)

    def mobius_add(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        u = self.logmap0(y)
        v = self.ptransp0(x, u)
        return self.expmap(v, x)

    def mobius_matvec(self, m: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        u = self.logmap0(x)
        mu = u @ m.transpose(-1, -2)
        return self.expmap0(mu)

    def _check_point_on_manifold(
        self,
        x: torch.Tensor,
        *,
        atol: float = 1e-5,
        rtol: float = 1e-5,
        dim: int = -1,
    ) -> Tuple[bool, Optional[str]]:
        dn = x.size(dim) - 1
        x2 = x**2
        quad_form = -x2.narrow(dim, 0, 1) + x2.narrow(dim, 1, dn).sum(dim=dim, keepdim=True)
        ok = torch.allclose(quad_form, -self.k, atol=atol, rtol=rtol)
        reason = None if ok else f\"'x' minkowski quadratic form is not equal to {-self.k.item()}\"
        return ok, reason

    def lorentz_to_poincare(self, x: torch.Tensor, dim: int = -1) -> torch.Tensor:
        beta_sqrt = self.c.reciprocal().sqrt()
        x_space = x[..., 1:]
        x_space = beta_sqrt * x_space
        return x_space / (x.narrow(dim, 0, 1) + beta_sqrt)

    def poincare_to_lorentz(self, x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
        x_norm_square = torch.sum(x * x, dim=dim, keepdim=True)
        res = torch.cat((1 / self.c + x_norm_square, 2 / self.c * x), dim=dim) / (1 / self.c - x_norm_square + eps)
        return (self.c.reciprocal().sqrt()) * res

