"""
Utility Lorentz layers (vendored from HELM/HyperCore).

Includes Lorentz LayerNorm/RMSNorm, residual (centroid) addition, etc.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LorentzLayerNorm(nn.Module):
    def __init__(self, manifold_in, in_features: int, manifold_out=None):
        super().__init__()
        self.in_features = in_features
        self.manifold = manifold_in
        self.c = manifold_in.c
        self.manifold_out = manifold_out
        self.layer = nn.LayerNorm(self.in_features)

    def forward(self, x: torch.Tensor, space_only: bool = False, return_space: bool = False) -> torch.Tensor:
        x_space = x if space_only else x[..., 1:]
        x_space = self.layer(x_space)
        if return_space:
            out = x_space
        else:
            x_time = ((x_space**2).sum(dim=-1, keepdims=True) + self.c).clamp_min(1e-4).sqrt()
            out = torch.cat([x_time, x_space], dim=-1)
        if self.manifold_out is not None:
            out = out * (self.manifold_out.c / self.c).sqrt()
        return out


class LorentzNormalization(nn.Module):
    def __init__(self, manifold_in, manifold_out=None):
        super().__init__()
        self.manifold = manifold_in
        self.manifold_out = manifold_out
        self.c = manifold_in.c

    def forward(
        self,
        x: torch.Tensor,
        norm_factor: torch.Tensor | None = None,
        space_only: bool = False,
        return_space: bool = False,
    ) -> torch.Tensor:
        x_space = x if space_only else x[..., 1:]
        if norm_factor is not None:
            x_space = x_space * norm_factor
        else:
            x_space = x_space / x_space.norm(dim=-1, keepdim=True)
        if return_space:
            out = x_space
        else:
            x_time = ((x_space**2).sum(dim=-1, keepdims=True) + self.c).clamp_min(1e-4).sqrt()
            out = torch.cat([x_time, x_space], dim=-1)
        if self.manifold_out is not None:
            out = out * (self.manifold_out.c / self.c).sqrt()
        return out


class LorentzActivation(nn.Module):
    def __init__(self, manifold_in, activation, manifold_out=None):
        super().__init__()
        self.manifold = manifold_in
        self.manifold_out = manifold_out
        self.activation = activation
        self.c = manifold_in.c

    def forward(self, x: torch.Tensor, space_only: bool = False, return_space: bool = False) -> torch.Tensor:
        x_space = x if space_only else x[..., 1:]
        x_space = self.activation(x_space)
        if return_space:
            out = x_space
        else:
            x_time = ((x_space**2).sum(dim=-1, keepdims=True) + self.c).clamp_min(1e-4).sqrt()
            out = torch.cat([x_time, x_space], dim=-1)
        if self.manifold_out is not None:
            out = out * (self.manifold_out.c / self.c).sqrt()
        return out


class LorentzDropout(nn.Module):
    def __init__(self, manifold_in, dropout: float, manifold_out=None):
        super().__init__()
        self.manifold = manifold_in
        self.manifold_out = manifold_out
        self.dropout = nn.Dropout(dropout)
        self.c = manifold_in.c

    def forward(self, x: torch.Tensor, space_only: bool = False, return_space: bool = False) -> torch.Tensor:
        if not self.training:
            return x
        x_space = x if space_only else x[..., 1:]
        x_space = self.dropout(x_space)
        if return_space:
            out = x_space
        else:
            x_time = ((x_space**2).sum(dim=-1, keepdims=True) + self.c).clamp_min(1e-4).sqrt()
            out = torch.cat([x_time, x_space], dim=-1)
        if self.manifold_out is not None:
            out = out * (self.manifold_out.c / self.c).sqrt()
        return out


class LResNet(nn.Module):
    def __init__(
        self,
        manifold_in,
        weight=None,
        batch_size=None,
        use_scale: bool = False,
        scale: float | None = None,
        learn_scale: bool = False,
        manifold_out=None,
    ):
        super().__init__()
        self.manifold = manifold_in
        if weight is not None:
            self.w_y = weight
        else:
            self.w_y = nn.Parameter(torch.ones((batch_size, 1))) if batch_size else nn.Parameter(torch.tensor(1.0))
        self.scale = None
        if use_scale:
            if scale is not None:
                if learn_scale:
                    self.scale = nn.Parameter(torch.tensor(math.log(scale)))
                    self.learned_scale = True
                else:
                    self.scale = scale
                    self.learned_scale = False
            else:
                self.scale = nn.Parameter(torch.tensor(4.0))
                self.learned_scale = True
        self.c = manifold_in.c
        self.manifold_out = manifold_out

    def forward(self, x: torch.Tensor, y: torch.Tensor, weight=None) -> torch.Tensor:
        w_y = weight if weight is not None else self.w_y
        ave = x + y * w_y
        denom = (-self.manifold.l_inner(ave, ave, dim=-1, keep_dim=True)).abs().clamp_min(1e-4).sqrt()
        out = self.c.sqrt() * ave / denom
        if self.scale is not None:
            if getattr(self, "learned_scale", False):
                x_space = self.scale.exp() * out[..., 1:]
            else:
                x_space = self.scale * out[..., 1:]
            x_time = ((x_space**2).sum(dim=-1, keepdims=True) + self.c).clamp_min(1e-4).sqrt()
            out = torch.cat([x_time, x_space], dim=-1)
        if self.manifold_out is not None:
            out = out * (self.manifold_out.c / self.c).sqrt()
        return out


class LorentzRMSNorm(nn.Module):
    def __init__(self, manifold_in, dim: int, eps: float = 1e-8, manifold_out=None):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
        self.manifold_in = manifold_in
        self.manifold_out = manifold_out
        self.c = manifold_in.c

    def forward(self, x: torch.Tensor, space_only: bool = False, return_space: bool = False) -> torch.Tensor:
        x_space = x if space_only else x[..., 1:]
        normed_space = F.rms_norm(x_space, (self.dim,), self.weight, self.eps)
        if return_space:
            out = normed_space
        else:
            x_time = ((normed_space**2).sum(dim=-1, keepdims=True) + self.c).clamp_min(1e-4).sqrt()
            out = torch.cat([x_time, normed_space], dim=-1)
        if self.manifold_out is not None:
            out = out * (self.manifold_out.c / self.c).sqrt()
        return out

