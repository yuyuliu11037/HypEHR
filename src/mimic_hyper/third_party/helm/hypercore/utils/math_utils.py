"""Math utility functions (vendored from HELM/HyperCore)."""

from __future__ import annotations

import torch


def tanh(x: torch.Tensor, clamp: float = 15) -> torch.Tensor:
    return x.clamp(-clamp, clamp).tanh()


def arcosh(x: torch.Tensor) -> torch.Tensor:
    return Arcosh.apply(x)


def artanh(x: torch.Tensor) -> torch.Tensor:
    return Artanh.apply(x)


class Artanh(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        x = x.clamp(-1 + 1e-15, 1 - 1e-15)
        ctx.save_for_backward(x)
        z = x.double().clamp(-1 + 1e-15, 1 - 1e-15)
        return (torch.log_(1 + z).sub_(torch.log_(1 - z))).mul_(0.5).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        (x,) = ctx.saved_tensors
        return grad_output / ((1 - x**2).clamp_min(1e-20))


class Arcosh(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        x = x.clamp(min=1.0 + 1e-15)
        ctx.save_for_backward(x)
        z = x.double()
        return (z + torch.sqrt_(z.pow(2) - 1)).clamp_min_(1e-15).log_().to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        (x,) = ctx.saved_tensors
        return grad_output / (x**2 - 1) ** 0.5

