"""
LorentzEmbeddings (vendored from HELM/HyperCore).

Learned Lorentz token embeddings with optional learned positional embeddings.
"""

from __future__ import annotations

import math
import warnings
from typing import List

import torch
import torch.nn as nn
from geoopt import ManifoldParameter

from ...manifolds import Lorentz
from ..conv import LResNet
from ..linear import LorentzLinear


class LorentzEmbeddings(nn.Module):
    def __init__(
        self,
        manifold_in: Lorentz,
        num_embeddings: int,
        embedding_dim: int,
        padding_idx: int | None = None,
        feat_merge: str = "concat",
        feat_vec_exponent: float = 0.7,
        feat_vec_size: int = -1,
        feat_padding_idx: List[int] | None = None,
        feat_vocab_sizes: List[int] | None = None,
        max_len: int = 5000,
        posit_embed: bool = True,
        manifold_out: Lorentz | None = None,
    ):
        super().__init__()
        feat_vocab_sizes = feat_vocab_sizes or []
        feat_padding_idx = feat_padding_idx or []
        self._validate_args(feat_merge, feat_vocab_sizes, feat_vec_exponent, feat_vec_size, feat_padding_idx)

        self.word_padding_idx = padding_idx
        self.word_vec_size = embedding_dim
        self.manifold_in = manifold_in
        self.manifold_out = manifold_out
        self.posit_embed = posit_embed

        # (Features support retained for compatibility; we only use words.)
        vocab_sizes = [num_embeddings]
        emb_dims = [embedding_dim]
        self.embedding_size = sum(emb_dims) if feat_merge == "concat" else embedding_dim

        if self.posit_embed:
            pe = self.manifold_in.random_normal((max_len, 1, self.embedding_size), std=math.sqrt(0.02))
            self.positional_encoding = ManifoldParameter(pe, manifold=self.manifold_in, requires_grad=True)
            self.point = LorentzLinear(self.manifold_in, self.embedding_size, self.embedding_size - 1, manifold_out=self.manifold_out)

        self.add_pos = LResNet(self.manifold_in, use_scale=True)
        emb = self.manifold_in.random_normal((vocab_sizes[0], emb_dims[0]))
        self.embedding = ManifoldParameter(emb, manifold=self.manifold_in)

    def _validate_args(
        self,
        feat_merge: str,
        feat_vocab_sizes: List[int],
        feat_vec_exponent: float,
        feat_vec_size: int,
        feat_padding_idx: List[int],
    ) -> None:
        if feat_merge == "sum":
            if feat_vec_exponent != 0.7:
                warnings.warn("feat_vec_exponent is unused for feat_merge=sum")
            if feat_vec_size != -1:
                warnings.warn("feat_vec_size is unused for feat_merge=sum")
        elif feat_vec_size > 0:
            if feat_vec_exponent != -1:
                warnings.warn("feat_vec_exponent is unused for positive feat_vec_size")
        else:
            if feat_vec_exponent <= 0:
                raise ValueError("feat_vec_exponent must be > 0")
        if len(feat_vocab_sizes) != len(feat_padding_idx):
            raise ValueError("Unequal number of feat_vocab_sizes and feat_padding_idx")

    def forward(self, source: torch.Tensor, use_feats: bool = False, batch_first: bool = True, step=None) -> torch.Tensor:
        # In HELM, embedding ManifoldParameter already stores Lorentz points.
        if source.max() >= self.embedding.size(0):
            raise ValueError("Token index cannot exceed vocab size")

        if use_feats:
            if batch_first:
                source = source.permute(1, 0, 2).contiguous()
            shape = source.shape[:-1]
            source = self.embedding.index_select(0, source.view(-1)).view(shape + (-1,))
        else:
            if batch_first:
                source = source.permute(1, 0).contiguous()
            source = self.embedding.index_select(0, source.view(-1)).view(source.shape + (-1,))

        if self.posit_embed:
            pe = self.positional_encoding[: source.size(0)] if step is None else self.positional_encoding[step]
            emb = self.add_pos(source, pe)
            if batch_first:
                emb = emb.permute(1, 0, 2)
            emb = self.point(emb)
            return emb

        # no positional embedding: just map manifolds if needed
        emb = source
        if self.manifold_out is not None:
            emb = emb * (self.manifold_out.c / self.manifold_in.c).sqrt()
        return emb.permute(1, 0, 2)

