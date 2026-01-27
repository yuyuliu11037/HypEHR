from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn

from mimic_hyper.third_party.helm.hypercore.manifolds import Lorentz
from mimic_hyper.third_party.helm.hypercore.nn.attention import LorentzEmbeddings, LorentzMultiheadAttention
from mimic_hyper.third_party.helm.hypercore.nn.conv import LResNet, LorentzRMSNorm
from mimic_hyper.third_party.helm.hypercore.nn.linear import LorentzLinear
from mimic_hyper.third_party.helm.hypercore.models import LorentzFeedForward


@dataclass(frozen=True)
class HelmDEncoderConfig:
    vocab_size: int
    max_seq_len: int
    space_dim: int
    num_layers: int
    num_heads: int
    curvature_c: float = 1.0
    dropout: float = 0.0
    padding_idx: int = 0

    @property
    def model_dim(self) -> int:
        # total Lorentz dimension = time + space
        return self.space_dim + 1


class HelmDEncoderBlock(nn.Module):
    def __init__(self, manifold: Lorentz, d_model: int, n_head: int) -> None:
        super().__init__()
        if d_model % n_head != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_head ({n_head})")
        dim_per_head = d_model // n_head
        self.manifold = manifold

        self.attn = LorentzMultiheadAttention(
            manifold,
            in_channels=dim_per_head,
            out_channels=dim_per_head,
            num_heads=n_head,
            attention_type="full",
            trans_heads_concat=True,
        )
        self.ln_1 = LorentzRMSNorm(manifold, d_model - 1)
        self.mlp = LorentzFeedForward(manifold, d_model, d_model * 4)
        self.ln_2 = LorentzRMSNorm(manifold, d_model - 1)
        # HELM uses Lorentz centroid-based residuals with scaling
        self.res1 = LResNet(manifold, use_scale=True, scale=4.0 * math.sqrt(d_model))
        self.res2 = LResNet(manifold, use_scale=True, scale=4.0 * math.sqrt(d_model))

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # attn_mask: bool, where True means "mask out" (e.g. padding positions)
        lx = self.ln_1(x)
        ax = self.attn(lx, lx, output_attentions=False, mask=attn_mask)
        x = self.res1(x, ax)
        x = self.res2(x, self.mlp(self.ln_2(x)))
        return x


class HelmDEncoder(nn.Module):
    """
    HELM-D-style Lorentz transformer encoder (bidirectional) for sequences.

    Returns Lorentz hidden states with shape (B, L, D) where D = space_dim + 1.
    """

    def __init__(self, cfg: HelmDEncoderConfig) -> None:
        super().__init__()
        self.cfg = cfg
        # Use a single curvature for input/hidden/output manifolds for now.
        self.manifold_in = Lorentz(c=cfg.curvature_c, learnable=False)
        self.manifold_hidden = Lorentz(c=cfg.curvature_c, learnable=False)
        self.manifold_out = Lorentz(c=cfg.curvature_c, learnable=False)

        self.token_embed = LorentzEmbeddings(
            self.manifold_in,
            num_embeddings=cfg.vocab_size,
            embedding_dim=cfg.model_dim,
            padding_idx=cfg.padding_idx,
            max_len=cfg.max_seq_len,
            posit_embed=True,
            manifold_out=self.manifold_hidden,
        )

        self.blocks = nn.ModuleList([HelmDEncoderBlock(self.manifold_hidden, cfg.model_dim, cfg.num_heads) for _ in range(cfg.num_layers)])
        self.final_proj = LorentzLinear(self.manifold_hidden, cfg.model_dim, cfg.model_dim - 1, manifold_out=self.manifold_out)
        self.final_norm = LorentzRMSNorm(self.manifold_out, cfg.model_dim - 1)

        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
          input_ids: (B, L)
          attention_mask: (B, L) where 1=keep, 0=pad
        """
        x = self.token_embed(input_ids)  # (B, L, D)
        x = self.drop(x)

        attn_mask = None
        if attention_mask is not None:
            # LorentzMultiheadAttention expects True to mean masked positions.
            attn_mask = attention_mask == 0

        for blk in self.blocks:
            x = blk(x, attn_mask=attn_mask)

        x = self.final_proj(x)
        x = self.final_norm(x)
        return x

