"""
HELM-D decoder (vendored from HELM).

Note: This project uses a bidirectional encoder variant for EHR classification,
but we vendor the upstream HELM-D module for reference/completeness.
"""

from __future__ import annotations

from collections import OrderedDict
import math
import re

import torch
import torch.nn.functional as F

from ..hypercore.manifolds import Lorentz
from ..hypercore import nn as hnn
from ..hypercore.models import LorentzFeedForward


def precompute_theta_pos_frequencies(head_dim: int, seq_len: int, theta: float = 10000.0) -> torch.Tensor:
    head_dim -= 1
    assert head_dim % 2 == 0, "Dimension must be divisible by 2"
    theta_numerator = torch.arange(0, head_dim, 2).float()
    theta = 1.0 / (theta ** (theta_numerator / head_dim))
    m = torch.arange(seq_len)
    freqs = torch.outer(m, theta).float()
    return torch.polar(torch.ones_like(freqs), freqs)


class _LTransformerDecoderBlock(torch.nn.Module):
    def __init__(self, manifold, d_model: int, n_head: int):
        super().__init__()
        dim_per_head = d_model // n_head
        self.manifold = manifold

        self.attn = hnn.LorentzMultiheadAttention(
            manifold, dim_per_head, dim_per_head, n_head, attention_type="full", trans_heads_concat=True
        )
        self.ln_1 = hnn.LorentzRMSNorm(manifold, d_model - 1)
        self.mlp = LorentzFeedForward(manifold, d_model, d_model * 4)
        self.ln_2 = hnn.LorentzRMSNorm(manifold, d_model - 1)
        self.res1 = hnn.LResNet(manifold, use_scale=True, scale=4.0 * math.sqrt(d_model))
        self.res2 = hnn.LResNet(manifold, use_scale=True, scale=4.0 * math.sqrt(d_model))

    def forward(self, x: torch.Tensor, attn_mask=None, rope=None) -> torch.Tensor:
        lx = self.ln_1(x)
        ax = self.attn(lx, lx, output_attentions=False, mask=attn_mask, rot_pos=rope)
        x = self.res1(x, ax)
        x = self.res2(x, self.mlp(self.ln_2(x)))
        return x


class LTransformerDecoder(torch.nn.Module):
    def __init__(
        self,
        manifold_in: Lorentz,
        manifold_hidden: Lorentz,
        manifold_out: Lorentz,
        arch: str,
        vocab_size: int,
        context_length: int,
        grad_checkpointing: bool = False,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.grad_checkpointing = grad_checkpointing
        self.manifold_in = manifold_in
        self.manifold_hidden = manifold_hidden
        self.manifold_out = manifold_out

        self.layers = int(re.search(r"L(\\d+)", arch).group(1))
        self.width = int(re.search(r"W(\\d+)", arch).group(1))
        _attn = re.search(r"A(\\d+)", arch)
        self.heads = int(_attn.group(1)) if _attn else self.width // 64

        self.token_embed = hnn.LorentzEmbeddings(
            manifold_in, vocab_size, self.width, manifold_out=manifold_hidden, posit_embed=False
        )

        self.resblocks = torch.nn.ModuleList([_LTransformerDecoderBlock(manifold_hidden, self.width, self.heads) for _ in range(self.layers)])

        self.ln_final = hnn.LorentzRMSNorm(manifold_hidden, self.width - 1)
        self.final_proj = hnn.LorentzLinear(manifold_hidden, self.width, self.width - 1, manifold_out=manifold_hidden)
        self.mapping = torch.nn.Linear(self.width, self.vocab_size, bias=False)

        attn_mask = torch.triu(torch.full((context_length, context_length), float("-inf")), diagonal=1)
        self.register_buffer("attn_mask", attn_mask.bool())
        rope_vals = precompute_theta_pos_frequencies(self.width // self.heads, self.context_length)
        self.register_buffer("freqs_complex", rope_vals)

    def forward(self, text_tokens: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        max_len = text_tokens.shape[-1]
        causal = self.attn_mask[:max_len, :max_len]
        _attn_mask = (causal.unsqueeze(0) | attn_mask) if attn_mask is not None else causal

        token_embeddings = self.token_embed(text_tokens)
        freqs_cis = self.freqs_complex[:max_len]

        decoder_features = token_embeddings
        for block in self.resblocks:
            decoder_features = block(decoder_features, _attn_mask, freqs_cis)

        decoder_features = self.final_proj(decoder_features)
        decoder_features = self.ln_final(decoder_features)
        logits = self.mapping(decoder_features).float()
        return logits

