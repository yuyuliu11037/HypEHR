"""
LorentzMultiheadAttention (vendored from HELM/HyperCore).

Implements hyperbolic full attention via Lorentz inner products and Lorentzian
centroid aggregation.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ...manifolds import Lorentz
from ..conv.conv_util_layers import LorentzActivation, LorentzDropout, LorentzLayerNorm, LorentzNormalization, LResNet
from ..linear.lorentz_CLS import LorentzCLS


class LorentzMultiheadAttention(nn.Module):
    """
    Multi-head attention in Lorentzian geometry.

    Requires input dimension to be dimension-per-head for query/source inputs.
    """

    def __init__(
        self,
        manifold: Lorentz,
        in_channels: int,
        out_channels: int,
        num_heads: int,
        use_weight: bool = True,
        power_k: float = 2.0,
        attention_type: str = "linear_focused",
        trans_heads_concat: bool = False,
        normalize: bool = False,
    ):
        super().__init__()
        self.manifold = manifold
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_heads = num_heads
        self.use_weight = use_weight
        self.attention_type = attention_type
        self.Wk = nn.Linear(num_heads * self.in_channels, num_heads * (self.out_channels - 1))
        self.Wq = nn.Linear(num_heads * self.in_channels, num_heads * (self.out_channels - 1))
        self.Wv = nn.Linear(num_heads * self.in_channels, num_heads * (self.out_channels - 1)) if use_weight else None
        self.scale = nn.Parameter(torch.tensor([math.sqrt(num_heads * out_channels)]))
        self.bias = nn.Parameter(torch.zeros(()))
        if self.attention_type == "linear_focused":
            self.v_map_mlp = nn.Linear(in_channels - 1, out_channels, bias=True)
            self.norm_scale = nn.Parameter(torch.ones(()))
        self.power_k = power_k
        self.trans_heads_concat = trans_heads_concat
        if self.trans_heads_concat:
            self.final_linear = nn.Linear(self.num_heads * (self.out_channels), self.num_heads * self.out_channels - 1)
        self.normalize = normalize

    @staticmethod
    def fp(x: torch.Tensor, p: int = 2) -> torch.Tensor:
        norm_x = torch.norm(x, p=2, dim=-1, keepdim=True)
        norm_x_p = torch.norm(x**p, p=2, dim=-1, keepdim=True)
        return (norm_x / norm_x_p) * x**p

    def project(self, x: torch.Tensor) -> torch.Tensor:
        x_space = x
        x_time = ((x_space**2).sum(dim=-1, keepdims=True) + self.manifold.c) ** 0.5
        return torch.cat([x_time, x_space], dim=-1)

    def shape_mask(self, mask: torch.Tensor | None, batch_size: int, num_heads: int, seq_len: int) -> torch.Tensor | None:
        if mask is None:
            return None
        if mask.dim() == 4:
            if mask.shape == (batch_size, num_heads, seq_len, seq_len):
                return mask
            raise ValueError("Mask with 4 dims must be [B, H, N, N]")
        if mask.dim() == 2:
            m, n = mask.shape
            if (m == seq_len) and (n == seq_len):
                return mask.unsqueeze(0).unsqueeze(0)
            return mask.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, N]
        if mask.dim() == 3:
            b, m, n = mask.shape
            if (m == seq_len) and (n == seq_len):
                return mask.unsqueeze(1)  # [B, 1, N, N]
            if (m == 1) and (n == seq_len):
                mask = mask.squeeze(1)
                return mask.unsqueeze(1).unsqueeze(2)
            if (m == num_heads) and (n == seq_len):
                return mask.unsqueeze(2)
        raise ValueError("Unsupported mask shape")

    def apply_rotary_embeddings(self, x: torch.Tensor, freqs_complex: torch.Tensor, device: torch.device) -> torch.Tensor:
        x_complex = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
        freqs_complex = freqs_complex.unsqueeze(0).unsqueeze(2)
        x_rotated = x_complex * freqs_complex
        x_out = torch.view_as_real(x_rotated).reshape(*x.shape)
        return x_out.type_as(x).to(device)

    def full_attention(
        self,
        qs: torch.Tensor,
        ks: torch.Tensor,
        vs: torch.Tensor,
        output_attentions: bool = False,
        mask: torch.Tensor | None = None,
    ):
        qs = self.project(qs)
        ks = self.project(ks)
        vs = self.project(vs)
        if self.normalize:
            qs = LorentzNormalization(self.manifold)(qs)
            ks = LorentzNormalization(self.manifold)(ks)
        att_weight = 2 * self.manifold.c + 2 * self.manifold.cinner(qs.transpose(1, 2), ks.transpose(1, 2))
        att_weight = att_weight / self.scale + self.bias
        if mask is not None:
            att_weight = att_weight.masked_fill(mask, -1e18)
        att_weight = nn.Softmax(dim=-1)(att_weight)
        att_output = self.manifold.lorentzian_centroid(vs.transpose(1, 2), att_weight)  # [B, H, N, D]
        att_output = att_output.transpose(1, 2)  # [B, N, H, D]
        if self.trans_heads_concat:
            att_output_space = self.final_linear(att_output.reshape(att_output.size(0), att_output.size(1), self.num_heads * self.out_channels))
            att_output_time = ((att_output_space**2).sum(dim=-1, keepdims=True) + self.manifold.c).sqrt()
            att_output = torch.cat([att_output_time, att_output_space], dim=-1)
        else:
            att_output = self.manifold.lorentzian_centroid(att_output)
        return (att_output, att_weight) if output_attentions else att_output

    def linear_focus_attention(
        self,
        hyp_qs: torch.Tensor,
        hyp_ks: torch.Tensor,
        hyp_vs: torch.Tensor,
        output_attentions: bool = False,
        mask: torch.Tensor | None = None,
    ):
        qs = hyp_qs[..., 1:]
        ks = hyp_ks[..., 1:]
        v = hyp_vs[..., 1:]
        phi_qs = (F.relu(qs) + 1e-6) / (self.norm_scale.abs() + 1e-6)
        phi_ks = (F.relu(ks) + 1e-6) / (self.norm_scale.abs() + 1e-6)
        phi_qs = self.fp(phi_qs, p=self.power_k)
        phi_ks = self.fp(phi_ks, p=self.power_k)
        k_transpose_v = torch.einsum("bnhm,bnhd->bhmd", phi_ks, v)
        numerator = torch.einsum("bnhm,bhmd->bnhd", phi_qs, k_transpose_v)
        denominator = torch.einsum("bnhd,bhd->bnh", phi_qs, torch.einsum("bnhd->bhd", phi_ks)).unsqueeze(-1)
        attn_output = numerator / (denominator + 1e-6)
        vss = self.v_map_mlp(v)
        attn_output = attn_output + vss
        if self.trans_heads_concat:
            attn_output = self.final_linear(attn_output.reshape(attn_output.size(0), -1, self.num_heads * self.out_channels))
        else:
            attn_output = attn_output.mean(dim=1)
        attn_output_time = ((attn_output**2).sum(dim=-1, keepdims=True) + self.manifold.c) ** 0.5
        attn_output = torch.cat([attn_output_time, attn_output], dim=-1)
        return (attn_output, attn_output) if output_attentions else attn_output

    def forward(
        self,
        query_input: torch.Tensor,
        source_input: torch.Tensor,
        output_attentions: bool = False,
        mask: Optional[torch.Tensor] = None,
        rot_pos: Optional[torch.Tensor] = None,
        edge_index=None,
        edge_weight=None,
    ):
        batch_size, seq_length, _ = source_input.size()
        if mask is not None:
            mask = self.shape_mask(mask, batch_size, self.num_heads, seq_length)
        query = self.Wq(query_input).view(batch_size, seq_length, self.num_heads, self.out_channels - 1)
        key = self.Wk(source_input).view(batch_size, seq_length, self.num_heads, self.out_channels - 1)
        if rot_pos is not None:
            query = self.apply_rotary_embeddings(query, rot_pos, query.device)
            key = self.apply_rotary_embeddings(key, rot_pos, key.device)
        if self.use_weight:
            value = self.Wv(source_input).view(batch_size, seq_length, self.num_heads, self.out_channels - 1)
        else:
            value = source_input.view(batch_size, seq_length, self.num_heads, self.out_channels)
        if output_attentions:
            if self.attention_type == "linear_focused":
                return self.linear_focus_attention(query, key, value, output_attentions, mask)
            if self.attention_type == "full":
                return self.full_attention(query, key, value, output_attentions, mask)
            raise NotImplementedError
        if self.attention_type == "linear_focused":
            return self.linear_focus_attention(query, key, value, output_attentions, mask)
        if self.attention_type == "full":
            return self.full_attention(query, key, value, output_attentions, mask)
        raise NotImplementedError

