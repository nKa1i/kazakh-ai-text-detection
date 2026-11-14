# -*- coding: utf-8 -*-
"""
src/models/contextual_backbone.py: Multi-scale contextual semantic encoder (Stream 1)
for MorphoContrastiveDetector. Combines token and positional embeddings, local
depthwise contextual 1D convolution, optional multi-scale convolutions, optional
TransformerEncoder layers, and attention + masked mean (+ max) pooling.
"""

from __future__ import annotations

from typing import NamedTuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class BackboneOutput(NamedTuple):
    """HuggingFace-compatible output wrapper exposing .last_hidden_state."""
    last_hidden_state: torch.Tensor


class ContextualSemanticBackbone(nn.Module):
    """
    Stream 1 Contextual Semantic Encoder compatible with MorphoContrastiveDetector
    and ONNX opset 18 dynamic-axis tracing.

    Computes:
      1. Token + clamped positional embeddings in R^{B x L x embed_dim}.
      2. Contextual 1D convolution (kernel_size=3) + optional parallel Conv1d(k=5) + residual connection.
      3. Optional TransformerEncoder layers (norm_first=True, enable_nested_tensor=False).
      4. Masked attention-weighted pooling concatenated with masked mean (and optional max) pooling,
         projected into index [:, 0, :] of `.last_hidden_state` as h_sem.
    """

    def __init__(
        self,
        vocab_size: int = 8192,
        embed_dim: int = 128,
        max_pos: int = 256,
        dropout: float = 0.15,
        num_transformer_layers: int = 0,
        nhead: int = 4,
        use_multiscale_conv: bool = False,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.embed_dim = int(embed_dim)
        self.max_pos = int(max_pos)
        self.dropout_rate = float(dropout)
        self.num_transformer_layers = int(num_transformer_layers)
        self.nhead = int(nhead)
        self.use_multiscale_conv = bool(use_multiscale_conv)

        self.tok_emb = nn.Embedding(self.vocab_size, self.embed_dim, padding_idx=0)
        self.pos_emb = nn.Embedding(self.max_pos, self.embed_dim)
        self.emb_drop = nn.Dropout(self.dropout_rate)

        self.conv_local = nn.Conv1d(
            in_channels=self.embed_dim,
            out_channels=self.embed_dim,
            kernel_size=3,
            padding=1,
        )

        if self.use_multiscale_conv:
            self.conv_k5 = nn.Conv1d(
                in_channels=self.embed_dim,
                out_channels=self.embed_dim,
                kernel_size=5,
                padding=2,
            )
            self.conv_proj = nn.Linear(self.embed_dim * 2, self.embed_dim)
        else:
            self.conv_k5 = None
            self.conv_proj = None

        if self.num_transformer_layers > 0:
            effective_nhead = self.nhead
            if self.embed_dim % effective_nhead != 0:
                for cand in [8, 4, 2, 1]:
                    if self.embed_dim % cand == 0:
                        effective_nhead = cand
                        break
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=self.embed_dim,
                nhead=effective_nhead,
                dim_feedforward=self.embed_dim * 4,
                dropout=self.dropout_rate,
                batch_first=True,
                norm_first=True,
            )
            self.transformer = nn.TransformerEncoder(
                encoder_layer,
                num_layers=self.num_transformer_layers,
                enable_nested_tensor=False,
            )
        else:
            self.transformer = None

        self.attn_score = nn.Linear(self.embed_dim, 1)

        is_v2 = self.use_multiscale_conv or (self.num_transformer_layers > 0)
        pool_in_dim = self.embed_dim * 3 if is_v2 else self.embed_dim * 2
        self.pool_proj = nn.Sequential(
            nn.Linear(pool_in_dim, self.embed_dim),
            nn.GELU(),
            nn.Dropout(self.dropout_rate),
            nn.LayerNorm(self.embed_dim),
        )
        self.seq_norm = nn.LayerNorm(self.embed_dim)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> BackboneOutput:
        seq_len = input_ids.shape[1]
        pos = (
            torch.arange(seq_len, device=input_ids.device, dtype=torch.long)
            .unsqueeze(0)
            .clamp(max=self.max_pos - 1)
        )
        h = self.emb_drop(self.tok_emb(input_ids) + self.pos_emb(pos))

        if attention_mask is not None:
            mask_f = attention_mask.unsqueeze(-1).to(h.dtype)
        else:
            mask_f = torch.ones_like(h[:, :, :1])

        h_masked = h * mask_f

        if self.use_multiscale_conv and self.conv_k5 is not None and self.conv_proj is not None:
            h_trans = h_masked.transpose(1, 2)
            h_conv3 = F.gelu(self.conv_local(h_trans).transpose(1, 2))
            h_conv5 = F.gelu(self.conv_k5(h_trans).transpose(1, 2))
            h_conv = self.conv_proj(torch.cat([h_conv3, h_conv5], dim=-1))
        else:
            h_conv = F.gelu(self.conv_local(h_masked.transpose(1, 2)).transpose(1, 2))

        h_ctx = self.seq_norm((h_masked + h_conv) * mask_f)

        if self.transformer is not None:
            if attention_mask is not None:
                src_key_padding_mask = (attention_mask == 0)
                h_ctx = self.transformer(h_ctx, src_key_padding_mask=src_key_padding_mask)
            else:
                h_ctx = self.transformer(h_ctx)
            h_ctx = h_ctx * mask_f

        denom = torch.clamp(mask_f.sum(dim=1, keepdim=True), min=1.0)
        mean_pool = h_ctx.sum(dim=1, keepdim=True) / denom

        raw_scores = self.attn_score(h_ctx)
        masked_scores = raw_scores + (1.0 - mask_f) * (-1e4)
        attn_weights = torch.softmax(masked_scores, dim=1)
        attn_pool = (h_ctx * attn_weights).sum(dim=1, keepdim=True)

        is_v2 = self.use_multiscale_conv or (self.num_transformer_layers > 0)
        if is_v2:
            masked_for_max = h_ctx + (1.0 - mask_f) * (-1e4)
            max_pool = torch.max(masked_for_max, dim=1, keepdim=True).values
            cls_summary = self.pool_proj(torch.cat([mean_pool, attn_pool, max_pool], dim=-1))
        else:
            cls_summary = self.pool_proj(torch.cat([mean_pool, attn_pool], dim=-1))

        state = torch.cat([cls_summary, h_ctx[:, 1:, :]], dim=1)
        return BackboneOutput(last_hidden_state=state)
