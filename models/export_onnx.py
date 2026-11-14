# -*- coding: utf-8 -*-
"""
models/export_onnx.py: Unified dual-stream ONNX export wrapper and exporter for MorphoContrastiveDetector.
"""

from __future__ import annotations

import os
from typing import Optional, Tuple

import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F


class UnifiedDualStreamExportWrapper(nn.Module):
    """
    Unified PyTorch export wrapper encapsulating MorphoContrastiveDetector for ONNX tracing.

    Accepts:
        input_ids (Tensor[B, L_text], long)
        attention_mask (Tensor[B, L_text], long)
        morph_ids (Tensor[B, L_morph], long)
        ling_feats (Tensor[B, ling_feat_dim], float32, optional)

    Outputs:
        ai_probability (Tensor[B, 1], float32 in [0, 1])
        gate_weight (Tensor[B, 1], float32 in [0, 1])
    """

    def __init__(self, detector: nn.Module, include_ling_feats: Optional[bool] = None):
        super().__init__()
        self.detector = detector
        if include_ling_feats is None:
            self.include_ling_feats = getattr(detector, "ling_feat_dim", 0) > 0
        else:
            self.include_ling_feats = bool(include_ling_feats)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        morph_ids: torch.Tensor,
        ling_feats: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.include_ling_feats:
            out = self.detector(
                input_ids=input_ids,
                attention_mask=attention_mask,
                morpheme_ids=morph_ids,
                ling_feats=ling_feats,
            )
        else:
            out = self.detector(
                input_ids=input_ids,
                attention_mask=attention_mask,
                morpheme_ids=morph_ids,
            )
        logits = out["logits"]
        probs = F.softmax(logits, dim=-1)
        ai_probability = probs[:, 1:2]

        gate = out["gate"]
        gate_weight = torch.mean(gate, dim=-1, keepdim=True)
        return ai_probability, gate_weight


def export_to_onnx(
    model: nn.Module,
    output_path: str,
    seq_len: int = 256,
    opset_version: int = 18,
    device: str = "cpu",
    dynamo: bool = False,
    include_ling_feats: Optional[bool] = None,
) -> str:
    """
    Exports a MorphoContrastiveDetector instance to a single unified ONNX graph.

    Args:
        model: Trained or initialized MorphoContrastiveDetector instance.
        output_path: Destination path for the .onnx model file.
        seq_len: Default sequence length for dummy trace inputs.
        opset_version: ONNX operator set version (default 18).
        device: Device to place dummy tensors on ('cpu').
        dynamo: Whether to use Dynamo exporter (default False for stable dynamic shapes).
        include_ling_feats: Whether to include 4th input 'ling_feats' (auto-detected if None).

    Returns:
        Absolute path to the exported ONNX model.
    """
    if include_ling_feats is None:
        include_ling_feats = getattr(model, "ling_feat_dim", 0) > 0
    else:
        include_ling_feats = bool(include_ling_feats)

    wrapper = UnifiedDualStreamExportWrapper(model, include_ling_feats=include_ling_feats)
    wrapper.eval()
    wrapper.to(device)

    dummy_input_ids = torch.zeros((1, seq_len), dtype=torch.long, device=device)
    dummy_attention_mask = torch.ones((1, seq_len), dtype=torch.long, device=device)
    dummy_morph_ids = torch.zeros((1, seq_len), dtype=torch.long, device=device)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    if include_ling_feats:
        ling_feat_dim = getattr(model, "ling_feat_dim", 0)
        if ling_feat_dim <= 0:
            ling_feat_dim = 24
        dummy_ling = torch.zeros((1, ling_feat_dim), dtype=torch.float32, device=device)
        dummy_inputs = (dummy_input_ids, dummy_attention_mask, dummy_morph_ids, dummy_ling)
        input_names = ["input_ids", "attention_mask", "morph_ids", "ling_feats"]
        dynamic_axes = {
            "input_ids": {0: "batch_size", 1: "seq_len"},
            "attention_mask": {0: "batch_size", 1: "seq_len"},
            "morph_ids": {0: "batch_size", 1: "seq_len"},
            "ling_feats": {0: "batch_size"},
            "ai_probability": {0: "batch_size"},
            "gate_weight": {0: "batch_size"},
        }
    else:
        dummy_inputs = (dummy_input_ids, dummy_attention_mask, dummy_morph_ids)
        input_names = ["input_ids", "attention_mask", "morph_ids"]
        dynamic_axes = {
            "input_ids": {0: "batch_size", 1: "seq_len"},
            "attention_mask": {0: "batch_size", 1: "seq_len"},
            "morph_ids": {0: "batch_size", 1: "seq_len"},
            "ai_probability": {0: "batch_size"},
            "gate_weight": {0: "batch_size"},
        }

    export_kwargs = {
        "export_params": True,
        "opset_version": opset_version,
        "do_constant_folding": True,
        "input_names": input_names,
        "output_names": ["ai_probability", "gate_weight"],
        "dynamic_axes": dynamic_axes,
    }
    if dynamo is not None:
        export_kwargs["dynamo"] = dynamo

    torch.onnx.export(
        wrapper,
        dummy_inputs,
        output_path,
        **export_kwargs,
    )

    # Validate exported ONNX model
    onnx_model = onnx.load(output_path)
    onnx.checker.check_model(onnx_model)

    return os.path.abspath(output_path)
