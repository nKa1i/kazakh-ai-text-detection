# -*- coding: utf-8 -*-
import json
import os
import sys
import numpy as np
import onnxruntime as ort
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from models.document_detector import ONNXDualStreamDetector
from models.export_onnx import export_to_onnx
from models.morpho_contrastive_detector import build_dual_stream_detector_from_config
from models.quantize_onnx import quantize_onnx_model
from models.stylometric_features import STYLOMETRIC_FEATURE_DIM


def test_v2_backbone_fusion_onnx_export_and_detector_parity(tmp_path):
    cfg = {
        "architecture": "MorphoContrastiveDetector_DualStream",
        "backbone_type": "multiscale_transformer_v2",
        "vocab_size": 256,
        "morpheme_vocab_size": 146,
        "embed_dim": 64,
        "max_seq_len": 48,
        "num_transformer_layers": 2,
        "nhead": 4,
        "use_multiscale_conv": True,
        "ling_feat_dim": STYLOMETRIC_FEATURE_DIM,
        "ling_feat_mean": [0.0] * STYLOMETRIC_FEATURE_DIM,
        "ling_feat_std": [1.0] * STYLOMETRIC_FEATURE_DIM,
        "teacher_feat_dim": 768,
        "calibrated_threshold": 0.45,
        "lambda_supcon": 0.3,
    }
    model = build_dual_stream_detector_from_config(cfg)
    model.eval()

    input_ids = torch.randint(0, 256, (2, 48), dtype=torch.long)
    attention_mask = torch.ones((2, 48), dtype=torch.long)
    morph_ids = torch.randint(0, 146, (2, 48), dtype=torch.long)
    ling_feats = torch.randn((2, STYLOMETRIC_FEATURE_DIM), dtype=torch.float32)

    out = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        morpheme_ids=morph_ids,
        ling_feats=ling_feats,
    )
    assert out["logits"].shape == (2, 2)
    assert out["teacher_pred"].shape == (2, 768)

    # Export omits teacher_pred cleanly and exposes 4 inputs
    onnx_path = tmp_path / "v2_model.onnx"
    export_to_onnx(model, str(onnx_path), seq_len=48, opset_version=18, include_ling_feats=True)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_names = [i.name for i in sess.get_inputs()]
    assert in_names == ["input_ids", "attention_mask", "morph_ids", "ling_feats"]

    pt_prob = float(torch.softmax(out["logits"], dim=-1)[0, 1].item())
    ort_out = sess.run(
        ["ai_probability"],
        {
            "input_ids": input_ids[:1].numpy(),
            "attention_mask": attention_mask[:1].numpy(),
            "morph_ids": morph_ids[:1].numpy(),
            "ling_feats": ling_feats[:1].numpy(),
        },
    )
    assert abs(float(ort_out[0][0, 0]) - pt_prob) < 1e-4

    # Check ONNXDualStreamDetector loads ling_feat stats and runs cleanly
    (tmp_path / "model_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    det = ONNXDualStreamDetector(model_path=str(onnx_path))
    assert det.is_onnx_active is True
    assert det.ling_feat_dim == STYLOMETRIC_FEATURE_DIM
    res = det.predict_document("Қазақ тіліндегі тексеру мәтіні.")
    assert det._last_inference_backend == "onnx"
    assert det._last_inference_error is None
    assert 0.0 <= res.document_ai_probability <= 1.0


def test_v2_quantization_and_fst_hot_reload(tmp_path):
    from src.auto_fst.overlay import DynamicFSTOverlay

    torch.manual_seed(42)
    cfg = {
        "architecture": "MorphoContrastiveDetector_DualStream",
        "backbone_type": "multiscale_transformer_v2",
        "vocab_size": 256,
        "morpheme_vocab_size": 146,
        "embed_dim": 64,
        "max_seq_len": 48,
        "num_transformer_layers": 1,
        "nhead": 4,
        "use_multiscale_conv": True,
        "ling_feat_dim": STYLOMETRIC_FEATURE_DIM,
        "ling_feat_mean": [0.0] * STYLOMETRIC_FEATURE_DIM,
        "ling_feat_std": [1.0] * STYLOMETRIC_FEATURE_DIM,
        "calibrated_threshold": 0.5,
    }
    model = build_dual_stream_detector_from_config(cfg)
    model.eval()

    onnx_path = tmp_path / "v2_quant_test.onnx"
    export_to_onnx(model, str(onnx_path), seq_len=48, opset_version=18, include_ling_feats=True)

    quant_path = tmp_path / "v2_quant_test_quantized.onnx"
    quantize_onnx_model(str(onnx_path), str(quant_path))
    assert os.path.isfile(str(quant_path))

    (tmp_path / "model_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    det = ONNXDualStreamDetector(model_path=str(quant_path))
    assert det.is_onnx_active is True

    # Real DynamicFSTOverlay hot-reload test
    sample_text = "Достармен кринжден шаршадық, нағыз вайбтадық."

    ov_before = DynamicFSTOverlay(auto_load_discovered=False)
    det.morpheme_tokenizer.fst = ov_before
    res_before = det.predict_document(sample_text)
    assert 0.0 <= res_before.document_ai_probability <= 1.0

    ov_after = DynamicFSTOverlay(auto_load_discovered=False)
    ov_after.register_root("кринж", {"harmony": "hard", "coda": "voiced", "origin": "threads_sentinel"})
    ov_after.register_root("вайб", {"harmony": "hard", "coda": "voiced", "origin": "threads_sentinel"})
    det.morpheme_tokenizer.fst = ov_after
    res_after = det.predict_document(sample_text)
    assert 0.0 <= res_after.document_ai_probability <= 1.0

    diff = abs(res_after.document_ai_probability - res_before.document_ai_probability)
    assert diff > 1e-6


def test_v2_gate_override_stream1_isolation():
    torch.manual_seed(42)
    cfg = {
        "architecture": "MorphoContrastiveDetector_DualStream",
        "backbone_type": "multiscale_transformer_v2",
        "vocab_size": 128,
        "morpheme_vocab_size": 64,
        "embed_dim": 32,
        "max_seq_len": 24,
        "num_transformer_layers": 1,
        "nhead": 2,
        "use_multiscale_conv": True,
        "ling_feat_dim": STYLOMETRIC_FEATURE_DIM,
    }
    model = build_dual_stream_detector_from_config(cfg)
    model.eval()

    input_ids = torch.randint(0, 128, (2, 24), dtype=torch.long)
    attention_mask = torch.ones((2, 24), dtype=torch.long)

    morph_ids_1 = torch.randint(0, 64, (2, 24), dtype=torch.long)
    ling_feats_1 = torch.randn((2, STYLOMETRIC_FEATURE_DIM), dtype=torch.float32)

    morph_ids_2 = torch.randint(0, 64, (2, 24), dtype=torch.long)
    ling_feats_2 = torch.randn((2, STYLOMETRIC_FEATURE_DIM), dtype=torch.float32)

    out1 = model(input_ids, attention_mask, morph_ids_1, ling_feats=ling_feats_1)
    out2 = model(input_ids, attention_mask, morph_ids_2, ling_feats=ling_feats_2)

    # 1. Assert h_sem invariance when input_ids and attention_mask match while morph_ids and ling_feats differ
    assert "h_sem" in out1 and "h_sem" in out2
    assert torch.allclose(out1["h_sem"], out2["h_sem"])

    # 2. Normal forward outputs differ because morph_ids and ling_feats differ
    assert not torch.allclose(out1["h_fused"], out2["h_fused"])
    assert not torch.allclose(out1["logits"], out2["logits"])

    # 3. Replacing h_fused with forced Gate=1.0 (h_sem passed through model.classifier) gives identical
    # probabilities regardless of morph_ids / ling_feats
    gate_override_logits_1 = model.classifier(out1["h_sem"])
    gate_override_logits_2 = model.classifier(out2["h_sem"])
    assert torch.allclose(gate_override_logits_1, gate_override_logits_2)
    prob1 = float(torch.softmax(gate_override_logits_1, dim=-1)[0, 1].item())
    prob2 = float(torch.softmax(gate_override_logits_2, dim=-1)[0, 1].item())
    assert abs(prob1 - prob2) < 1e-6


def test_backward_compatibility_v1_three_input_onnx(tmp_path):
    cfg = {
        "architecture": "MorphoContrastiveDetector_DualStream",
        "vocab_size": 128,
        "morpheme_vocab_size": 64,
        "embed_dim": 32,
        "max_seq_len": 24,
        "num_transformer_layers": 0,
        "use_multiscale_conv": False,
        "ling_feat_dim": 0,
    }
    model = build_dual_stream_detector_from_config(cfg, include_teacher_head=False)
    model.eval()
    assert model.ling_feat_dim == 0
    assert model.teacher_proj is None

    onnx_path = tmp_path / "v1_compat.onnx"
    export_to_onnx(model, str(onnx_path), seq_len=24, opset_version=18)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_names = [i.name for i in sess.get_inputs()]
    assert in_names == ["input_ids", "attention_mask", "morph_ids"]

    (tmp_path / "model_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    det = ONNXDualStreamDetector(model_path=str(onnx_path))
    assert det.is_onnx_active is True
    res = det.predict_document("Бұл көне нұсқаны тексеру.")
    assert det._last_inference_backend == "onnx"
    assert 0.0 <= res.document_ai_probability <= 1.0
