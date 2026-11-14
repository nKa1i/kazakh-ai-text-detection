# -*- coding: utf-8 -*-
import os
import sys
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.models.dual_stream_trainer import (
    compute_inverse_sqrt_genre_weights,
    evaluate_detector_on_split,
    stratified_train_val_split,
    train_dual_stream_detector,
)
from tests.test_teacher_cache import _mock_embed_fn
from src.models.teacher_cache import build_oof_teacher_cache


def test_v2_composite_trainer_uses_oof_logits_feature_alignment_and_genre_weights():
    records = []
    for i in range(18):
        records.append({"id": f"n_h_{i}", "text": f"Кеше ауылда жақсы күн болды {i}.", "label": 0, "domain": "news"})
        records.append({"id": f"n_a_{i}", "text": f"Бұл мәтін жасанды түрде жасалды {i}.", "label": 1, "domain": "news"})
    for i in range(6):
        records.append({"id": f"s_h_{i}", "text": f"Достар кеше кездесіп сөйлестік {i}.", "label": 0, "domain": "social_casual"})
        records.append({"id": f"s_a_{i}", "text": f"Заманауи жасанды жүйе қорытындысы {i}.", "label": 1, "domain": "social_casual"})

    tr, va = stratified_train_val_split(records, val_ratio=0.20, seed=42)
    weights = compute_inverse_sqrt_genre_weights(tr)
    w_news = [w for r, w in zip(tr, weights) if r["domain"] == "news"]
    w_soc = [w for r, w in zip(tr, weights) if r["domain"] == "social_casual"]
    assert np.mean(w_soc) > np.mean(w_news)

    tcache_bundle = build_oof_teacher_cache(tr, va, embed_fn=_mock_embed_fn, n_splits=3, seed=42)
    teacher_cache = {
        "id_to_feature": {rid: tcache_bundle["train_features"][i] for i, rid in enumerate(tcache_bundle["train_ids"])},
        "id_to_oof_logit": {rid: tcache_bundle["train_oof_logits"][i] for i, rid in enumerate(tcache_bundle["train_ids"])},
        "teacher_dim": 768,
    }

    bundle = train_dual_stream_detector(
        train_records=tr,
        val_records=va,
        vocab_size=256,
        embed_dim=64,
        epochs=4,
        batch_size=16,
        lr=3e-3,
        lambda_supcon=0.2,
        max_seq_len=64,
        seed=42,
        tokenizer_mode="subword_compact",
        num_transformer_layers=1,
        nhead=4,
        use_multiscale_conv=True,
        use_stylometric_features=True,
        use_genre_balance=True,
        token_dropout_prob=0.1,
        teacher_cache=teacher_cache,
        alpha_kd=0.35,
        temperature_kd=2.0,
        lambda_feat=0.25,
    )
    assert bundle["model"].ling_feat_dim == 24
    assert bundle["model"].teacher_proj is not None
    assert "ling_feat_mean" in bundle["model_config_fields"]
    ev = evaluate_detector_on_split(
        model=bundle["model"],
        tokenizer=bundle["tokenizer"],
        morpheme_tokenizer=bundle["morpheme_tokenizer"],
        records=va,
        threshold=bundle["calibrated_threshold"],
        max_seq_len=64,
        ling_feat_mean=bundle["model_config_fields"].get("ling_feat_mean"),
        ling_feat_std=bundle["model_config_fields"].get("ling_feat_std"),
    )
    assert 0.0 <= ev["roc_auc"] <= 1.0
    assert "macro_f1" in ev


def test_gate_override_wrapper_accepts_ling_feats_and_isolates_h_sem():
    import torch
    from models.morpho_contrastive_detector import build_dual_stream_detector_from_config
    from scripts.train_and_export_dual_stream_onnx import GateOverrideWrapper

    cfg = {
        "architecture": "MorphoContrastiveDetector_DualStream",
        "backbone_type": "multiscale_transformer_v2",
        "vocab_size": 128,
        "morpheme_vocab_size": 64,
        "embed_dim": 64,
        "max_seq_len": 32,
        "num_transformer_layers": 1,
        "nhead": 4,
        "use_multiscale_conv": True,
        "ling_feat_dim": 24,
    }
    base_model = build_dual_stream_detector_from_config(cfg, include_teacher_head=False)
    base_model.eval()

    wrapper = GateOverrideWrapper(base_model, fixed_gate=1.0)
    wrapper.eval()

    input_ids = torch.randint(4, 128, (2, 32), dtype=torch.long)
    attention_mask = torch.ones((2, 32), dtype=torch.long)
    morph_1 = torch.randint(0, 64, (2, 32), dtype=torch.long)
    ling_1 = torch.randn((2, 24), dtype=torch.float32)

    morph_2 = torch.randint(0, 64, (2, 32), dtype=torch.long)
    ling_2 = torch.randn((2, 24), dtype=torch.float32)

    with torch.no_grad():
        out1 = wrapper(input_ids, attention_mask, morph_1, ling_feats=ling_1)
        out2 = wrapper(input_ids, attention_mask, morph_2, ling_feats=ling_2)

    assert torch.allclose(out1["h_sem"], out2["h_sem"])
    assert torch.allclose(out1["h_fused"], out2["h_fused"])
    assert torch.allclose(out1["logits"], out2["logits"])
    assert torch.allclose(out1["proj"], out2["proj"])


def test_check_promotion_criteria_evaluates_exact_sp3_thresholds():
    from scripts.train_and_export_dual_stream_onnx import check_promotion_criteria

    # Failing candidate (below test accuracy and cross-domain roc-auc)
    failing_metrics = {
        "test_acc": 0.8350,
        "cd_roc_auc": 0.8750,
        "news_cd_auc": 0.7700,
        "official_legal_cd_auc": 0.7800,
        "mae_prob_pt_vs_fp32": 5e-5,
        "mae_prob_pt_vs_int8": 0.03,
        "int8_p50_ms": 18.0,
        "int8_size_mb": 12.0,
        "gate_std": 0.02,
        "fst_overlay_shift": 1e-4,
    }
    passed, checks = check_promotion_criteria(failing_metrics)
    assert passed is False
    assert checks["test_acc_beats_baseline"]["passed"] is False
    assert checks["cd_roc_auc_beats_baseline"]["passed"] is False

    # Passing candidate (exceeds all SP3 thresholds)
    passing_metrics = {
        "test_acc": 0.8520,
        "cd_roc_auc": 0.8910,
        "news_cd_auc": 0.7950,
        "official_legal_cd_auc": 0.8050,
        "mae_prob_pt_vs_fp32": 5e-5,
        "mae_prob_pt_vs_int8": 0.025,
        "int8_p50_ms": 19.5,
        "int8_size_mb": 13.2,
        "gate_std": 0.015,
        "fst_overlay_shift": 5e-4,
    }
    passed_ok, checks_ok = check_promotion_criteria(passing_metrics)
    assert passed_ok is True
    assert all(c["passed"] for c in checks_ok.values())


def test_cli_arg_parsing_for_v2_upgrade_and_val_sweep():
    from scripts.train_and_export_dual_stream_onnx import parse_args

    args_sweep = parse_args(["--val-sweep", "--seed", "123", "--epochs", "2"])
    assert args_sweep.val_sweep is True
    assert args_sweep.seed == 123
    assert args_sweep.epochs == 2

    args_v2 = parse_args([
        "--v2-upgrade",
        "--promote-if-beats-baseline",
        "--teacher-cache", "data/teacher_cache_v2.npz",
        "--embed-dim", "64",
        "--max-seq-len", "64",
        "--lr", "2e-3",
        "--alpha-kd", "0.5",
        "--lambda-feat", "0.3",
        "--tokenizer-mode", "subword_compact",
    ])
    assert args_v2.v2_upgrade is True
    assert args_v2.promote_if_beats_baseline is True
    assert args_v2.teacher_cache == "data/teacher_cache_v2.npz"
    assert args_v2.embed_dim == 64
    assert args_v2.max_seq_len == 64
    assert args_v2.lr == 2e-3
    assert args_v2.alpha_kd == 0.5
    assert args_v2.lambda_feat == 0.3
    assert args_v2.tokenizer_mode == "subword_compact"


def test_val_sweep_evaluates_strictly_on_val_sub_with_zero_held_out_leakage(tmp_path):
    from scripts.train_and_export_dual_stream_onnx import run_val_sweep

    mock_candidate = [{
        "name": "cand_test_tiny",
        "embed_dim": 32,
        "num_transformer_layers": 1,
        "use_multiscale_conv": True,
        "use_stylometric_features": False,
        "use_genre_balance": False,
        "tokenizer_mode": "subword_compact",
        "epochs": 1,
        "batch_size": 64,
        "lr": 5e-3,
        "max_seq_len": 32,
    }]
    out_json = str(tmp_path / "val_sweep.json")
    res = run_val_sweep(
        root_dir=REPO_ROOT,
        seed=42,
        candidates=mock_candidate,
        output_json_path=out_json,
        epochs=1,
        sweep_dir=str(tmp_path / "scratch_sweep"),
    )
    assert res["val_sample_count"] == 160
    assert res["held_out_inspection_count"] == 0
    assert len(res["results"]) == 1
    assert "val_roc_auc" in res["results"][0]
    assert "int8_size_mb" in res["results"][0]
    assert "int8_p50_ms" in res["results"][0]
    assert os.path.isfile(out_json)


def test_measure_live_fst_overlay_shift_on_int8_model(tmp_path):
    import json
    from scripts.train_and_export_dual_stream_onnx import _measure_live_fst_overlay_shift
    from models.morpho_contrastive_detector import build_dual_stream_detector_from_config
    from models.export_onnx import export_to_onnx
    from models.quantize_onnx import quantize_onnx_model

    cfg = {
        "architecture": "MorphoContrastiveDetector_DualStream",
        "embed_dim": 32,
        "max_seq_len": 32,
        "vocab_size": 256,
        "morpheme_vocab_size": 128,
        "num_classes": 2,
        "backbone_type": "multiscale_transformer_v2",
        "num_transformer_layers": 1,
        "nhead": 4,
        "use_multiscale_conv": True,
        "ling_feat_dim": 24,
        "ling_feat_mean": [0.0] * 24,
        "ling_feat_std": [1.0] * 24,
    }
    model = build_dual_stream_detector_from_config(cfg, include_teacher_head=False)
    fp32_path = str(tmp_path / "model.onnx")
    int8_path = str(tmp_path / "model_quantized.onnx")
    cfg_path = str(tmp_path / "model_config.json")
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f)

    export_to_onnx(model, fp32_path, seq_len=32, opset_version=18, include_ling_feats=True)
    quantize_onnx_model(fp32_path, int8_path)

    shift = _measure_live_fst_overlay_shift(int8_path)
    assert isinstance(shift, float)
    assert shift > 1e-6

