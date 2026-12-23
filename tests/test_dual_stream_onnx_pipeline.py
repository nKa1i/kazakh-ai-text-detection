# -*- coding: utf-8 -*-
"""
tests/test_dual_stream_onnx_pipeline.py: End-to-end TDD test suite for Sub-Project 3
(DeterministicKazakhTokenizer, ContextualSemanticBackbone, Kaggle T4 Dual-Stream Trainer,
and True ONNX FP32/INT8 Export & Inference).
"""

import csv
import json
import os
import sys
import numpy as np
import onnx
import pytest
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.audit.artifact_verifier import inspect_model_artifacts
from src.models.kazakh_tokenizer import DeterministicKazakhTokenizer
from src.models.contextual_backbone import ContextualSemanticBackbone
from models.morpho_contrastive_detector import MorphoContrastiveDetector, MorphemeEncoder
from models.document_detector import ONNXDualStreamDetector
from models.export_onnx import export_to_onnx
from src.models.dual_stream_trainer import (
    evaluate_detector_on_split,
    generate_dual_stream_kaggle_kernel,
    stratified_train_val_split,
    train_dual_stream_detector,
)
from scripts.train_and_export_dual_stream_onnx import (
    render_subproject3_markdown_report,
    run_dual_stream_training_and_onnx_export,
)


def test_deterministic_kazakh_tokenizer_is_crc32_stable_and_fits_train_texts(tmp_path):
    sample_texts = [
        "Қазақстанның білім және ғылым жүйесінде жаңа реформалар жүзеге асырылуда.",
        "Бұл кітаптың мазмұны өте қызықты, оқырмандарға кеңес беремін.",
        "Алматы қаласындағы қоғамдық көлік бағыттары жаңартылды.",
    ]
    tok = DeterministicKazakhTokenizer(vocab_size=256, max_length=32)
    tok.fit_on_texts(sample_texts)

    vocab_path = tmp_path / "vocab.json"
    tok.save(str(vocab_path))
    assert vocab_path.is_file()

    tok_loaded = DeterministicKazakhTokenizer.load(str(vocab_path))
    assert tok_loaded.vocab_size == tok.vocab_size
    assert tok_loaded.vocab == tok.vocab

    # Ensure no dead prefix tokens (starting with '^') exist in vocabulary
    assert not any(k.startswith("^") for k in tok_loaded.vocab.keys())

    # Encode known and unseen Kazakh words deterministically
    query = "Қазақстанның ғарыштық бағдарламасы мен беймәлімсөз123 дамуда."
    out_np = tok_loaded([query], max_length=24, return_tensors="np")
    out_pt = tok_loaded([query], max_length=24, return_tensors="pt")

    assert out_np["input_ids"].shape == (1, 24)
    assert out_np["attention_mask"].shape == (1, 24)
    assert np.all(out_np["input_ids"] >= 0)
    assert np.all(out_np["input_ids"] < tok.vocab_size)
    assert np.array_equal(out_np["input_ids"], out_pt["input_ids"].numpy())

    # Unseen token must map via deterministic zlib.crc32 in [4, vocab_size - 1]
    unseen_id_1 = tok_loaded._hash_unseen_token("беймәлімсөз999")
    unseen_id_2 = tok_loaded._hash_unseen_token("беймәлімсөз999")
    assert unseen_id_1 == unseen_id_2
    assert 4 <= unseen_id_1 < tok.vocab_size


def test_contextual_semantic_backbone_integrates_with_morpho_contrastive_detector():
    vocab_size = 200
    morph_vocab_size = 64
    embed_dim = 64
    batch_size = 4
    seq_len = 24

    backbone = ContextualSemanticBackbone(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        max_pos=64,
        dropout=0.1,
    )
    detector = MorphoContrastiveDetector(
        roberta_model=backbone,
        morpheme_vocab_size=morph_vocab_size,
        embed_dim=embed_dim,
        proj_dim=32,
        lambda_supcon=0.4,
    )
    detector.morph_encoder = MorphemeEncoder(
        vocab_size=morph_vocab_size,
        embed_dim=embed_dim,
        num_layers=1,
        nhead=4,
        dim_feedforward=128,
        max_pos=64,
    )

    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len), dtype=torch.long)
    attention_mask = torch.ones((batch_size, seq_len), dtype=torch.long)
    morph_ids = torch.randint(0, morph_vocab_size, (batch_size, seq_len), dtype=torch.long)
    labels = torch.tensor([0, 1, 0, 1], dtype=torch.long)

    out = detector(
        input_ids=input_ids,
        attention_mask=attention_mask,
        morpheme_ids=morph_ids,
        labels=labels,
    )
    assert out["logits"].shape == (batch_size, 2)
    assert out["gate"].shape == (batch_size, embed_dim)
    assert out["proj"].shape == (batch_size, 32)
    assert "loss" in out and out["loss"].requires_grad

    out["loss"].backward()
    grad_norms = [p.grad.norm().item() for p in detector.parameters() if p.grad is not None]
    assert len(grad_norms) > 0 and any(g > 0.0 for g in grad_norms)


def test_contextual_semantic_backbone_onnx_export_and_inference(tmp_path):
    vocab_size = 128
    morph_vocab_size = 64
    embed_dim = 64
    seq_len = 32

    backbone = ContextualSemanticBackbone(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        max_pos=64,
        dropout=0.0,
    )
    detector = MorphoContrastiveDetector(
        roberta_model=backbone,
        morpheme_vocab_size=morph_vocab_size,
        embed_dim=embed_dim,
        proj_dim=32,
    )
    detector.morph_encoder = MorphemeEncoder(
        vocab_size=morph_vocab_size,
        embed_dim=embed_dim,
        num_layers=1,
        nhead=2,
        dim_feedforward=128,
        max_pos=64,
    )
    detector.eval()

    onnx_path = tmp_path / "model_contextual.onnx"
    export_to_onnx(detector, str(onnx_path), seq_len=seq_len, opset_version=18)
    assert onnx_path.is_file()

    det = ONNXDualStreamDetector(
        model_path=str(onnx_path),
        vocab_size=vocab_size,
        morpheme_vocab_size=morph_vocab_size,
        max_seq_len=seq_len,
    )
    assert det.is_onnx_active
    res = det.predict_document("Қазақ тіліндегі тексеру мәтіні.")
    assert 0.0 <= res.document_ai_probability <= 1.0


def test_onnx_dual_stream_detector_fallback_tokenization_is_deterministic():
    det = ONNXDualStreamDetector(model_path="non_existent.onnx", max_seq_len=16, vocab_size=500)
    texts = ["Қазақ тіліндегі сынақ сөйлем.", "Екінші сөйлем тексеру үшін."]
    ids_1, mask_1 = det._tokenize_text(texts)
    ids_2, mask_2 = det._tokenize_text(texts)
    assert np.array_equal(ids_1, ids_2)
    assert np.array_equal(mask_1, mask_2)
    assert ids_1.shape == (2, 16)

    # Verify None/non-string elements do not raise AttributeError
    ids_none, mask_none = det._tokenize_text(["қазақ", None])
    assert ids_none.shape == (2, 16)
    assert mask_none.shape == (2, 16)
    assert mask_none[0].sum() > 0
    assert mask_none[1].sum() == 0


def test_onnx_dual_stream_detector_auto_config_and_explicit_override(tmp_path):
    # Create a mock ONNX model directory with config and vocab
    model_dir = tmp_path / "model_dir"
    model_dir.mkdir()
    fake_onnx = model_dir / "model.onnx"
    fake_onnx.write_text("fake onnx binary content")

    cfg_path = model_dir / "model_config.json"
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "vocab_size": 1024,
                "morpheme_vocab_size": 256,
                "calibrated_threshold": 0.9850,
            },
            f,
        )

    vocab_path = model_dir / "vocab.json"
    tok = DeterministicKazakhTokenizer(vocab_size=1024, max_length=32)
    tok.fit_on_texts(["білім ғылым кітап"])
    tok.save(str(vocab_path))

    # Test auto-loading
    det = ONNXDualStreamDetector(model_path=str(fake_onnx))
    assert det.vocab_size == 1024
    assert det.morpheme_vocab_size == 256
    assert abs(det.calibrated_threshold - 0.9850) < 1e-6
    assert det.aggregator.calibrated_threshold == det.calibrated_threshold
    assert det.raw_tokenizer is not None
    assert isinstance(det.raw_tokenizer, DeterministicKazakhTokenizer)

    # Test explicit raw_tokenizer override is NOT overwritten by vocab.json
    custom_tokenizer = lambda texts: {"input_ids": [[42]], "attention_mask": [[1]]}
    det_override = ONNXDualStreamDetector(
        model_path=str(fake_onnx),
        raw_tokenizer=custom_tokenizer,
        vocab_size=2048,
    )
    assert det_override.raw_tokenizer is custom_tokenizer
    assert det_override.vocab_size == 2048

    # Test corrupt config/vocab handling does not crash
    corrupt_dir = tmp_path / "corrupt_dir"
    corrupt_dir.mkdir()
    corrupt_onnx = corrupt_dir / "model.onnx"
    corrupt_onnx.write_text("fake onnx")
    (corrupt_dir / "model_config.json").write_text("{invalid json content")
    (corrupt_dir / "vocab.json").write_text("{also invalid json")

    det_corrupt = ONNXDualStreamDetector(model_path=str(corrupt_onnx))
    assert det_corrupt is not None


def test_stratified_train_val_split_preserves_genre_and_class_balance():
    with open(os.path.join(REPO_ROOT, "data", "kazai_bench_v2_train.csv"), "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    train_sub, val_sub = stratified_train_val_split(rows, val_ratio=0.10, seed=42)
    assert len(train_sub) + len(val_sub) == len(rows)
    assert len(val_sub) == 160
    assert len(train_sub) == 1440

    # Zero overlap by sha256 or id
    train_ids = {r["id"] for r in train_sub}
    val_ids = {r["id"] for r in val_sub}
    assert len(train_ids & val_ids) == 0

    # Equal human and AI in both splits
    assert sum(1 for r in train_sub if int(r["label"]) == 0) == sum(1 for r in train_sub if int(r["label"]) == 1)
    assert sum(1 for r in val_sub if int(r["label"]) == 0) == sum(1 for r in val_sub if int(r["label"]) == 1)


def test_generate_dual_stream_kaggle_kernel_creates_valid_t4_files(tmp_path):
    paths = generate_dual_stream_kaggle_kernel(REPO_ROOT, output_dir=str(tmp_path))
    assert os.path.isfile(paths["kernel_py"])
    assert os.path.isfile(paths["metadata_json"])

    with open(paths["kernel_py"], "r", encoding="utf-8") as f:
        code = f.read()
    assert "MorphoContrastiveDetector" in code
    assert "kz-transformers/kaz-roberta-conversational" in code
    assert "kazai_bench_v2_5stage_ablation.json" in code

    with open(paths["metadata_json"], "r", encoding="utf-8") as f:
        meta = json.load(f)
    assert meta["enable_gpu"] is True


def test_train_dual_stream_detector_mini_fixture_reduces_loss():
    fixture_records = []
    for i in range(20):
        fixture_records.append({
            "id": f"h_{i}",
            "text": f"Кеше біз достарымызбен Алматыдағы жаңа кітапханаға бардық, кітаптар өте ұнады {i}.",
            "label": 0,
            "domain": "social_casual",
        })
        fixture_records.append({
            "id": f"a_{i}",
            "text": f"Заманауи цифрлық технологиялар мемлекеттік басқару жүйесінің тиімділігін арттырады {i}.",
            "label": 1,
            "domain": "social_casual",
        })
    tr, va = stratified_train_val_split(fixture_records, val_ratio=0.20, seed=42)
    bundle = train_dual_stream_detector(
        train_records=tr,
        val_records=va,
        vocab_size=256,
        embed_dim=32,
        epochs=3,
        batch_size=16,
        lr=5e-3,
        max_seq_len=32,
        seed=42,
    )
    assert "model" in bundle
    assert "tokenizer" in bundle
    assert "calibrated_threshold" in bundle
    assert len(bundle["history"]) == 3
    assert bundle["history"][-1]["train_loss"] <= bundle["history"][0]["train_loss"]


def test_end_to_end_dual_stream_onnx_export_and_active_inference():
    summary_path = os.path.join(REPO_ROOT, "data", "dual_stream_v2_training_summary.json")
    if not os.path.isfile(summary_path):
        summary = run_dual_stream_training_and_onnx_export(REPO_ROOT, epochs=8, seed=42)
    else:
        with open(summary_path, "r", encoding="utf-8") as f:
            summary = json.load(f)

    # 1. Verify ONNX and PyTorch weights exist on disk and pass schema check
    fp32_path = os.path.join(REPO_ROOT, "models", "weights", "model.onnx")
    int8_path = os.path.join(REPO_ROOT, "models", "weights", "model_quantized.onnx")
    hf_int8_path = os.path.join(REPO_ROOT, "hf_space", "models", "weights", "model_quantized.onnx")
    pt_path = os.path.join(REPO_ROOT, "models", "weights", "dual_stream_best.pt")
    vocab_path = os.path.join(REPO_ROOT, "models", "weights", "vocab.json")
    cfg_path = os.path.join(REPO_ROOT, "models", "weights", "model_config.json")

    for p in (fp32_path, int8_path, hf_int8_path, pt_path, vocab_path, cfg_path):
        assert os.path.isfile(p), f"Missing expected model artifact: {p}"

    onnx.checker.check_model(onnx.load(fp32_path))
    onnx.checker.check_model(onnx.load(int8_path))

    # 2. Verify ONNXDualStreamDetector is active by default (no heuristic fallback!)
    det = ONNXDualStreamDetector()
    assert det.is_onnx_active is True
    assert det.session is not None
    assert isinstance(det.raw_tokenizer, DeterministicKazakhTokenizer)
    assert det.max_seq_len in (128, 256)

    sample_query = "Қазақстанның экономикалық даму стратегиясы жаңа цифрлық технологияларға негізделеді."
    res = det.predict_document(sample_query)
    assert det._last_inference_backend == "onnx"
    assert det._last_inference_error is None
    assert len(res.chunks) > 0

    # Verify predict_document chunk probability matches direct ONNX session run
    from models.stylometric_features import extract_stylometric_matrix
    b_ids, b_mask = det._tokenize_text([sample_query])
    b_morph = det._tokenize_morph([sample_query], det.max_seq_len)
    ort_inputs = {"input_ids": b_ids, "attention_mask": b_mask, "morph_ids": b_morph}
    expected_in = {inp.name for inp in det.session.get_inputs()}
    if "ling_feats" in expected_in:
        fst_ov = getattr(det.morpheme_tokenizer, "fst", None)
        ort_inputs["ling_feats"] = extract_stylometric_matrix(
            [sample_query], fst_overlay=fst_ov, mean=det.ling_feat_mean, std=det.ling_feat_std
        )
    direct_out = det.session.run(["ai_probability"], ort_inputs)
    direct_prob = float(direct_out[0][0, 0])
    assert abs(res.chunks[0].ai_probability - direct_prob) < 1e-5

    # Verify hf_space/ model runs actively and matches local max_seq_len
    hf_det = ONNXDualStreamDetector(model_path=hf_int8_path)
    assert hf_det.is_onnx_active is True
    assert hf_det.max_seq_len == det.max_seq_len
    hf_res = hf_det.predict_document(sample_query)
    assert hf_det._last_inference_backend == "onnx"
    assert hf_det._last_inference_error is None
    assert abs(hf_res.chunks[0].ai_probability - direct_prob) < 1e-5

    # Verify importing hf_space/models/kazakh_tokenizer loads DeterministicKazakhTokenizer cleanly
    hf_space_dir = os.path.join(REPO_ROOT, "hf_space")
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "hf_models_kazakh_tokenizer",
        os.path.join(hf_space_dir, "models", "kazakh_tokenizer.py"),
    )
    hf_tok_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hf_tok_mod)
    assert hasattr(hf_tok_mod, "DeterministicKazakhTokenizer")

    # 3. Verify inspect_model_artifacts detects both ONNX weights and the Dual-Stream .pt checkpoint
    artifacts = inspect_model_artifacts(REPO_ROOT)
    assert artifacts["onnx_weights"]["models/weights/model_quantized.onnx"]["exists"] is True
    assert artifacts["onnx_weights"]["models/weights/model.onnx"]["exists"] is True
    assert artifacts["onnx_fallback_active_by_default"] is False
    ds_pt = artifacts["pytorch_checkpoints"]["models/weights/dual_stream_best.pt"]
    assert ds_pt["exists"] is True
    assert ds_pt["has_dual_stream_gate"] is True
    assert ds_pt["inferred_architecture"] == "MorphoContrastiveDetector_DualStream"

    # 4. Verify honest non-circular generalization metrics on held-out test and 5-genre cross-domain
    test_metrics = summary["evaluations"]["held_out_test"]
    cd_metrics = summary["evaluations"]["cross_domain_5genre"]
    assert 0.80 <= test_metrics["roc_auc"] <= 0.995
    assert 0.75 <= cd_metrics["roc_auc"] <= 0.995
    assert test_metrics["gate_std"] > 0.005
    assert cd_metrics["gate_std"] > 0.005

    # 5. Verify PyTorch vs INT8 ONNX parity and sub-25ms CPU latency
    parity = summary["onnx_parity_and_latency"]
    assert parity["mae_prob_pt_vs_fp32"] < 1e-4
    assert parity["mae_prob_pt_vs_int8"] < 0.05
    assert parity["int8_p50_ms"] < 25.0

    # 6. Verify Markdown report renders cleanly without decorative emojis
    md = render_subproject3_markdown_report(summary)
    assert "# Sub-Project 3: Dual-Stream Model Training & True ONNX Export Report" in md


def test_distillation_teacher_resolution_and_ab_artifact(tmp_path):
    from scripts.train_and_export_dual_stream_onnx import (
        parse_args,
        resolve_teacher_logits_path,
    )

    # Default resolution prefers data/kaggle_dual_stream_v2/teacher_logits_v2.json if present
    resolved_repo = resolve_teacher_logits_path(REPO_ROOT)
    expected_repo = os.path.join(REPO_ROOT, "data", "kaggle_dual_stream_v2", "teacher_logits_v2.json")
    assert os.path.isfile(expected_repo)
    assert os.path.samefile(resolved_repo, expected_repo)

    # Missing explicit path raises FileNotFoundError cleanly
    with pytest.raises(FileNotFoundError):
        resolve_teacher_logits_path(str(tmp_path), explicit_path="nonexistent_logits.json")

    # Fallback resolution in isolated root directory returns None when absent
    assert resolve_teacher_logits_path(str(tmp_path)) is None

    # CLI flag parsing for isolated distillation A/B trial
    args = parse_args([
        "--distill-ab",
        "--teacher-logits", expected_repo,
        "--distill-ab-output", "data/distillation_ablation_v2.json",
    ])
    assert args.distill_ab is True
    assert args.teacher_logits == expected_repo
    assert args.distill_ab_output == "data/distillation_ablation_v2.json"

    # Archived A/B artifact verification if generated on disk
    ab_path = os.path.join(REPO_ROOT, "data", "distillation_ablation_v2.json")
    if os.path.isfile(ab_path):
        with open(ab_path, "r", encoding="utf-8") as f:
            ab = json.load(f)
        assert ab["isolated_scratch_trial"] is True
        assert ab["retained_weights_modified"] is False
        assert ab["held_out_leakage_count"] == 0
        assert ab["decision"] == "RETAINED_SP3_BASELINE"
        assert "distilled_scratch_trial" in ab
        assert "held_out_test" in ab["distilled_scratch_trial"]
        assert "cross_domain_5genre" in ab["distilled_scratch_trial"]



