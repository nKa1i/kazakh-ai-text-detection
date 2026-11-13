# -*- coding: utf-8 -*-
"""
tests/test_dual_stream_onnx_pipeline.py: End-to-end TDD test suite for Sub-Project 3
(DeterministicKazakhTokenizer, ContextualSemanticBackbone, Kaggle T4 Dual-Stream Trainer,
and True ONNX FP32/INT8 Export & Inference).
"""

import json
import os
import sys
import numpy as np
import pytest
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.models.kazakh_tokenizer import DeterministicKazakhTokenizer
from src.models.contextual_backbone import ContextualSemanticBackbone
from models.morpho_contrastive_detector import MorphoContrastiveDetector, MorphemeEncoder
from models.document_detector import ONNXDualStreamDetector
from models.export_onnx import export_to_onnx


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
