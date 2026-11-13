# -*- coding: utf-8 -*-
"""Tests for Task 3: PyTorch MorphoNLIVerifier checkpoint loading and 16-D ablation on Kazakh-FEVER."""

import json
import os
import re
import sys
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import pytest
import torch
import torch.nn as nn

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.morpho_nli_verifier import MorphoNLIVerifier, MorphologicalAffixExtractor
from scripts.evaluate_fever_checkpoint import (
    CANONICAL_ABLATION_MODES,
    CORRECTED_ABLATION_MODES,
    ID2LABEL,
    LABEL2ID,
    _extract_cached_cls_embeddings,
    evaluate_fever_checkpoint,
    load_morpho_verifier_checkpoint,
)
from scripts.run_verification_benchmark import compute_fever_score
from scripts.train_nli_verifier import normalize_label, prepare_nli_pairs

EMOJI_RE = re.compile(r"[\U00010000-\U0010ffff\u2600-\u26ff\u2700-\u27bf\ufe0f]")


class _TinyDummyEncoder(nn.Module):
    """Deterministic lightweight encoder matching HuggingFace AutoModel output contract."""

    def __init__(self, vocab_size: int = 128, hidden_size: int = 16):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_size)
        self.embeddings = nn.Module()
        self.embeddings.word_embeddings = nn.Embedding(vocab_size, hidden_size)
        self.proj = nn.Linear(hidden_size, hidden_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> SimpleNamespace:
        emb = self.embeddings.word_embeddings(input_ids)
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(-1).to(emb.dtype)
            emb = emb * mask
        hidden = torch.tanh(self.proj(emb))
        return SimpleNamespace(last_hidden_state=hidden)


class _TinyDummyTokenizer:
    """Deterministic paired tokenizer producing input_ids and attention_mask tensors."""

    def __init__(self, vocab_size: int = 128):
        self.vocab_size = vocab_size

    def _encode_pair(self, claim: str, evidence: str) -> List[int]:
        tokens = [1]  # CLS
        for ch in (claim or "")[:40]:
            tokens.append(3 + (ord(ch) % (self.vocab_size - 4)))
        tokens.append(2)  # SEP
        for ch in (evidence or "")[:60]:
            tokens.append(3 + (ord(ch) % (self.vocab_size - 4)))
        tokens.append(2)  # EOS
        return tokens

    def __call__(
        self,
        claims: Any,
        evidences: Any = None,
        max_length: int = 256,
        padding: Any = True,
        truncation: bool = True,
        return_tensors: str = "pt",
        **kwargs: Any,
    ) -> Dict[str, torch.Tensor]:
        if isinstance(claims, str):
            claims_list = [claims]
            ev_list = [evidences if isinstance(evidences, str) else ""]
        else:
            claims_list = list(claims)
            if evidences is None:
                ev_list = [""] * len(claims_list)
            else:
                ev_list = list(evidences)

        encoded: List[List[int]] = []
        for c, e in zip(claims_list, ev_list):
            ids = self._encode_pair(c, e)
            if truncation and len(ids) > max_length:
                ids = ids[:max_length]
            encoded.append(ids)

        target_len = max_length if padding == "max_length" else max(len(x) for x in encoded)
        padded_ids: List[List[int]] = []
        attn_masks: List[List[int]] = []
        for ids in encoded:
            pad_n = max(0, target_len - len(ids))
            padded_ids.append(ids + [0] * pad_n)
            attn_masks.append([1] * len(ids) + [0] * pad_n)

        return {
            "input_ids": torch.tensor(padded_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn_masks, dtype=torch.long),
        }


def _build_deterministic_dummy_model(hidden_dim: int = 16, seed: int = 13) -> MorphoNLIVerifier:
    torch.manual_seed(seed)
    model = MorphoNLIVerifier(
        hidden_dim=hidden_dim,
        morpho_dim=16,
        num_classes=3,
        dropout_prob=0.0,
        backbone_name_or_path=None,
    )
    model.encoder = _TinyDummyEncoder(vocab_size=128, hidden_size=hidden_dim)
    with torch.no_grad():
        # Small encoder projection weights so [CLS] doesn't saturate morphological sensitivity
        model.encoder.proj.weight.mul_(0.05)
        model.encoder.proj.bias.zero_()
        model.classifier.weight.zero_()
        model.classifier.bias.copy_(torch.tensor([0.05, -0.20, 0.25]))
        # Use [CLS] lightly for lexical grounding
        model.classifier.weight[:, :hidden_dim] = 0.02
        # Give strong weights to the 16-D morphological slice (indices hidden_dim .. hidden_dim+15)
        m_off = hidden_dim
        # Support-leaning signals: FST overlap (9), surface overlap (10), subject PN (12), case (13)
        model.classifier.weight[0, m_off + 9] = 3.0
        model.classifier.weight[0, m_off + 10] = 2.5
        model.classifier.weight[0, m_off + 12] = 1.5
        model.classifier.weight[0, m_off + 13] = 1.5
        # Refute-leaning signals: negation mismatch (2), temporal conflict (3), number mismatch (4), evidentials (5,6)
        model.classifier.weight[1, m_off + 2] = 4.5
        model.classifier.weight[1, m_off + 3] = 4.5
        model.classifier.weight[1, m_off + 4] = 2.0
        model.classifier.weight[1, m_off + 5] = 1.5
        model.classifier.weight[1, m_off + 6] = 1.5
        # NEI-leaning baseline when neither overlap nor conflict exists
        model.classifier.weight[2, m_off + 9] = -2.5
        model.classifier.weight[2, m_off + 10] = -1.5
    model.eval()
    return model


def _write_synthetic_fever_files(tmp_path) -> Tuple[str, str, List[Dict[str, Any]], Dict[str, str]]:
    corpus_rows = [
        {
            "passage_id": "p1",
            "title": "Қазақстан тәуелсіздігі",
            "text": (
                "Қазақстан Республикасы 1991 жылы 16 желтоқсанда өз тәуелсіздігін жариялады. "
                "Бұл күн еліміздің басты мемлекеттік мерекесі."
            ),
            "domain": "history",
        },
        {
            "passage_id": "p2",
            "title": "Астана қаласы",
            "text": (
                "Астана қаласы — Қазақстанның елордасы. "
                "1997 жылы елорда Алматы қаласынан көшірілді."
            ),
            "domain": "geography",
        },
        {
            "passage_id": "p3",
            "title": "Абай Құнанбайұлы",
            "text": (
                "Абай Құнанбайұлы — ұлы қазақ ақыны және ойшылы. "
                "Ол Семей өңірінде дүниеге келген."
            ),
            "domain": "culture",
        },
    ]
    test_rows = [
        {
            "id": "t_sup_1",
            "article_title": "Қазақстан тәуелсіздігі",
            "claim": "Қазақстан 1991 жылы өз тәуелсіздігін жариялады.",
            "label": "supports",
            "evidence_sentences": [
                "Қазақстан Республикасы 1991 жылы 16 желтоқсанда өз тәуелсіздігін жариялады."
            ],
            "domain": "history",
        },
        {
            "id": "t_sup_2",
            "article_title": "Астана қаласы",
            "claim": "Астана қаласы — Қазақстанның елордасы.",
            "label": "SUPPORTED",
            "evidence_sentences": ["Астана қаласы — Қазақстанның елордасы."],
            "domain": "geography",
        },
        {
            "id": "t_ref_1",
            "article_title": "Қазақстан тәуелсіздігі",
            "claim": "Қазақстан 1998 жылы тәуелсіздік жариялаған жоқ.",
            "label": "refutes",
            "evidence_sentences": [
                "Қазақстан Республикасы 1991 жылы 16 желтоқсанда өз тәуелсіздігін жариялады."
            ],
            "domain": "history",
        },
        {
            "id": "t_ref_2",
            "article_title": "Астана қаласы",
            "claim": "1997 жылы елорда Астанаға көшірілмеген көрінеді, 2005 жылы көшіріліпті.",
            "label": "REFUTES",
            "evidence_sentences": ["1997 жылы елорда Алматы қаласынан көшірілді."],
            "domain": "geography",
        },
        {
            "id": "t_nei_1",
            "article_title": "Абай Құнанбайұлы",
            "claim": "Марс ғаламшарында су қоры табылды.",
            "label": "not_enough_info",
            "evidence_sentences": [],
            "domain": "culture",
        },
        {
            "id": "t_nei_2",
            "article_title": "Абай Құнанбайұлы",
            "claim": "Мұхит түбінде ежелгі кеме табылған.",
            "label": "NOT_ENOUGH_INFO",
            "evidence_sentences": [],
            "domain": "culture",
        },
    ]

    corpus_path = tmp_path / "corpus.jsonl"
    test_path = tmp_path / "test.jsonl"
    corpus_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in corpus_rows) + "\n",
        encoding="utf-8",
    )
    test_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in test_rows) + "\n",
        encoding="utf-8",
    )
    corpus_map = {r["title"]: r["text"] for r in corpus_rows}
    return str(test_path), str(corpus_path), test_rows, corpus_map


def test_checkpoint_loading_validates_exact_keys_and_rejects_corrupted_weights(tmp_path):
    source_model = _build_deterministic_dummy_model(hidden_dim=16, seed=7)
    valid_sd = source_model.state_dict()
    assert "classifier.weight" in valid_sd
    assert "classifier.bias" in valid_sd
    assert any(k.startswith("encoder.") for k in valid_sd)

    # 1. Valid exact checkpoint loads cleanly
    valid_ckpt = tmp_path / "valid.pt"
    torch.save(valid_sd, valid_ckpt)
    target_model = _build_deterministic_dummy_model(hidden_dim=16, seed=99)
    meta = load_morpho_verifier_checkpoint(target_model, str(valid_ckpt))
    assert meta["strict_load_ok"] is True
    assert meta["stripped_buffers"] == []
    for k, tensor in valid_sd.items():
        assert torch.allclose(target_model.state_dict()[k], tensor)

    # 2. Extra non-parameter encoder.embeddings.position_ids buffer is stripped cleanly
    pos_sd = dict(valid_sd)
    pos_sd["encoder.embeddings.position_ids"] = torch.arange(16).unsqueeze(0)
    pos_ckpt = tmp_path / "with_position_ids.pt"
    torch.save(pos_sd, pos_ckpt)
    target_model_2 = _build_deterministic_dummy_model(hidden_dim=16, seed=99)
    meta_pos = load_morpho_verifier_checkpoint(target_model_2, str(pos_ckpt))
    assert meta_pos["strict_load_ok"] is True
    assert meta_pos["stripped_buffers"] == ["encoder.embeddings.position_ids"]

    # 3. Missing classifier key must fail loudly
    missing_sd = {k: v for k, v in valid_sd.items() if k != "classifier.bias"}
    missing_ckpt = tmp_path / "missing.pt"
    torch.save(missing_sd, missing_ckpt)
    with pytest.raises((RuntimeError, KeyError, ValueError)):
        load_morpho_verifier_checkpoint(_build_deterministic_dummy_model(hidden_dim=16), str(missing_ckpt))

    # 4. Unexpected non-buffer key must fail loudly
    unexpected_sd = dict(valid_sd)
    unexpected_sd["rogue_head.weight"] = torch.zeros(3, 32)
    unexpected_ckpt = tmp_path / "unexpected.pt"
    torch.save(unexpected_sd, unexpected_ckpt)
    with pytest.raises((RuntimeError, KeyError, ValueError)):
        load_morpho_verifier_checkpoint(_build_deterministic_dummy_model(hidden_dim=16), str(unexpected_ckpt))

    # 5. Shape mismatch must fail loudly
    bad_shape_sd = dict(valid_sd)
    bad_shape_sd["classifier.weight"] = torch.zeros(3, 784)
    bad_shape_ckpt = tmp_path / "bad_shape.pt"
    torch.save(bad_shape_sd, bad_shape_ckpt)
    with pytest.raises((RuntimeError, ValueError)):
        load_morpho_verifier_checkpoint(_build_deterministic_dummy_model(hidden_dim=16), str(bad_shape_ckpt))

    # 6. Non-dict / corrupted checkpoint object must fail cleanly
    corrupt_ckpt = tmp_path / "corrupt.pt"
    torch.save(["corrupted", "payload"], corrupt_ckpt)
    with pytest.raises((RuntimeError, ValueError)):
        load_morpho_verifier_checkpoint(_build_deterministic_dummy_model(hidden_dim=16), str(corrupt_ckpt))

    # 7. Missing encoder (e.g., silent HF load failure) must raise RuntimeError
    no_encoder_model = MorphoNLIVerifier(hidden_dim=16, morpho_dim=16, num_classes=3, dropout_prob=0.0)
    assert no_encoder_model.encoder is None
    with pytest.raises((RuntimeError, ValueError)):
        load_morpho_verifier_checkpoint(no_encoder_model, str(valid_ckpt))


def test_cached_h_cls_ablation_matches_full_forward_across_all_modes(tmp_path):
    test_path, corpus_path, test_rows, corpus_map = _write_synthetic_fever_files(tmp_path)
    model = _build_deterministic_dummy_model(hidden_dim=16, seed=13)
    tokenizer = _TinyDummyTokenizer(vocab_size=128)

    ckpt_path = tmp_path / "dummy_verifier.pt"
    torch.save(model.state_dict(), ckpt_path)
    out_json = tmp_path / "fever_eval.json"
    out_md = tmp_path / "fever_eval.md"

    result = evaluate_fever_checkpoint(
        checkpoint_path=str(ckpt_path),
        test_path=test_path,
        corpus_path=corpus_path,
        backbone_name="dummy-kaz-roberta",
        output_json_path=str(out_json),
        output_report_path=str(out_md),
        batch_size=2,
        max_length=128,
        model_override=model,
        tokenizer_override=tokenizer,
    )

    expected_modes = [
        "Ours (Full Morpho Cross-Encoder)",
        "- Negation Alignment",
        "- Temporal / Calendar Conflicts",
        "- Evidentials & Epistemic Modals",
        "- FST Root Analysis",
        "Surface Token Overlap Only",
        "Text-Only (Zero Morpho Features)",
    ]
    assert list(result["ablation_results"].keys()) == expected_modes
    canonical_map = dict(CANONICAL_ABLATION_MODES)
    assert canonical_map["- Negation Alignment"] == [0, 1, 2]
    assert canonical_map["- Temporal / Calendar Conflicts"] == [3]
    assert canonical_map["- Evidentials & Epistemic Modals"] == [5, 6, 7, 8]
    assert canonical_map["- FST Root Analysis"] == [9, 11, 12, 13]
    assert canonical_map["Surface Token Overlap Only"] == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15]

    # Independently run full model.forward(input_ids, attention_mask, morpho_features)
    pairs = prepare_nli_pairs(test_rows, corpus_map)
    extractor = MorphologicalAffixExtractor()
    enc = tokenizer(
        [p["claim"] for p in pairs],
        [p["evidence"] for p in pairs],
        max_length=128,
        padding=True,
        truncation=True,
        return_tensors="pt",
    )

    model.eval()
    for mode_name, mask_indices in CANONICAL_ABLATION_MODES:
        morph_rows = [
            extractor.extract_features(p["claim"], p["evidence"], mask_indices=mask_indices)
            for p in pairs
        ]
        morph_tensor = torch.tensor(morph_rows, dtype=torch.float32)
        with torch.no_grad():
            ref_logits = model.forward(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                morpho_features=morph_tensor,
            )
            ref_probs = torch.softmax(ref_logits, dim=-1)
            ref_preds = ref_logits.argmax(dim=-1).tolist()

        mode_res = result["ablation_results"][mode_name]
        cached_logits = torch.tensor(mode_res["logits"], dtype=torch.float32)
        cached_probs = torch.tensor(mode_res["probabilities"], dtype=torch.float32)

        max_logit_diff = float((cached_logits - ref_logits).abs().max().item())
        max_prob_diff = float((cached_probs - ref_probs).abs().max().item())
        assert max_logit_diff < 1e-6, f"{mode_name} logit diff {max_logit_diff}"
        assert max_prob_diff < 1e-6, f"{mode_name} prob diff {max_prob_diff}"
        assert mode_res["predicted_ids"] == ref_preds
        assert mode_res["predicted_labels"] == [ID2LABEL[i] for i in ref_preds]


def test_evaluate_fever_checkpoint_computes_metrics_confusion_and_zero_emoji_reports(tmp_path):
    test_path, corpus_path, test_rows, corpus_map = _write_synthetic_fever_files(tmp_path)
    model = _build_deterministic_dummy_model(hidden_dim=16, seed=13)
    tokenizer = _TinyDummyTokenizer(vocab_size=128)

    ckpt_path = tmp_path / "dummy_verifier.pt"
    torch.save(model.state_dict(), ckpt_path)
    out_json = tmp_path / "fever_checkpoint_eval_v2.json"
    out_md = tmp_path / "2026-11-13-fever-checkpoint-eval-v2-report.md"

    result = evaluate_fever_checkpoint(
        checkpoint_path=str(ckpt_path),
        test_path=test_path,
        corpus_path=corpus_path,
        backbone_name="dummy-kaz-roberta",
        output_json_path=str(out_json),
        output_report_path=str(out_md),
        batch_size=4,
        max_length=128,
        model_override=model,
        tokenizer_override=tokenizer,
    )

    assert result["n_test"] == 6
    assert result["gold_label_counts"] == {"SUPPORTED": 2, "REFUTES": 2, "NOT_ENOUGH_INFO": 2}

    full_metrics = result["ablation_results"]["Ours (Full Morpho Cross-Encoder)"]
    assert full_metrics["accuracy"] == pytest.approx(100.0, abs=1e-4)
    assert full_metrics["macro_f1"] == pytest.approx(100.0, abs=1e-4)
    assert full_metrics["strict_fever_score"] == pytest.approx(100.0, abs=1e-4)
    assert full_metrics["hard_nei_f1"] == pytest.approx(100.0, abs=1e-4)
    assert full_metrics["confusion_matrix"] == [[2, 0, 0], [0, 2, 0], [0, 0, 2]]
    assert full_metrics["delta_vs_full"] == {
        "accuracy": 0.0,
        "macro_f1": 0.0,
        "strict_fever_score": 0.0,
        "hard_nei_f1": 0.0,
    }

    # Verify strict FEVER score matches compute_fever_score directly on Text-Only ablation too
    pairs = prepare_nli_pairs(test_rows, corpus_map)
    text_only = result["ablation_results"]["Text-Only (Zero Morpho Features)"]
    assert text_only["accuracy"] < full_metrics["accuracy"]
    assert text_only["delta_vs_full"]["accuracy"] == pytest.approx(
        text_only["accuracy"] - full_metrics["accuracy"], abs=1e-4
    )

    preds_for_fever = [
        {"id": p["id"], "label": lbl}
        for p, lbl in zip(pairs, text_only["predicted_labels"])
    ]
    gold_for_fever = [
        {
            "id": p["id"],
            "label": normalize_label(p["label"]),
            "evidence_sentences": p["evidence_sentences"],
        }
        for p in pairs
    ]
    ret_ev = [[p["evidence"]] if p["evidence"] else [] for p in pairs]
    expected_fever = compute_fever_score(preds_for_fever, gold_for_fever, ret_ev)
    assert text_only["strict_fever_score"] == pytest.approx(
        expected_fever["strict_fever_score"] * 100.0, abs=1e-4
    )
    assert text_only["accuracy"] == pytest.approx(
        expected_fever["label_accuracy"] * 100.0, abs=1e-4
    )
    assert sum(sum(row) for row in text_only["confusion_matrix"]) == 6

    # Check per-class F1 structure
    for cls_name in ("SUPPORTED", "REFUTES", "NOT_ENOUGH_INFO"):
        assert cls_name in full_metrics["per_class"]
        assert "f1" in full_metrics["per_class"][cls_name]
        assert full_metrics["per_class"][cls_name]["support"] == 2

    # Verify JSON & Markdown output files exist and contain zero decorative emojis
    assert out_json.is_file()
    assert out_md.is_file()
    json_text = out_json.read_text(encoding="utf-8")
    md_text = out_md.read_text(encoding="utf-8")
    assert EMOJI_RE.search(json_text) is None
    assert EMOJI_RE.search(md_text) is None

    loaded_json = json.loads(json_text)
    assert loaded_json["n_test"] == 6
    for mode_name, _ in CANONICAL_ABLATION_MODES:
        assert mode_name in loaded_json["ablation_results"]
        assert mode_name in md_text
    assert "Confusion Matrices" in md_text
    assert "Hard NEI F1" in md_text


def test_evaluate_fever_checkpoint_non_diagonal_confusion_and_strict_fever_gap(tmp_path):
    """Verifies non-100% accuracy, off-diagonal confusion matrix, and strict FEVER penalty."""
    corpus_rows = [
        {"passage_id": "p1", "title": "DocA", "text": "Астана елорда. Басқа сөйлем.", "domain": "geo"},
    ]
    test_rows = [
        {
            "id": "x1",
            "article_title": "DocA",
            "claim": "Астана елорда.",
            "label": "SUPPORTED",
            "evidence_sentences": ["Басқа сөйлем."],
            "evidence": "Астана елорда.",  # gold evidence_sentences mismatch if fallback used
            "domain": "geo",
        },
        {
            "id": "x2",
            "article_title": "DocA",
            "claim": "Астана 1998 жылы астана емес.",
            "label": "REFUTES",
            "evidence_sentences": ["Астана елорда."],
            "domain": "geo",
        },
        {
            "id": "x3",
            "article_title": "DocA",
            "claim": "Айда су жоқ.",
            "label": "NOT_ENOUGH_INFO",
            "evidence_sentences": [],
            "domain": "geo",
        },
    ]
    # Make x1's evidence not match gold evidence_sentences by omitting evidence_sentences from x1's prepared evidence:
    # Since prepare_nli_pairs uses evidence_sentences for SUPPORTED if present, test a SUPPORTED claim
    # whose evidence_sentences are missing and falls back to corpus article_text!
    test_rows[0]["evidence_sentences"] = []

    corpus_path = tmp_path / "c.jsonl"
    test_path = tmp_path / "t.jsonl"
    corpus_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in corpus_rows) + "\n", encoding="utf-8")
    test_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in test_rows) + "\n", encoding="utf-8")

    # Craft classifier to predict [SUPPORTED (0), SUPPORTED (0), NOT_ENOUGH_INFO (2)]
    model = _build_deterministic_dummy_model(hidden_dim=16, seed=5)
    with torch.no_grad():
        model.classifier.weight.zero_()
        model.classifier.bias.copy_(torch.tensor([1.0, -5.0, 0.0]))
        # Make FST overlap = 0 push x3 ("Айда су жоқ.") to NOT_ENOUGH_INFO (2), while overlap > 0 stays SUPPORTED (0)
        model.classifier.weight[2, 16 + 10] = -10.0
        model.classifier.bias[2] = 2.0

    tokenizer = _TinyDummyTokenizer(vocab_size=128)
    out_json = tmp_path / "eval_gap.json"
    out_md = tmp_path / "eval_gap.md"

    # Also verifies model_override works cleanly when checkpoint_path is left at default
    res = evaluate_fever_checkpoint(
        test_path=str(test_path),
        corpus_path=str(corpus_path),
        output_json_path=str(out_json),
        output_report_path=str(out_md),
        batch_size=2,
        max_length=64,
        model_override=model,
        tokenizer_override=tokenizer,
    )

    full = res["ablation_results"]["Ours (Full Morpho Cross-Encoder)"]
    # Preds: [SUPPORTED, SUPPORTED, NOT_ENOUGH_INFO]; Gold: [SUPPORTED, REFUTES, NOT_ENOUGH_INFO]
    assert full["predicted_labels"] == ["SUPPORTED", "SUPPORTED", "NOT_ENOUGH_INFO"]
    assert full["confusion_matrix"] == [
        [1, 0, 0],  # Gold SUPPORTED -> Pred SUPPORTED
        [1, 0, 0],  # Gold REFUTES -> Pred SUPPORTED
        [0, 0, 1],  # Gold NOT_ENOUGH_INFO -> Pred NOT_ENOUGH_INFO
    ]
    # Accuracy = 2/3 = 66.6667%
    assert full["accuracy"] == pytest.approx(200.0 / 3.0, abs=1e-3)
    # Strict FEVER: x1 (SUPPORTED) has empty gold evidence_sentences -> 0 hit; x2 wrong label -> 0; x3 (NEI) right -> 1/3 = 33.3333%
    assert full["strict_fever_score"] == pytest.approx(100.0 / 3.0, abs=1e-3)
    # Hard NEI F1: tp=1, fp=0, fn=0 -> 100.0%
    assert full["hard_nei_f1"] == pytest.approx(100.0, abs=1e-3)
    # Macro-F1: SUPPORTED (tp=1,fp=1,fn=0 -> 66.6667%), REFUTES (0%), NEI (100%) -> mean = 55.5556%
    assert full["macro_f1"] == pytest.approx((200.0 / 3.0 + 0.0 + 100.0) / 3.0, abs=1e-3)


def test_corrected_ablations_and_upstream_audit_parity_and_report(tmp_path):
    """Verifies corrected semantic 16-D ablations, cached h_cls parity, and upstream audit disclosure."""
    test_path, corpus_path, test_rows, corpus_map = _write_synthetic_fever_files(tmp_path)
    model = _build_deterministic_dummy_model(hidden_dim=16, seed=21)
    tokenizer = _TinyDummyTokenizer(vocab_size=128)

    ckpt_path = tmp_path / "dummy_verifier.pt"
    torch.save(model.state_dict(), ckpt_path)
    out_json = tmp_path / "corrected_eval.json"
    out_md = tmp_path / "corrected_eval.md"

    result = evaluate_fever_checkpoint(
        checkpoint_path=str(ckpt_path),
        test_path=test_path,
        corpus_path=corpus_path,
        backbone_name="dummy-kaz-roberta",
        output_json_path=str(out_json),
        output_report_path=str(out_md),
        batch_size=2,
        max_length=128,
        model_override=model,
        tokenizer_override=tokenizer,
    )

    assert "ablations" in result
    assert result["ablations"] == result["ablation_results"]

    expected_corrected = [
        ("- Negation Group (dims 0,1,2)", [0, 1, 2]),
        ("- Temporal (dim 3)", [3]),
        ("- Numeric Mismatch (dim 4)", [4]),
        ("- Evidentials & Modals (dims 5,6,7,8)", [5, 6, 7, 8]),
        ("- FST Morpho Group (dims 9,11,12,13)", [9, 11, 12, 13]),
        (
            "True Surface Overlap Only (keep dim 10 only)",
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15],
        ),
        ("Text-Only (Zero Morpho Features)", list(range(16))),
    ]
    assert list(CORRECTED_ABLATION_MODES) == expected_corrected
    assert list(result["corrected_ablations"].keys()) == [name for name, _ in expected_corrected]

    # Verify cached-h_cls parity across all corrected ablation modes (< 1e-6 vs full forward)
    pairs = prepare_nli_pairs(test_rows, corpus_map)
    extractor = MorphologicalAffixExtractor()
    enc = tokenizer(
        [p["claim"] for p in pairs],
        [p["evidence"] for p in pairs],
        max_length=128,
        padding=True,
        truncation=True,
        return_tensors="pt",
    )
    model.eval()
    for mode_name, mask_indices in CORRECTED_ABLATION_MODES:
        morph_rows = [
            extractor.extract_features(p["claim"], p["evidence"], mask_indices=mask_indices)
            for p in pairs
        ]
        morph_tensor = torch.tensor(morph_rows, dtype=torch.float32)
        with torch.no_grad():
            ref_logits = model.forward(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                morpho_features=morph_tensor,
            )
            ref_probs = torch.softmax(ref_logits, dim=-1)
            ref_preds = ref_logits.argmax(dim=-1).tolist()

        mode_res = result["corrected_ablations"][mode_name]
        assert mode_res["mask_indices"] == mask_indices
        cached_logits = torch.tensor(mode_res["logits"], dtype=torch.float32)
        cached_probs = torch.tensor(mode_res["probabilities"], dtype=torch.float32)
        assert float((cached_logits - ref_logits).abs().max().item()) < 1e-6
        assert float((cached_probs - ref_probs).abs().max().item()) < 1e-6
        assert mode_res["predicted_ids"] == ref_preds
        assert "delta_vs_full" in mode_res
        assert mode_res["delta_vs_full"]["accuracy"] == pytest.approx(
            mode_res["accuracy"] - result["full_model_metrics"]["accuracy"], abs=1e-4
        )

    # Verify upstream_ablation_index_audit in JSON & Markdown report
    audit = result["upstream_ablation_index_audit"]
    assert audit["source_file"] == "models/morpho_nli_verifier.py"
    assert "140-149" in audit["source_lines"]
    assert audit["remediated"] is True
    assert audit["remediation_date"] == "2026-11-13"
    assert len(audit["feature_schema"]) == 16
    assert len(audit["discrepancies"]) >= 4

    loaded_json = json.loads(out_json.read_text(encoding="utf-8"))
    assert "corrected_ablations" in loaded_json
    assert "ablations" in loaded_json
    assert "upstream_ablation_index_audit" in loaded_json

    md_text = out_md.read_text(encoding="utf-8")
    assert EMOJI_RE.search(md_text) is None
    assert EMOJI_RE.search(out_json.read_text(encoding="utf-8")) is None
    assert "Corrected Semantic 16-D" in md_text
    assert "Upstream Ablation Index Audit" in md_text
    assert "True Surface Overlap Only (keep dim 10 only)" in md_text


def test_offline_autoconfig_from_config_cache_first_avoids_from_pretrained(tmp_path, monkeypatch):
    """Verifies model_override=None loads AutoConfig+AutoModel.from_config+AutoTokenizer cache-first without AutoModel.from_pretrained."""
    import transformers

    test_path, corpus_path, _, _ = _write_synthetic_fever_files(tmp_path)

    # Build source checkpoint with non-default hidden_dim=12 to verify dynamic classifier alignment
    src_model = _build_deterministic_dummy_model(hidden_dim=12, seed=41)
    ckpt_path = tmp_path / "custom_12d.pt"
    torch.save(src_model.state_dict(), ckpt_path)

    config_calls: List[Tuple[str, Dict[str, Any]]] = []
    tokenizer_calls: List[Tuple[str, Dict[str, Any]]] = []

    class FakeAutoConfig:
        @staticmethod
        def from_pretrained(name: str, **kwargs: Any) -> SimpleNamespace:
            config_calls.append((name, dict(kwargs)))
            return SimpleNamespace(hidden_size=12)

    class FakeAutoModel:
        @staticmethod
        def from_pretrained(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("AutoModel.from_pretrained must NOT be called when loading checkpoint")

        @staticmethod
        def from_config(cfg: Any) -> nn.Module:
            return _TinyDummyEncoder(vocab_size=128, hidden_size=int(cfg.hidden_size))

    class FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(name: str, **kwargs: Any) -> _TinyDummyTokenizer:
            tokenizer_calls.append((name, dict(kwargs)))
            return _TinyDummyTokenizer(vocab_size=128)

    monkeypatch.setattr(transformers, "AutoConfig", FakeAutoConfig)
    monkeypatch.setattr(transformers, "AutoModel", FakeAutoModel)
    monkeypatch.setattr(transformers, "AutoTokenizer", FakeAutoTokenizer)

    out_json = tmp_path / "offline_eval.json"
    out_md = tmp_path / "offline_eval.md"
    result = evaluate_fever_checkpoint(
        checkpoint_path=str(ckpt_path),
        test_path=test_path,
        corpus_path=corpus_path,
        backbone_name="fake/kaz-roberta-12d",
        output_json_path=str(out_json),
        output_report_path=str(out_md),
        batch_size=3,
        max_length=96,
        model_override=None,
        tokenizer_override=None,
    )

    assert config_calls == [("fake/kaz-roberta-12d", {"local_files_only": True})]
    assert tokenizer_calls == [("fake/kaz-roberta-12d", {"local_files_only": True})]
    assert result["checkpoint_verification"]["strict_load_ok"] is True
    assert result["checkpoint_verification"]["classifier_in_features"] == 28  # 12 + 16
    assert result["n_test"] == 6

    # Verify fallback to Hub when local cache misses, and fallback to local cache on Hub SSL error
    config_calls.clear()
    tokenizer_calls.clear()

    class CacheMissThenHubConfig:
        @staticmethod
        def from_pretrained(name: str, **kwargs: Any) -> SimpleNamespace:
            config_calls.append((name, dict(kwargs)))
            if kwargs.get("local_files_only"):
                raise OSError("not in local cache")
            return SimpleNamespace(hidden_size=12)

    class CacheMissThenHubTokenizer:
        @staticmethod
        def from_pretrained(name: str, **kwargs: Any) -> _TinyDummyTokenizer:
            tokenizer_calls.append((name, dict(kwargs)))
            if kwargs.get("local_files_only"):
                raise OSError("not in local cache")
            return _TinyDummyTokenizer(vocab_size=128)

    monkeypatch.setattr(transformers, "AutoConfig", CacheMissThenHubConfig)
    monkeypatch.setattr(transformers, "AutoTokenizer", CacheMissThenHubTokenizer)

    res_hub_fb = evaluate_fever_checkpoint(
        checkpoint_path=str(ckpt_path),
        test_path=test_path,
        corpus_path=corpus_path,
        backbone_name="fake/kaz-roberta-hub",
        output_json_path="",
        output_report_path="",
        model_override=None,
        tokenizer_override=None,
    )
    assert res_hub_fb["checkpoint_verification"]["strict_load_ok"] is True
    assert config_calls == [
        ("fake/kaz-roberta-hub", {"local_files_only": True}),
        ("fake/kaz-roberta-hub", {}),
    ]
    assert tokenizer_calls == [
        ("fake/kaz-roberta-hub", {"local_files_only": True}),
        ("fake/kaz-roberta-hub", {}),
    ]

    # When checkpoint_path is None (with model_override) and Hub SSL fails, tokenizer falls back to local_files_only=True
    tokenizer_calls.clear()

    class HubSslFailsTokenizer:
        @staticmethod
        def from_pretrained(name: str, **kwargs: Any) -> _TinyDummyTokenizer:
            tokenizer_calls.append((name, dict(kwargs)))
            if not kwargs.get("local_files_only"):
                raise OSError("SSL: UNEXPECTED_EOF_WHILE_READING")
            return _TinyDummyTokenizer(vocab_size=128)

    monkeypatch.setattr(transformers, "AutoTokenizer", HubSslFailsTokenizer)
    res_ssl_fb = evaluate_fever_checkpoint(
        checkpoint_path=None,
        test_path=test_path,
        corpus_path=corpus_path,
        backbone_name="fake/kaz-roberta-ssl",
        output_json_path="",
        output_report_path="",
        model_override=src_model,
        tokenizer_override=None,
    )
    assert res_ssl_fb["n_test"] == 6
    assert tokenizer_calls == [
        ("fake/kaz-roberta-ssl", {}),
        ("fake/kaz-roberta-ssl", {"local_files_only": True}),
    ]


def test_explicit_checkpoint_with_model_override_empty_pairs_and_torch_load_fallback(tmp_path, monkeypatch):
    """Covers explicit checkpoint_path with model_override, empty-pairs guard, and torch.load TypeError fallback."""
    test_path, corpus_path, _, _ = _write_synthetic_fever_files(tmp_path)

    # Save weights from seed=77 and override a different-seed model explicitly
    saved_model = _build_deterministic_dummy_model(hidden_dim=16, seed=77)
    with torch.no_grad():
        saved_model.classifier.bias.copy_(torch.tensor([10.0, -5.0, -5.0]))
    ckpt_path = tmp_path / "override_ckpt.pt"
    torch.save(saved_model.state_dict(), ckpt_path)

    target_model = _build_deterministic_dummy_model(hidden_dim=16, seed=3)
    tokenizer = _TinyDummyTokenizer(vocab_size=128)

    res = evaluate_fever_checkpoint(
        checkpoint_path=str(ckpt_path),
        test_path=test_path,
        corpus_path=corpus_path,
        output_json_path="",
        output_report_path="",
        model_override=target_model,
        tokenizer_override=tokenizer,
    )
    assert res["checkpoint_verification"]["strict_load_ok"] is True
    assert torch.allclose(
        target_model.classifier.bias.detach().cpu(),
        torch.tensor([10.0, -5.0, -5.0]),
    )
    assert res["ablation_results"]["Ours (Full Morpho Cross-Encoder)"]["predicted_labels"] == [
        "SUPPORTED"
    ] * 6

    # Empty pairs guard returns (0, hidden_dim) cleanly without torch.cat crash
    empty_cls = _extract_cached_cls_embeddings(target_model, tokenizer, [])
    assert tuple(empty_cls.shape) == (0, 16)

    # Legacy torch.load without weights_only kwarg falls back cleanly on TypeError
    real_torch_load = torch.load

    def legacy_torch_load(path: Any, **kwargs: Any) -> Any:
        if "weights_only" in kwargs:
            raise TypeError("got an unexpected keyword argument 'weights_only'")
        return real_torch_load(path, **{k: v for k, v in kwargs.items() if k != "weights_only"})

    monkeypatch.setattr(torch, "load", legacy_torch_load)
    fresh_model = _build_deterministic_dummy_model(hidden_dim=16, seed=9)
    meta = load_morpho_verifier_checkpoint(fresh_model, str(ckpt_path))
    assert meta["strict_load_ok"] is True
    assert torch.allclose(
        fresh_model.classifier.bias.detach().cpu(),
        torch.tensor([10.0, -5.0, -5.0]),
    )


def _build_deterministic_gated_mlp_model(
    test_pairs: Optional[List[Dict[str, Any]]] = None,
    tokenizer: Optional[_TinyDummyTokenizer] = None,
    hidden_dim: int = 16,
    text_proj_dim: int = 20,
    morpho_proj_dim: int = 12,
    seed: int = 42,
) -> MorphoNLIVerifier:
    torch.manual_seed(seed)
    model = MorphoNLIVerifier(
        hidden_dim=hidden_dim,
        morpho_dim=16,
        num_classes=3,
        dropout_prob=0.0,
        backbone_name_or_path=None,
        fusion_mode="gated_mlp",
        text_proj_dim=text_proj_dim,
        morpho_proj_dim=morpho_proj_dim,
    )
    model.encoder = _TinyDummyEncoder(vocab_size=128, hidden_size=hidden_dim)
    with torch.no_grad():
        model.encoder.proj.weight.mul_(0.05)
        model.encoder.proj.bias.zero_()
        model.text_proj.weight.mul_(0.05)
        model.text_proj.bias.zero_()
        model.gate_proj.bias.fill_(1.5)

    if test_pairs and tokenizer is not None:
        extractor = MorphologicalAffixExtractor()
        enc = tokenizer(
            [p["claim"] for p in test_pairs],
            [p["evidence"] for p in test_pairs],
            max_length=128,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        morpho_tensor = torch.tensor(
            [extractor.extract_features(p["claim"], p["evidence"]) for p in test_pairs],
            dtype=torch.float32,
        )
        labels = torch.tensor(
            [LABEL2ID[normalize_label(p["label"])] for p in test_pairs],
            dtype=torch.long,
        )
        with torch.no_grad():
            h_cls_fixed = model.encoder(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
            ).last_hidden_state[:, 0, :]

        # Train morpho stream + gate + classifier head briefly so morphological ablations visibly change outputs.
        head_params = [
            p
            for n, p in model.named_parameters()
            if not n.startswith("encoder.") and not n.startswith("text_")
        ]
        optimizer = torch.optim.Adam(head_params, lr=0.08)
        criterion = nn.CrossEntropyLoss()
        model.train()
        for _ in range(60):
            optimizer.zero_grad()
            logits = model.forward(h_cls=h_cls_fixed, morpho_features=morpho_tensor)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                model.classifier.weight[:, :text_proj_dim].zero_()

    model.eval()
    return model


def test_evaluate_gated_mlp_checkpoint_with_meta_sidecar_and_cached_parity(tmp_path):
    test_path, corpus_path, test_rows, corpus_map = _write_synthetic_fever_files(tmp_path)
    pairs = prepare_nli_pairs(test_rows, corpus_map)
    tokenizer = _TinyDummyTokenizer(vocab_size=128)

    trained_model = _build_deterministic_gated_mlp_model(
        test_pairs=pairs,
        tokenizer=tokenizer,
        hidden_dim=16,
        text_proj_dim=20,
        morpho_proj_dim=12,
        seed=42,
    )

    ckpt_path = tmp_path / "gated_verifier.pt"
    torch.save(trained_model.state_dict(), ckpt_path)
    meta_sidecar = {
        "model_class": "MorphoNLIVerifier",
        "backbone_name": "dummy-gated-backbone",
        "fusion_mode": "gated_mlp",
        "hidden_dim": 16,
        "morpho_dim": 16,
        "num_classes": 3,
        "text_proj_dim": 20,
        "morpho_proj_dim": 12,
        "seed": 42,
    }
    meta_path = tmp_path / "gated_verifier.meta.json"
    meta_path.write_text(json.dumps(meta_sidecar, indent=2), encoding="utf-8")

    target_model = MorphoNLIVerifier(
        hidden_dim=16,
        morpho_dim=16,
        num_classes=3,
        dropout_prob=0.0,
        fusion_mode="gated_mlp",
        text_proj_dim=20,
        morpho_proj_dim=12,
        encoder=_TinyDummyEncoder(vocab_size=128, hidden_size=16),
    )
    assert target_model._weights_loaded is False

    out_json = tmp_path / "gated_eval.json"
    out_md = tmp_path / "gated_eval.md"
    result = evaluate_fever_checkpoint(
        checkpoint_path=str(ckpt_path),
        test_path=test_path,
        corpus_path=corpus_path,
        backbone_name="auto",
        output_json_path=str(out_json),
        output_report_path=str(out_md),
        batch_size=2,
        max_length=128,
        model_override=target_model,
        tokenizer_override=tokenizer,
    )

    assert target_model._weights_loaded is True
    assert result["backbone_name"] == "dummy-gated-backbone"
    assert result["checkpoint_verification"]["strict_load_ok"] is True
    assert result["checkpoint_verification"]["fusion_mode"] == "gated_mlp"
    assert result["checkpoint_verification"]["meta_sidecar"] == meta_sidecar
    assert result["checkpoint_verification"]["classifier_in_features"] == 32

    extractor = MorphologicalAffixExtractor()
    enc = tokenizer(
        [p["claim"] for p in pairs],
        [p["evidence"] for p in pairs],
        max_length=128,
        padding=True,
        truncation=True,
        return_tensors="pt",
    )
    target_model.eval()

    for bucket_key, modes in (
        ("ablation_results", CANONICAL_ABLATION_MODES),
        ("corrected_ablations", CORRECTED_ABLATION_MODES),
    ):
        for mode_name, mask_indices in modes:
            morph_rows = [
                extractor.extract_features(p["claim"], p["evidence"], mask_indices=mask_indices)
                for p in pairs
            ]
            morph_tensor = torch.tensor(morph_rows, dtype=torch.float32)
            with torch.no_grad():
                ref_logits = target_model.forward(
                    input_ids=enc["input_ids"],
                    attention_mask=enc["attention_mask"],
                    morpho_features=morph_tensor,
                )
                ref_probs = torch.softmax(ref_logits, dim=-1)
                ref_preds = ref_logits.argmax(dim=-1).tolist()

            mode_res = result[bucket_key][mode_name]
            cached_logits = torch.tensor(mode_res["logits"], dtype=torch.float32)
            cached_probs = torch.tensor(mode_res["probabilities"], dtype=torch.float32)
            assert float((cached_logits - ref_logits).abs().max().item()) < 1e-6
            assert float((cached_probs - ref_probs).abs().max().item()) < 1e-6
            assert mode_res["predicted_ids"] == ref_preds

    # Ablation sensitivity check: masking morphological cues shifts logits and degrades Text-Only accuracy
    full_res = result["ablation_results"]["Ours (Full Morpho Cross-Encoder)"]
    text_only_res = result["ablation_results"]["Text-Only (Zero Morpho Features)"]
    fst_res = result["ablation_results"]["- FST Root Analysis"]
    full_logits_t = torch.tensor(full_res["logits"], dtype=torch.float32)
    text_only_logits_t = torch.tensor(text_only_res["logits"], dtype=torch.float32)
    fst_logits_t = torch.tensor(fst_res["logits"], dtype=torch.float32)

    assert float((full_logits_t - text_only_logits_t).abs().max().item()) > 1e-3
    assert float((full_logits_t - fst_logits_t).abs().max().item()) > 1e-3
    assert text_only_res["accuracy"] < full_res["accuracy"]

    md_text = out_md.read_text(encoding="utf-8")
    assert "gated_mlp" in md_text
    assert "Fusion Mode" in md_text
    assert EMOJI_RE.search(md_text) is None


def test_offline_autoload_gated_mlp_without_model_override_and_sidecar_local_config(tmp_path, monkeypatch):
    import transformers

    test_path, corpus_path, test_rows, corpus_map = _write_synthetic_fever_files(tmp_path)
    pairs = prepare_nli_pairs(test_rows, corpus_map)
    tokenizer = _TinyDummyTokenizer(vocab_size=128)

    src_model = _build_deterministic_gated_mlp_model(
        test_pairs=pairs,
        tokenizer=tokenizer,
        hidden_dim=16,
        text_proj_dim=20,
        morpho_proj_dim=12,
        seed=55,
    )

    local_cfg_dir = tmp_path / "ours_backbone_config"
    local_cfg_dir.mkdir()
    (local_cfg_dir / "config.json").write_text('{"hidden_size": 16}', encoding="utf-8")

    ckpt_path = tmp_path / "autoload_gated.pt"
    torch.save(src_model.state_dict(), ckpt_path)
    sidecar = {
        "backbone_name": "MoritzLaurer/fake-mdeberta-v3",
        "local_config_dir": str(local_cfg_dir),
        "fusion_mode": "gated_mlp",
        "hidden_dim": 16,
        "morpho_dim": 16,
        "text_proj_dim": 20,
        "morpho_proj_dim": 12,
    }
    (tmp_path / "autoload_gated.meta.json").write_text(json.dumps(sidecar), encoding="utf-8")

    config_calls: List[Tuple[str, Dict[str, Any]]] = []
    tokenizer_calls: List[Tuple[str, Dict[str, Any]]] = []

    class FakeAutoConfig:
        @staticmethod
        def from_pretrained(name: str, **kwargs: Any) -> SimpleNamespace:
            config_calls.append((name, dict(kwargs)))
            return SimpleNamespace(hidden_size=16)

    class FakeAutoModel:
        @staticmethod
        def from_pretrained(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("AutoModel.from_pretrained must NOT be called")

        @staticmethod
        def from_config(cfg: Any) -> nn.Module:
            return _TinyDummyEncoder(vocab_size=128, hidden_size=int(cfg.hidden_size))

    class FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(name: str, **kwargs: Any) -> _TinyDummyTokenizer:
            tokenizer_calls.append((name, dict(kwargs)))
            return _TinyDummyTokenizer(vocab_size=128)

    monkeypatch.setattr(transformers, "AutoConfig", FakeAutoConfig)
    monkeypatch.setattr(transformers, "AutoModel", FakeAutoModel)
    monkeypatch.setattr(transformers, "AutoTokenizer", FakeAutoTokenizer)

    res = evaluate_fever_checkpoint(
        checkpoint_path=str(ckpt_path),
        test_path=test_path,
        corpus_path=corpus_path,
        backbone_name="auto",
        output_json_path="",
        output_report_path="",
        batch_size=2,
        max_length=128,
        model_override=None,
        tokenizer_override=None,
    )

    assert config_calls == [(str(local_cfg_dir), {"local_files_only": True})]
    assert tokenizer_calls == [(str(local_cfg_dir), {"local_files_only": True})]
    assert res["backbone_name"] == "MoritzLaurer/fake-mdeberta-v3"
    assert res["checkpoint_verification"]["strict_load_ok"] is True
    assert res["checkpoint_verification"]["fusion_mode"] == "gated_mlp"
    assert res["checkpoint_verification"]["classifier_in_features"] == 32
    assert res["checkpoint_verification"]["text_proj_dim"] == 20
    assert res["checkpoint_verification"]["morpho_proj_dim"] == 12

    # Also verify pure-.pt auto-detection WITHOUT a .meta.json sidecar
    ckpt_no_sidecar = tmp_path / "no_sidecar_gated.pt"
    torch.save(src_model.state_dict(), ckpt_no_sidecar)
    config_calls.clear()
    tokenizer_calls.clear()

    res_no_sidecar = evaluate_fever_checkpoint(
        checkpoint_path=str(ckpt_no_sidecar),
        test_path=test_path,
        corpus_path=corpus_path,
        backbone_name="fake/no-sidecar-gated",
        output_json_path="",
        output_report_path="",
        batch_size=2,
        max_length=128,
        model_override=None,
        tokenizer_override=None,
    )
    assert config_calls == [("fake/no-sidecar-gated", {"local_files_only": True})]
    assert tokenizer_calls == [("fake/no-sidecar-gated", {"local_files_only": True})]
    assert res_no_sidecar["checkpoint_verification"]["strict_load_ok"] is True
    assert res_no_sidecar["checkpoint_verification"]["fusion_mode"] == "gated_mlp"
    assert res_no_sidecar["checkpoint_verification"]["meta_sidecar"] == {}

    # Loading a gated_mlp checkpoint into a linear model must fail with RuntimeError
    linear_model = _build_deterministic_dummy_model(hidden_dim=16, seed=11)
    with pytest.raises(RuntimeError):
        load_morpho_verifier_checkpoint(linear_model, str(ckpt_no_sidecar))


