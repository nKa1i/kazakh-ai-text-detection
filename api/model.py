# -*- coding: utf-8 -*-
"""Lazy-loading legacy KazRoBERTa checkpoint wrapper for FastAPI /predict and /explain."""

from __future__ import annotations

import os
import unicodedata
from typing import Any, Dict, Optional

try:
    from api import fst_analyzer
except ImportError:
    import fst_analyzer  # type: ignore[no-redef]

LABEL_MAP = {0: "human", 1: "ai"}

pure_tokenizer: Any = None
pure_model: Any = None
pure_explainer: Any = None
fst_tokenizer: Any = None
fst_model: Any = None
fst_explainer: Any = None
_MODELS_LOADED = False


def _resolve_model_paths() -> tuple[str, str]:
    pure_default = "/model_pure" if os.path.exists("/model_pure") else "models/pure_native_KazRoBERTa"
    fst_default = "/model_fst" if os.path.exists("/model_fst") else "models/fst_native_KazRoBERTa"
    pure_path = os.environ.get("MODEL_PATH_PURE", os.environ.get("MODEL_PATH", pure_default))
    fst_path = os.environ.get("MODEL_PATH_FST", fst_default)
    return pure_path, fst_path


def _ensure_models_loaded() -> None:
    """Lazily initializes transformer checkpoints on first inference request."""
    global pure_tokenizer, pure_model, pure_explainer
    global fst_tokenizer, fst_model, fst_explainer
    global _MODELS_LOADED

    if _MODELS_LOADED and pure_model is not None and pure_tokenizer is not None:
        return

    pure_path, fst_path = _resolve_model_paths()
    if not os.path.exists(pure_path):
        raise RuntimeError(
            f"Legacy KazRoBERTa weights not found at '{pure_path}'. "
            "Set MODEL_PATH_PURE or use the ONNX /v1/analyze endpoint."
        )

    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        from transformers_interpret import SequenceClassificationExplainer
    except ImportError as exc:
        raise RuntimeError(f"Required transformer dependencies are unavailable: {exc}") from exc

    try:
        pure_tokenizer = AutoTokenizer.from_pretrained(pure_path)
        pure_model = AutoModelForSequenceClassification.from_pretrained(pure_path)
        pure_model.config.id2label = {0: "human", 1: "ai"}
        pure_model.config.label2id = {"human": 0, "ai": 1}
        pure_model.eval()
        pure_explainer = SequenceClassificationExplainer(pure_model, pure_tokenizer)
    except Exception as exc:
        raise RuntimeError(f"Failed to load Pure model from '{pure_path}': {exc}") from exc

    if os.path.exists(fst_path):
        try:
            fst_tokenizer = AutoTokenizer.from_pretrained(fst_path)
            fst_model = AutoModelForSequenceClassification.from_pretrained(fst_path)
            fst_model.config.id2label = {0: "human", 1: "ai"}
            fst_model.config.label2id = {"human": 0, "ai": 1}
            fst_model.eval()
            fst_explainer = SequenceClassificationExplainer(fst_model, fst_tokenizer)
        except Exception:
            fst_model = None
            fst_tokenizer = None
            fst_explainer = None

    _MODELS_LOADED = True


def predict(text: str, mode: str = "pure") -> Dict[str, Any]:
    """Tokenizes text, runs inference, and returns label + confidence."""
    _ensure_models_loaded()
    import torch

    active_model = pure_model
    active_tokenizer = pure_tokenizer

    if mode == "fst" and fst_model is not None:
        active_model = fst_model
        active_tokenizer = fst_tokenizer
        text = fst_analyzer.analyze_and_segment(text)

    inputs = active_tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=512,
    )

    with torch.no_grad():
        outputs = active_model(**inputs)

    probabilities = torch.softmax(outputs.logits, dim=1)[0]
    predicted_class_id = int(torch.argmax(probabilities).item())
    confidence = float(probabilities[predicted_class_id].item())

    return {
        "label": LABEL_MAP.get(predicted_class_id, "unknown"),
        "confidence": confidence,
    }


def explain(text: str, mode: str = "pure") -> str:
    """Returns HTML highlighting token attributions based on integrated gradients."""
    _ensure_models_loaded()

    active_explainer = pure_explainer
    active_tokenizer = pure_tokenizer

    if mode == "fst" and fst_explainer is not None:
        active_explainer = fst_explainer
        active_tokenizer = fst_tokenizer
        text = fst_analyzer.analyze_and_segment(text)

    word_attributions = active_explainer(text)
    if not word_attributions:
        return "<p>No attribution data.</p>"

    scores = [abs(score) for _, score in word_attributions]
    max_score = max(scores) if max(scores) > 0 else 1.0
    threshold = 0.4 * max_score

    spans = []
    for word, score in word_attributions:
        if word in ("[CLS]", "[SEP]", "<s>", "</s>", "[PAD]"):
            continue
        word = active_tokenizer.convert_tokens_to_string([word]).strip()
        if not word:
            continue
        if all(
            ord(c) in (0xFFFD, 0xFE0F, 0x200D, 0x200B, 0x200C)
            or unicodedata.category(c) in ("Cc", "Cf")
            for c in word
        ):
            continue
        intensity = min(abs(score) / max_score, 1.0)

        if abs(score) < threshold:
            spans.append(
                f'<span style="padding: 1px 3px; margin: 1px; display: inline-block; font-size: 14px;">{word}</span>'
            )
        else:
            adjusted = score if active_explainer.predicted_class_index == 0 else -score
            if adjusted > 0:
                r, g, b = int(60 - 60 * intensity), int(180 * intensity + 60), int(60 - 60 * intensity)
            else:
                r, g, b = int(180 * intensity + 60), int(60 - 60 * intensity), int(60 - 60 * intensity)

            alpha = 0.2 + 0.7 * intensity
            style = (
                f"background-color: rgba({r},{g},{b},{alpha:.2f}); "
                "border-radius: 3px; padding: 1px 3px; margin: 1px; "
                "display: inline-block; font-size: 14px;"
            )
            spans.append(f'<span style="{style}">{word}</span>')

    evidence = []
    for word, score in word_attributions:
        decoded = active_tokenizer.convert_tokens_to_string([word]).strip()
        if not decoded or abs(score) < threshold:
            continue
        if all(
            ord(c) in (0xFFFD, 0xFE0F, 0x200D, 0x200B, 0x200C)
            or unicodedata.category(c) in ("Cc", "Cf")
            for c in decoded
        ):
            continue
        adjusted = score if active_explainer.predicted_class_index == 0 else -score
        evidence.append((decoded, adjusted, abs(score) / max_score))

    evidence.sort(key=lambda x: x[2], reverse=True)

    evidence_rows = ""
    for word, adjusted, weight in evidence:
        direction = "HUMAN" if adjusted > 0 else "AI"
        bar_color = "rgba(60,200,60,0.7)" if adjusted > 0 else "rgba(200,60,60,0.7)"
        bar_width = int(weight * 120)
        evidence_rows += (
            "<tr>"
            f'<td style="padding: 3px 8px; font-size:13px;">{word}</td>'
            f'<td style="padding: 3px 8px; font-size:13px; color: {"#6f6" if adjusted > 0 else "#f66"};">{direction}</td>'
            '<td style="padding: 3px 8px;">'
            f'<div style="width:{bar_width}px; height:10px; background:{bar_color}; border-radius:3px;"></div>'
            "</td>"
            "</tr>"
        )

    evidence_table = (
        '<table style="margin-top:10px; border-collapse:collapse; width:100%;">'
        '<tr><th style="text-align:left; padding:3px 8px; font-size:12px; opacity:0.6;">Token</th>'
        '<th style="text-align:left; padding:3px 8px; font-size:12px; opacity:0.6;">Signal</th>'
        '<th style="text-align:left; padding:3px 8px; font-size:12px; opacity:0.6;">Weight</th></tr>'
        + evidence_rows
        + "</table>"
    )

    return (
        '<div style="line-height: 2.2; padding: 8px;">'
        + " ".join(spans)
        + '<hr style="opacity:0.2; margin:12px 0;">'
        + '<small style="opacity:0.6;">Key evidence (sorted by influence)</small>'
        + evidence_table
        + "</div>"
    )
