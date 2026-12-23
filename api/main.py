# -*- coding: utf-8 -*-
"""FastAPI Production Service for Kazakh AI-Text Detection, FST Lexicon Hot-Reload & Verification."""

import json
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

try:
    if __package__:
        from api import model
    else:
        import model
except Exception as e:
    print(f"Model initialization skipped/failed: {e}")
    model = None

try:
    from consensus_engine import ConsensusEngine
    consensus_engine = ConsensusEngine()
except ImportError:
    consensus_engine = None

from models.document_detector import ONNXDualStreamDetector
from models.domain_calibrator import DomainCalibrator, SUPPORTED_DOMAINS

if not hasattr(DomainCalibrator, "SUPPORTED_DOMAINS"):
    DomainCalibrator.SUPPORTED_DOMAINS = SUPPORTED_DOMAINS

# Ensure reload_discovered_lexicon is available on ONNXDualStreamDetector
if not hasattr(ONNXDualStreamDetector, "reload_discovered_lexicon"):
    ONNXDualStreamDetector.reload_discovered_lexicon = ONNXDualStreamDetector.reload_lexicon

app = FastAPI(title="KazRoBERTa AI-Text Detector API")

_DUAL_STREAM_DETECTOR: Optional[ONNXDualStreamDetector] = None
_DOMAIN_CALIBRATOR: Optional[DomainCalibrator] = None
_WORD_RE = re.compile(r"[а-яёәіңғүұқөһА-ЯЁӘІҢҒҮҰҚӨҺa-zA-Z0-9\-]+", re.UNICODE)


def get_dual_stream_detector() -> ONNXDualStreamDetector:
    global _DUAL_STREAM_DETECTOR
    if _DUAL_STREAM_DETECTOR is None:
        _DUAL_STREAM_DETECTOR = ONNXDualStreamDetector()
    return _DUAL_STREAM_DETECTOR


def get_domain_calibrator() -> DomainCalibrator:
    global _DOMAIN_CALIBRATOR
    if _DOMAIN_CALIBRATOR is None:
        _DOMAIN_CALIBRATOR = DomainCalibrator()
    return _DOMAIN_CALIBRATOR


def _resolve_fst_overlay(detector: ONNXDualStreamDetector) -> Optional[Any]:
    """Resolves the active FST overlay across fallback_detector, morpheme_tokenizer, and profiler."""
    if detector.fallback_detector is not None and hasattr(detector.fallback_detector, "fst"):
        return detector.fallback_detector.fst
    if detector.morpheme_tokenizer is not None and hasattr(detector.morpheme_tokenizer, "fst"):
        return detector.morpheme_tokenizer.fst
    if getattr(detector, "profiler", None) is not None and hasattr(detector.profiler, "fst"):
        return detector.profiler.fst
    return None


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, description="The text to analyze")
    mode: str = Field("pure", description="The mode to run: pure or fst")


class PredictResponse(BaseModel):
    label: str
    confidence: float


class ExplainResponse(BaseModel):
    label: str
    confidence: float
    html: str


class VerificationRequest(BaseModel):
    text: str
    telemetry: Optional[Dict[str, Any]] = None


class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=1, description="The Kazakh text document to analyze")
    domain: str = Field("news", description="Functional genre key (e.g. news, academic, social_casual)")


class AnalyzeResponse(BaseModel):
    document_ai_probability: float
    verdict: str
    calibrated_threshold: float
    mean_dynamic_gate: float
    morphological_stream_weight: float
    domain: str
    generator_profile: Dict[str, Any]
    discovered_roots_matched: List[str]
    active_discovered_lexicon_size: int


class LexiconReloadRequest(BaseModel):
    lexicon_path: Optional[str] = Field(None, description="Optional custom path to discovered_lexicon.json")


class LexiconStatusResponse(BaseModel):
    active_root_count: int
    promoted_roots: List[str]
    pending_buffer_size: int
    latest_evaluation_delta: Dict[str, Any]


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict_endpoint(request: PredictRequest):
    if not request.text.strip():
        raise HTTPException(status_code=422, detail="Text cannot be empty")
    if model is None:
        raise HTTPException(status_code=503, detail="Model unavailable")
    try:
        return model.predict(request.text, request.mode)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/explain", response_model=ExplainResponse)
def explain_endpoint(request: PredictRequest):
    if not request.text.strip():
        raise HTTPException(status_code=422, detail="Text cannot be empty")
    if model is None:
        raise HTTPException(status_code=503, detail="Model unavailable")
    try:
        result = model.predict(request.text, request.mode)
        result["html"] = model.explain(request.text, request.mode)
        return result
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/v1/verify")
def verify_content(req: VerificationRequest):
    if consensus_engine is None:
        raise HTTPException(status_code=503, detail="Consensus engine unavailable")
    t0 = time.time()
    result = consensus_engine.evaluate(req.text, req.telemetry, layer1_score=0.10)
    result["processing_time_ms"] = round((time.time() - t0) * 1000, 2)
    return result


@app.post("/v1/analyze", response_model=AnalyzeResponse)
def analyze_document_endpoint(req: AnalyzeRequest):
    clean_text = req.text.strip()
    if not clean_text:
        raise HTTPException(status_code=422, detail="Text cannot be empty")

    detector = get_dual_stream_detector()
    calibrator = get_domain_calibrator()
    res = detector.predict_document(clean_text)

    chunks = getattr(res, "chunks", []) or []
    if chunks:
        mean_gate = round(sum(float(getattr(c, "gate_value", 0.5)) for c in chunks) / len(chunks), 4)
    else:
        mean_gate = 0.5
    morph_weight = round(1.0 - mean_gate, 4)

    fst_overlay = _resolve_fst_overlay(detector)
    custom_lex: Dict[str, Any] = getattr(fst_overlay, "custom_lexicon", {}) if fst_overlay is not None else {}
    matched_roots: List[str] = []
    if fst_overlay is not None and custom_lex:
        seg_text = fst_overlay.analyze_and_segment(clean_text)
        seg_tokens = {t.strip(".,!?;:\"'()[]«»—–").lower() for t in seg_text.split()}
        raw_tokens = {w.lower() for w in _WORD_RE.findall(clean_text)}
        for root_key in sorted(custom_lex.keys()):
            if root_key in seg_tokens or any(tok.startswith(root_key) for tok in raw_tokens):
                matched_roots.append(root_key)

    domain_key = req.domain if req.domain in getattr(calibrator, "SUPPORTED_DOMAINS", SUPPORTED_DOMAINS) else "news"
    tau = float(getattr(detector, "calibrated_threshold", 0.9980))

    verdict_map = {
        "Authentic Human": "Human-Written",
        "Partially AI / Hybrid": "Mixed / Collaboratively Edited",
        "Machine-Generated": "Machine-Generated",
    }
    final_verdict = verdict_map.get(str(res.verdict), str(res.verdict))

    return AnalyzeResponse(
        document_ai_probability=round(float(res.document_ai_probability), 4),
        verdict=final_verdict,
        calibrated_threshold=tau,
        mean_dynamic_gate=mean_gate,
        morphological_stream_weight=morph_weight,
        domain=domain_key,
        generator_profile=getattr(res, "generator_profile", {}) or {},
        discovered_roots_matched=matched_roots,
        active_discovered_lexicon_size=len(custom_lex),
    )


def _build_lexicon_status(detector: ONNXDualStreamDetector) -> LexiconStatusResponse:
    fst_overlay = _resolve_fst_overlay(detector)
    custom_lex: Dict[str, Any] = getattr(fst_overlay, "custom_lexicon", {}) if fst_overlay is not None else {}
    promoted_roots = sorted(list(custom_lex.keys()))

    buffer_path = os.path.join(_PROJECT_ROOT, "data", "sentinel_buffer.json")
    pending_count = 0
    if os.path.isfile(buffer_path):
        try:
            with open(buffer_path, "r", encoding="utf-8") as f:
                buf_data = json.load(f)
                cands = buf_data.get("candidates", buf_data) if isinstance(buf_data, dict) else {}
                if isinstance(cands, dict):
                    pending_count = len(cands)
        except Exception:
            pending_count = 0

    eval_path = os.path.join(_PROJECT_ROOT, "data", "continuous_learning_eval.json")
    eval_delta: Dict[str, Any] = {}
    if os.path.isfile(eval_path):
        try:
            with open(eval_path, "r", encoding="utf-8") as f:
                eval_json = json.load(f)
                if isinstance(eval_json, dict):
                    eval_delta = eval_json.get("social_corpus_delta", {})
        except Exception:
            eval_delta = {}

    return LexiconStatusResponse(
        active_root_count=len(promoted_roots),
        promoted_roots=promoted_roots,
        pending_buffer_size=pending_count,
        latest_evaluation_delta=eval_delta,
    )


@app.get("/v1/lexicon/status", response_model=LexiconStatusResponse)
def lexicon_status_endpoint():
    detector = get_dual_stream_detector()
    return _build_lexicon_status(detector)


@app.post("/v1/lexicon/reload", response_model=LexiconStatusResponse)
def lexicon_reload_endpoint(req: Optional[LexiconReloadRequest] = None):
    detector = get_dual_stream_detector()
    target_path = req.lexicon_path if (req is not None and req.lexicon_path) else None
    if hasattr(detector, "reload_discovered_lexicon"):
        detector.reload_discovered_lexicon(target_path)
    elif hasattr(detector, "reload_lexicon"):
        detector.reload_lexicon(target_path)
    return _build_lexicon_status(detector)
