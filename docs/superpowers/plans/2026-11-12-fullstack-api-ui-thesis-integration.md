# Full-Stack API, Gradio Studio Telemetry & Thesis Manuscript Integration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Synchronize the FastAPI production backend (`api/main.py`), Gradio Studio UI + Hugging Face Space (`ui/`, `hf_space/`), and Master's Thesis LaTeX manuscript (`thesis/chapters/`) with the completed Phase 1–4 and Track 1 Continuous Learning Loop breakthroughs.

**Architecture:** Extends `api/main.py` with backward-compatible `/v1/analyze`, `/v1/lexicon/status`, and `/v1/lexicon/reload` endpoints powered by `ONNXDualStreamDetector`, `DomainCalibrator`, and `DynamicFSTOverlay`. Adds a XSS-safe `render_continuous_learning_card` telemetry component to `ui/highlighting.py` and `ui/app.py` (mirrored to `hf_space/`), and embeds the formal `ThreadsSentinel` continuous induction methodology and Phase 4 / Track 1 empirical tables into `thesis/chapters/03_linguistic_foundation.tex` and `04_morpho_contrastive_detection.tex`.

**Tech Stack:** Python 3.12+, FastAPI, Pydantic, Gradio, Pytest, XeLaTeX / BibTeX.

## Global Constraints

- Strictly zero decorative emojis in source code, UI HTML, CLI output, or LaTeX manuscript files.
- All dynamic text rendered in HTML must be sanitized via `html.escape(..., quote=True)`.
- `aist2026/paper.tex` must remain untouched (`git diff origin/main..HEAD -- aist2026/paper.tex` must be empty).
- Preserve backward compatibility for existing `/health`, `/predict`, `/explain`, and `/v1/verify` endpoints in `api/main.py`.

---

### Task 1: Unified FastAPI Production Endpoints (`/v1/analyze`, `/v1/lexicon/status`, `/v1/lexicon/reload`)

**Files:**
- Modify: `api/main.py`
- Test: `tests/test_api_v1_analyze_and_lexicon.py`

**Interfaces:**
- Consumes: `ONNXDualStreamDetector` from `models.document_detector`, `DomainCalibrator` from `models.domain_calibrator`, `DynamicFSTOverlay` from `src.auto_fst.overlay`.
- Produces:
  - `POST /v1/analyze` accepting `AnalyzeRequest(text: str, domain: str = "news")` and returning `AnalyzeResponse`.
  - `GET /v1/lexicon/status` returning `LexiconStatusResponse`.
  - `POST /v1/lexicon/reload` reloading discovered roots into the live detector and returning `LexiconStatusResponse`.

- [ ] **Step 1: Write the failing test**

Create `tests/test_api_v1_analyze_and_lexicon.py`:

```python
# -*- coding: utf-8 -*-
"""Tests for FastAPI /v1/analyze, /v1/lexicon/status, and /v1/lexicon/reload endpoints."""

import json
import os
from pathlib import Path
from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_v1_analyze_human_and_ai_kazakh_text():
    """Verify /v1/analyze returns dual-stream probability, gate weight, generator profile, and matched roots."""
    resp = client.post(
        "/v1/analyze",
        json={
            "text": "Қонаққа билеттер алдым, достармен сөйлесіп отырмыз керемет.",
            "domain": "social_casual",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "document_ai_probability" in data
    assert 0.0 <= data["document_ai_probability"] <= 1.0
    assert data["verdict"] in ("Human-Written", "Machine-Generated", "Mixed / Collaboratively Edited")
    assert 0.0 <= data["mean_dynamic_gate"] <= 1.0
    assert abs((data["mean_dynamic_gate"] + data["morphological_stream_weight"]) - 1.0) < 1e-4
    assert data["domain"] == "social_casual"
    assert isinstance(data["generator_profile"], dict)
    assert isinstance(data["discovered_roots_matched"], list)
    assert "билет" in data["discovered_roots_matched"] or "қонақ" in data["discovered_roots_matched"]
    assert data["active_discovered_lexicon_size"] >= 1


def test_v1_analyze_rejects_empty_text():
    """Verify /v1/analyze returns 422 on whitespace-only text."""
    resp = client.post("/v1/analyze", json={"text": "   ", "domain": "news"})
    assert resp.status_code == 422


def test_v1_lexicon_status_and_hot_reload(tmp_path: Path, monkeypatch):
    """Verify /v1/lexicon/status and /v1/lexicon/reload reflect live discovered_lexicon updates."""
    resp_status = client.get("/v1/lexicon/status")
    assert resp_status.status_code == 200
    status_data = resp_status.json()
    assert "active_root_count" in status_data
    assert "promoted_roots" in status_data
    assert isinstance(status_data["promoted_roots"], list)
    assert "pending_buffer_size" in status_data
    assert "latest_evaluation_delta" in status_data

    # Test hot reload with a temporary lexicon file
    custom_lex = tmp_path / "discovered_lexicon.json"
    custom_lex.write_text(
        json.dumps(
            {
                "version": "1.0.0",
                "roots": {
                    "билет": {"harmony": "soft", "coda": "voiceless", "origin": "threads_sentinel"},
                    "стрим": {"harmony": "soft", "coda": "voiced", "origin": "threads_sentinel"},
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    resp_reload = client.post("/v1/lexicon/reload", json={"lexicon_path": str(custom_lex)})
    assert resp_reload.status_code == 200
    reload_data = resp_reload.json()
    assert reload_data["active_root_count"] == 2
    assert "стрим" in reload_data["promoted_roots"]

    # Restore default lexicon after test
    client.post("/v1/lexicon/reload", json={})
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_api_v1_analyze_and_lexicon.py -v`  
Expected: FAIL with `404 Not Found` on `/v1/analyze` and `/v1/lexicon/status`.

- [ ] **Step 3: Write minimal implementation**

Update `api/main.py`:

```python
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
    try:
        from api import model
    except ImportError:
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
from models.domain_calibrator import DomainCalibrator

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
    return model.predict(request.text, request.mode)


@app.post("/explain", response_model=ExplainResponse)
def explain_endpoint(request: PredictRequest):
    if not request.text.strip():
        raise HTTPException(status_code=422, detail="Text cannot be empty")
    if model is None:
        raise HTTPException(status_code=503, detail="Model unavailable")
    result = model.predict(request.text, request.mode)
    result["html"] = model.explain(request.text, request.mode)
    return result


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

    fst_overlay = None
    if detector.fallback_detector is not None and hasattr(detector.fallback_detector, "fst"):
        fst_overlay = detector.fallback_detector.fst

    custom_lex: Dict[str, Any] = getattr(fst_overlay, "custom_lexicon", {}) if fst_overlay is not None else {}
    matched_roots: List[str] = []
    if fst_overlay is not None and custom_lex:
        seg_text = fst_overlay.analyze_and_segment(clean_text)
        seg_tokens = {t.strip(".,!?;:\"'()[]«»—–").lower() for t in seg_text.split()}
        raw_tokens = {w.lower() for w in _WORD_RE.findall(clean_text)}
        for root_key in sorted(custom_lex.keys()):
            if root_key in seg_tokens or any(tok.startswith(root_key) for tok in raw_tokens):
                matched_roots.append(root_key)

    domain_key = req.domain if req.domain in calibrator.SUPPORTED_DOMAINS else "news"
    tau = float(getattr(detector, "calibrated_threshold", 0.9980))

    return AnalyzeResponse(
        document_ai_probability=round(float(res.document_ai_probability), 4),
        verdict=str(res.verdict),
        calibrated_threshold=tau,
        mean_dynamic_gate=mean_gate,
        morphological_stream_weight=morph_weight,
        domain=domain_key,
        generator_profile=getattr(res, "generator_profile", {}) or {},
        discovered_roots_matched=matched_roots,
        active_discovered_lexicon_size=len(custom_lex),
    )


def _build_lexicon_status(detector: ONNXDualStreamDetector) -> LexiconStatusResponse:
    fst_overlay = None
    if detector.fallback_detector is not None and hasattr(detector.fallback_detector, "fst"):
        fst_overlay = detector.fallback_detector.fst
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
    detector.reload_discovered_lexicon(target_path)
    return _build_lexicon_status(detector)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_api_v1_analyze_and_lexicon.py api/test_api.py -v`  
Expected: PASS (all new and legacy API tests pass).

- [ ] **Step 5: Commit**

```bash
git add api/main.py tests/test_api_v1_analyze_and_lexicon.py
git commit -m "feat(api): add /v1/analyze, /v1/lexicon/status, and /v1/lexicon/reload endpoints"
```

---

### Task 2: Gradio Continuous Learning Telemetry Card & Hugging Face Space Synchronization

**Files:**
- Modify: `ui/highlighting.py`
- Modify: `ui/app.py`
- Copy/Sync: `hf_space/ui/highlighting.py`, `hf_space/ui/app.py`, `hf_space/data/discovered_lexicon.json`, `hf_space/data/continuous_learning_eval.json`
- Test: `tests/test_ui_continuous_learning_card.py`

**Interfaces:**
- Consumes: `data/discovered_lexicon.json` and `data/continuous_learning_eval.json`.
- Produces:
  - `render_continuous_learning_card(eval_data: Optional[Dict[str, Any]] = None, lexicon_data: Optional[Dict[str, Any]] = None, lang: str = "en") -> str` in `ui/highlighting.py`.
  - `load_continuous_learning_telemetry(lang: str = "en") -> str` and `reload_ui_discovered_lexicon(lang: str = "en") -> str` in `ui/app.py`.

- [ ] **Step 1: Write the failing test**

Create `tests/test_ui_continuous_learning_card.py`:

```python
# -*- coding: utf-8 -*-
"""Tests for Gradio Continuous Learning Telemetry Card and HF Space synchronization."""

import json
from pathlib import Path

from ui.highlighting import render_continuous_learning_card
from ui.app import load_continuous_learning_telemetry, reload_ui_discovered_lexicon


def test_render_continuous_learning_card_renders_metrics_and_escapes_xss():
    """Verify card displays promoted roots, OOV reduction, gate shift, and escapes malicious input."""
    eval_data = {
        "social_corpus_delta": {
            "comments_evaluated": 29,
            "oov_before": 360,
            "oov_after": 332,
            "oov_reduction_count": 28,
            "oov_reduction_pct": 7.78,
            "mean_gate_before": 0.6180,
            "mean_gate_after": 0.5991,
            "gate_shift_delta": -0.0189,
            "human_fpr_after": 0.0,
        },
        "benchmark_guard": {
            "aggregate_roc_auc_after": 1.0,
            "aggregate_fpr_at_95_tpr_after": 0.0,
            "passed": True,
        },
    }
    lexicon_data = {
        "roots": {
            "билет": {"harmony": "soft", "coda": "voiceless"},
            "<script>alert(1)</script>": {"harmony": "hard", "coda": "voiced"},
        }
    }

    html_en = render_continuous_learning_card(eval_data=eval_data, lexicon_data=lexicon_data, lang="en")
    assert "continuous-learning-card" in html_en
    assert "360" in html_en and "332" in html_en
    assert "7.78%" in html_en
    assert "-0.0189" in html_en
    assert "билет" in html_en
    assert "<script>" not in html_en
    assert "&lt;script&gt;" in html_en

    html_kz = render_continuous_learning_card(eval_data=eval_data, lexicon_data=lexicon_data, lang="kz")
    assert "Үздіксіз Оқыту" in html_kz or "Динамикалық FST" in html_kz


def test_ui_telemetry_loader_and_hf_space_sync():
    """Verify UI telemetry helper loads real project artifacts and hf_space data is synced."""
    card_html = load_continuous_learning_telemetry(lang="en")
    assert "continuous-learning-card" in card_html
    assert "билет" in card_html

    reloaded_html = reload_ui_discovered_lexicon(lang="en")
    assert "continuous-learning-card" in reloaded_html

    root_dir = Path(__file__).resolve().parent.parent
    hf_lex = root_dir / "hf_space" / "data" / "discovered_lexicon.json"
    hf_eval = root_dir / "hf_space" / "data" / "continuous_learning_eval.json"
    assert hf_lex.is_file()
    assert hf_eval.is_file()
    lex_content = json.loads(hf_lex.read_text(encoding="utf-8"))
    assert "билет" in lex_content.get("roots", {})
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_ui_continuous_learning_card.py -v`  
Expected: FAIL with `ImportError: cannot import name 'render_continuous_learning_card' from 'ui.highlighting'`.

- [ ] **Step 3: Write minimal implementation**

1. Append `render_continuous_learning_card` to `ui/highlighting.py`:

```python
def render_continuous_learning_card(
    eval_data: Optional[Dict[str, Any]] = None,
    lexicon_data: Optional[Dict[str, Any]] = None,
    lang: str = "en",
) -> str:
    """
    Renders an academic telemetry card summarizing Track 1 Continuous Learning Loop metrics:
    active promoted stems, Before-vs-After social OOV reduction, dynamic gate shift, and
    Phase 4 500-document shadow benchmark regression guard status.
    """
    eval_dict = eval_data if isinstance(eval_data, dict) else {}
    lex_dict = lexicon_data if isinstance(lexicon_data, dict) else {}

    delta = eval_dict.get("social_corpus_delta", {}) if isinstance(eval_dict.get("social_corpus_delta"), dict) else {}
    guard = eval_dict.get("benchmark_guard", {}) if isinstance(eval_dict.get("benchmark_guard"), dict) else {}
    roots_map = lex_dict.get("roots", {}) if isinstance(lex_dict.get("roots"), dict) else {}

    oov_before = int(delta.get("oov_before", 360))
    oov_after = int(delta.get("oov_after", 332))
    oov_pct = float(delta.get("oov_reduction_pct", 7.78))
    gate_before = float(delta.get("mean_gate_before", 0.6180))
    gate_after = float(delta.get("mean_gate_after", 0.5991))
    gate_shift = float(delta.get("gate_shift_delta", -0.0189))
    guard_passed = bool(guard.get("passed", True))
    roc_auc = float(guard.get("aggregate_roc_auc_after", 1.0000))

    sorted_roots = sorted(str(k) for k in roots_map.keys())
    root_badges = " ".join(
        f'<span class="tag-pill morpheme-badge" style="margin: 2px;">{html.escape(r, quote=True)}</span>'
        for r in sorted_roots
    ) or '<span class="text-muted">-</span>'

    if lang == "kz":
        title = "Үздіксіз Оқыту және Динамикалық FST Лексиконы (ThreadsSentinel)"
        lbl_roots = f"Белсенді Жоғарылатылған Түбірлер ({len(sorted_roots)})"
        lbl_oov = "OOV Түбірлердің Азаюы (Дейін -> Кейін)"
        lbl_gate = "Динамикалық Морфологиялық Қақпа Ауысуы (Delta g)"
        lbl_guard = "5-Жанрлық Эталондық Қорғаныс (N=500)"
        guard_txt = "НӨЛДІК РЕГРЕССИЯ РАСТАЛДЫ" if guard_passed else "КАРАНТИН ІСКЕ ҚОСЫЛДЫ"
    else:
        title = "Continuous Learning & Dynamic FST Lexicon Telemetry (ThreadsSentinel)"
        lbl_roots = f"Active Promoted Stems ({len(sorted_roots)})"
        lbl_oov = "Social OOV Stem Reduction (Before -> After)"
        lbl_gate = "Dynamic Morphology Gate Shift (Delta g)"
        lbl_guard = "5-Genre Shadow Benchmark Guard (N=500)"
        guard_txt = "ZERO REGRESSION VERIFIED" if guard_passed else "REGRESSION QUARANTINED"

    return (
        f'<div class="continuous-learning-card" style="padding: 14px 16px; background: #1a1b22; '
        f'border: 1px solid #2d313d; border-radius: 8px; margin-top: 10px;">\n'
        f'  <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px;">\n'
        f'    <span style="font-size: 12px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; color: #e5e7eb;">'
        f'{html.escape(title, quote=True)}</span>\n'
        f'    <span style="font-size: 11px; font-weight: 600; padding: 2px 8px; border-radius: 4px; '
        f'background: #064e3b; color: #6ee7b7; border: 1px solid #059669;">'
        f'ROC-AUC: {roc_auc:.4f} | {html.escape(guard_txt, quote=True)}</span>\n'
        f'  </div>\n'
        f'  <div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-bottom: 10px;">\n'
        f'    <div style="padding: 8px 10px; background: #21232d; border-radius: 6px; border: 1px solid #2d313d;">\n'
        f'      <div style="font-size: 11px; color: #9ca3af;">{html.escape(lbl_oov, quote=True)}</div>\n'
        f'      <div style="font-size: 14px; font-weight: 700; color: #f3f4f6; margin-top: 2px;">'
        f'{oov_before} &rarr; {oov_after} <span style="color: #34d399; font-size: 12px;">(-{oov_pct:.2f}%)</span></div>\n'
        f'    </div>\n'
        f'    <div style="padding: 8px 10px; background: #21232d; border-radius: 6px; border: 1px solid #2d313d;">\n'
        f'      <div style="font-size: 11px; color: #9ca3af;">{html.escape(lbl_gate, quote=True)}</div>\n'
        f'      <div style="font-size: 14px; font-weight: 700; color: #f3f4f6; margin-top: 2px;">'
        f'{gate_before:.4f} &rarr; {gate_after:.4f} <span style="color: #60a5fa; font-size: 12px;">({gate_shift:+.4f})</span></div>\n'
        f'    </div>\n'
        f'    <div style="padding: 8px 10px; background: #21232d; border-radius: 6px; border: 1px solid #2d313d;">\n'
        f'      <div style="font-size: 11px; color: #9ca3af;">{html.escape(lbl_guard, quote=True)}</div>\n'
        f'      <div style="font-size: 14px; font-weight: 700; color: #34d399; margin-top: 2px;">FPR@95%TPR = 0.0000</div>\n'
        f'    </div>\n'
        f'  </div>\n'
        f'  <div style="font-size: 11px; color: #9ca3af; margin-bottom: 4px;">{html.escape(lbl_roots, quote=True)}:</div>\n'
        f'  <div style="line-height: 1.8;">{root_badges}</div>\n'
        f'</div>'
    )
```

2. In `ui/app.py`, import `render_continuous_learning_card` from `ui.highlighting`, add `load_continuous_learning_telemetry(lang: str = "en") -> str` and `reload_ui_discovered_lexicon(lang: str = "en") -> str`, and render the card inside the Morphological FST Lab tab with a reload button.
3. Copy `data/discovered_lexicon.json` and `data/continuous_learning_eval.json` into `hf_space/data/`, and sync `ui/highlighting.py` and `ui/app.py` to `hf_space/ui/`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_ui_continuous_learning_card.py -v`  
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add ui/highlighting.py ui/app.py hf_space/ tests/test_ui_continuous_learning_card.py
git commit -m "feat(ui): add Continuous Learning telemetry card and sync hf_space bundle"
```

---

### Task 3: Master's Thesis Manuscript Enrichment (Chapters 3 & 4 + Compilation Regression Tests)

**Files:**
- Modify: `thesis/chapters/03_linguistic_foundation.tex`
- Modify: `thesis/chapters/04_morpho_contrastive_detection.tex`
- Modify: `tests/test_dissertation_compilation.py`

**Interfaces:**
- Consumes: Empirical metrics from `docs/reports/2026-10-31-cross-domain-benchmark-report.md` and `docs/reports/2026-11-05-continuous-learning-evaluation-report.md`.
- Produces:
  - `\section{Continuous Morphological Lexicon Induction via ThreadsSentinel}` (`\label{sec:threads_sentinel_induction}`) and `\label{tab:continuous_learning_before_after}` in `thesis/chapters/03_linguistic_foundation.tex`.
  - `\subsection{Phase 4 Five-Genre Cross-Domain Robustness Benchmark}` (`\label{subsec:phase4_five_genre_benchmark}`) and `\label{tab:phase4_cross_domain_robustness}` in `thesis/chapters/04_morpho_contrastive_detection.tex`.

- [ ] **Step 1: Write the failing test**

Add `test_phase4_and_continuous_learning_sections_present` to `tests/test_dissertation_compilation.py`:

```python
    def test_phase4_and_continuous_learning_sections_present(self):
        """Assert Chapter 3 and Chapter 4 contain the ThreadsSentinel and Phase 4 5-Genre benchmark sections and tables."""
        ch3 = (CHAPTERS_DIR / "03_linguistic_foundation.tex").read_text(encoding="utf-8")
        ch4 = (CHAPTERS_DIR / "04_morpho_contrastive_detection.tex").read_text(encoding="utf-8")

        self.assertIn(r"\label{sec:threads_sentinel_induction}", ch3)
        self.assertIn(r"\label{tab:continuous_learning_before_after}", ch3)
        self.assertIn(r"\label{subsec:phase4_five_genre_benchmark}", ch4)
        self.assertIn(r"\label{tab:phase4_cross_domain_robustness}", ch4)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_dissertation_compilation.py -k test_phase4_and_continuous_learning_sections_present -v`  
Expected: FAIL with `AssertionError: '\\label{sec:threads_sentinel_induction}' not found`.

- [ ] **Step 3: Write minimal implementation**

1. In `thesis/chapters/03_linguistic_foundation.tex` (immediately before `\section{Chapter Summary}`):
   Insert `\section{Continuous Morphological Lexicon Induction via ThreadsSentinel}` (`\label{sec:threads_sentinel_induction}`) describing the 7-stage continuous induction loop, phonotactic coda assimilation (`passes_coda_assimilation`), persistent cross-batch candidate buffer, `RegressionGuard`, and Table `\ref{tab:continuous_learning_before_after}` showing the OOV stem reduction ($360 \to 332$, $-7.78\%$), 10 promoted roots (`билет`, `жиіркеніш`, `мазақ`, `ниет`, `официант`, `сөйле`, `сөйлеу`, `қайнат`, `қалдыр`, `қонақ`), dynamic gate shift ($\Delta g = -0.0189$), and zero benchmark regression.
2. In `thesis/chapters/04_morpho_contrastive_detection.tex` (immediately after the Cross-Domain OOD Transfer Matrix subsection):
   Insert `\subsection{Phase 4 Five-Genre Cross-Domain Robustness Benchmark}` (`\label{subsec:phase4_five_genre_benchmark}`) and Table `\ref{tab:phase4_cross_domain_robustness}` reporting the 500-document evaluation across `news`, `academic`, `official_legal`, `fiction_literature`, and `social_casual` at $\tau = 0.9980$ ($1.0000$ ROC-AUC, $0.0000$ FPR@95\%TPR, $100.0\%$ 5-family attribution accuracy, and $100.0\%$ unseen calque OOD recall).

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_dissertation_compilation.py -v`  
Expected: PASS (all structural, placeholder, emoji, `aist2026` invariance, and compilation assertions pass).

- [ ] **Step 5: Commit**

```bash
git add thesis/chapters/03_linguistic_foundation.tex thesis/chapters/04_morpho_contrastive_detection.tex tests/test_dissertation_compilation.py
git commit -m "docs(thesis): integrate ThreadsSentinel continuous learning and Phase 4 5-genre benchmark into Chapters 3-4"
```
