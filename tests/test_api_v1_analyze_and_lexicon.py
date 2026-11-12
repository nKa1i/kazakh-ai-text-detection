# -*- coding: utf-8 -*-
"""Tests for FastAPI /v1/analyze, /v1/lexicon/status, and /v1/lexicon/reload endpoints."""

import json
import os
import sys
from pathlib import Path

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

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
