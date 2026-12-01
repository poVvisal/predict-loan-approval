"""Automated tests for the editorial web UI, /api/config, 4-model /predict/committee, and rate limiting.

Run from the deploy/ folder:
    pip install -r requirements-dev.txt
    pytest -v test_api_errors.py test_webapp.py
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import app as api

ENVELOPE_KEYS = {"error", "message", "status_code", "path", "request_id", "detail"}


@pytest.fixture(scope="module")
def client():
    with TestClient(api.app, raise_server_exceptions=False) as c:
        yield c


@pytest.fixture(autouse=True)
def reset_rate_limiter():
    api.app.state.rate_limiter.reset()
    yield
    api.app.state.rate_limiter.reset()


def test_root_serves_editorial_web_ui(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers.get("content-type", "")
    assert "Who Gets the Loan?" in resp.text
    assert "/static/app.js" in resp.text
    assert "/static/styles.css" in resp.text


def test_static_assets_are_served(client):
    css = client.get("/static/styles.css")
    js = client.get("/static/app.js")
    assert css.status_code == 200
    assert "#F6F1E7" in css.text
    assert js.status_code == 200
    assert "/predict/committee" in js.text


def test_health_reports_all_four_models(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert set(data["models_loaded"]) == {
        "stacking",
        "random_forest",
        "gradient_boosting",
        "decision_tree",
    }


def test_api_config_returns_currency_ranges_and_eight_presets(client):
    resp = client.get("/api/config")
    assert resp.status_code == 200
    data = resp.json()
    assert data["currency"]["primary"] == "INR"
    assert data["currency"]["secondary"] == "USD"
    assert data["currency"]["usd_rate"] == 85.0
    assert data["threshold"] == 0.5
    assert data["dataset_stats"]["rows"] == 4269
    assert len(data["presets"]) == 8
    preset_ids = {p["id"] for p in data["presets"]}
    assert {
        "strong_approval",
        "clear_rejection",
        "short_term_rescue",
        "borderline_split",
        "missing_assets",
        "invalid_demo",
    } <= preset_ids


def test_committee_verified_presets_outcomes(client):
    presets = {p["id"]: p for p in client.get("/api/config").json()["presets"]}

    strong = client.post("/predict/committee", json=presets["strong_approval"]["payload"])
    assert strong.status_code == 200
    s_data = strong.json()
    assert s_data["prediction"] == "Approved"
    assert s_data["consensus"]["approved_votes"] == 3
    assert s_data["consensus"]["total_voters"] == 3
    assert len(s_data["committee"]) == 3
    assert len(s_data["drivers"]) >= 3

    reject = client.post("/predict/committee", json=presets["clear_rejection"]["payload"])
    assert reject.status_code == 200
    r_data = reject.json()
    assert r_data["prediction"] == "Rejected"
    assert r_data["consensus"]["rejected_votes"] == 3

    rescue = client.post("/predict/committee", json=presets["short_term_rescue"]["payload"])
    assert rescue.status_code == 200
    assert rescue.json()["prediction"] == "Approved"

    split = client.post("/predict/committee", json=presets["borderline_split"]["payload"])
    assert split.status_code == 200
    sp_data = split.json()
    assert 0 < sp_data["consensus"]["approved_votes"] < sp_data["consensus"]["total_voters"]


def test_committee_null_asset_imputation(client):
    presets = {p["id"]: p for p in client.get("/api/config").json()["presets"]}
    resp = client.post("/predict/committee", json=presets["missing_assets"]["payload"])
    assert resp.status_code == 200
    data = resp.json()
    assert data["prediction"] == "Approved"
    assert len(data["imputed_fields"]) == 4
    assert any(d["tag"] == "IMPUTED ASSETS" for d in data["drivers"])


def test_committee_invalid_preset_uses_unified_422_envelope(client):
    presets = {p["id"]: p for p in client.get("/api/config").json()["presets"]}
    resp = client.post("/predict/committee", json=presets["invalid_demo"]["payload"])
    assert resp.status_code == 422
    body = resp.json()
    assert ENVELOPE_KEYS <= body.keys()
    assert body["error"] == "validation_error"
    assert body["status_code"] == 422
    assert "3 field(s)" in body["message"]
    assert resp.headers["X-Request-ID"] == body["request_id"]


def test_committee_and_config_503_when_model_unloaded(client, monkeypatch):
    monkeypatch.setattr(api.app.state, "pipeline", None)
    monkeypatch.setattr(api.app.state, "load_error", "missing", raising=False)
    for resp in (
        client.get("/api/config"),
        client.post("/predict/committee", json=api.VERIFIED_PRESETS[0]["payload"]),
    ):
        assert resp.status_code == 503
        body = resp.json()
        assert ENVELOPE_KEYS <= body.keys()
        assert body["error"] == "model_unavailable"


def test_rate_limit_429_uses_unified_envelope(client, monkeypatch):
    tight_limiter = api.SlidingWindowRateLimiter(max_requests=2, window_seconds=60.0)
    monkeypatch.setattr(api.app.state, "rate_limiter", tight_limiter)
    payload = api.VERIFIED_PRESETS[0]["payload"]

    assert client.post("/predict/committee", json=payload).status_code == 200
    assert client.post("/predict/committee", json=payload).status_code == 200

    blocked = client.post("/predict/committee", json=payload)
    assert blocked.status_code == 429
    assert int(blocked.headers["Retry-After"]) >= 1
    body = blocked.json()
    assert ENVELOPE_KEYS <= body.keys()
    assert body["error"] == "rate_limit_exceeded"
    assert body["status_code"] == 429
    assert blocked.headers["X-Request-ID"] == body["request_id"]
