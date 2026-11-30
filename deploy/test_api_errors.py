"""Automated API error-handling scenarios.

Run from the deploy/ folder:
    pip install -r requirements-dev.txt
    pytest -v test_api_errors.py

Covers every status in the error envelope, including 500/503 cases that cannot be
triggered against a healthy server from Postman.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import app as api

VALID = {
    "no_of_dependents": 2,
    "education": "Graduate",
    "self_employed": "No",
    "income_annum": 9600000,
    "loan_amount": 29900000,
    "loan_term": 12,
    "cibil_score": 778,
    "residential_assets_value": 2400000,
    "commercial_assets_value": 17600000,
    "luxury_assets_value": 22700000,
    "bank_asset_value": 8000000,
}
ENVELOPE_KEYS = {"error", "message", "status_code", "path", "request_id", "detail"}


@pytest.fixture(scope="module")
def client():
    with TestClient(api.app, raise_server_exceptions=False) as c:
        yield c


def assert_envelope(resp, status: int, error: str) -> dict:
    assert resp.status_code == status, resp.text
    body = resp.json()
    assert ENVELOPE_KEYS <= body.keys()
    assert body["status_code"] == status
    assert body["error"] == error
    assert body["message"]
    assert resp.headers["X-Request-ID"] == body["request_id"]
    return body


def fields(body: dict) -> list[str]:
    return [".".join(str(p) for p in e["loc"]) for e in body["detail"]]


# ------------------------------------------------------------------ happy path sanity
def test_valid_request_still_works(client):
    resp = client.post("/predict", json=VALID)
    assert resp.status_code == 200
    assert resp.json()["prediction"] == "Approved"
    assert resp.headers["X-Request-ID"]


# ------------------------------------------------------------------------- 422
def test_multi_field_validation(client):
    bad = {**VALID, "education": "PhD", "loan_amount": -500, "cibil_score": 999}
    body = assert_envelope(client.post("/predict", json=bad), 422, "validation_error")
    locs = fields(body)
    assert {"body.education", "body.loan_amount", "body.cibil_score"} <= set(locs)
    assert "3 field(s)" in body["message"]


def test_malformed_json(client):
    resp = client.post("/predict", content=b'{"no_of_dependents": 2, "education": ',
                       headers={"Content-Type": "application/json"})
    body = assert_envelope(resp, 422, "malformed_json")
    assert isinstance(body["detail"], list) and body["detail"]


def test_empty_body(client):
    resp = client.post("/predict", content=b"", headers={"Content-Type": "application/json"})
    assert_envelope(resp, 422, "validation_error")


def test_json_array_instead_of_object(client):
    assert_envelope(client.post("/predict", json=[VALID]), 422, "validation_error")


def test_null_required_field(client):
    body = assert_envelope(client.post("/predict", json={**VALID, "cibil_score": None}), 422, "validation_error")
    assert "body.cibil_score" in fields(body)


def test_unknown_field_is_rejected(client):
    bad = {k: v for k, v in VALID.items() if k != "cibil_score"} | {"cibil": 778}
    body = assert_envelope(client.post("/predict", json=bad), 422, "validation_error")
    types = {e["type"] for e in body["detail"]}
    assert {"extra_forbidden", "missing"} <= types


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity"])
def test_non_finite_numbers(client, literal):
    raw = (
        '{"no_of_dependents": 2, "education": "Graduate", "self_employed": "No", '
        f'"income_annum": {literal}, "loan_amount": 29900000, "loan_term": 12, "cibil_score": 778}}'
    )
    resp = client.post("/predict", content=raw.encode(), headers={"Content-Type": "application/json"})
    body = assert_envelope(resp, 422, "validation_error")
    assert "body.income_annum" in fields(body)


def test_batch_invalid_item_index(client):
    payload = {"applications": [VALID, {**VALID, "cibil_score": 950}]}
    body = assert_envelope(client.post("/predict/batch", json=payload), 422, "validation_error")
    assert "body.applications.1.cibil_score" in fields(body)


def test_batch_too_large(client):
    payload = {"applications": [VALID] * 201}
    body = assert_envelope(client.post("/predict/batch", json=payload), 422, "validation_error")
    assert all("input" not in e for e in body["detail"])  # whole list is never echoed back


# --------------------------------------------------------------- 404 / 405 / 413 / 415
def test_unknown_route_404(client):
    body = assert_envelope(client.get("/does-not-exist"), 404, "not_found")
    assert body["detail"] == "Not Found"


def test_wrong_method_405(client):
    resp = client.get("/predict")
    assert_envelope(resp, 405, "method_not_allowed")
    assert "POST" in resp.headers.get("allow", "")


@pytest.mark.parametrize("ctype", ["text/plain", "application/x-www-form-urlencoded"])
def test_wrong_content_type_415(client, ctype):
    resp = client.post("/predict", content=b"cibil_score=778", headers={"Content-Type": ctype})
    assert_envelope(resp, 415, "unsupported_media_type")


def test_payload_too_large_413(client):
    big = b'{"pad": "' + b"x" * (api.MAX_BODY_BYTES + 10) + b'"}'
    resp = client.post("/predict", content=big, headers={"Content-Type": "application/json"})
    assert_envelope(resp, 413, "payload_too_large")


def test_client_request_id_is_echoed(client):
    resp = client.get("/nope", headers={"X-Request-ID": "trace-abc-123"})
    body = assert_envelope(resp, 404, "not_found")
    assert body["request_id"] == "trace-abc-123"


# ----------------------------------------------------------------------- 500 / 503
def test_inference_failure_500(client, monkeypatch):
    class Broken:
        def predict_proba(self, _df):
            raise RuntimeError("boom")

    monkeypatch.setattr(api.app.state, "pipeline", Broken())
    body = assert_envelope(client.post("/predict", json=VALID), 500, "inference_failed")
    assert "boom" not in body["message"]  # internals are not leaked


def test_unhandled_exception_500(client, monkeypatch):
    def explode(*_a, **_k):
        raise KeyError("secret-internal-detail")

    monkeypatch.setattr(api, "build_feature_df", explode)
    body = assert_envelope(client.post("/predict", json=VALID), 500, "internal_error")
    assert "secret-internal-detail" not in str(body)


def test_model_not_loaded_503(client, monkeypatch):
    monkeypatch.setattr(api.app.state, "pipeline", None)
    monkeypatch.setattr(api.app.state, "load_error", "FileNotFoundError: missing", raising=False)
    assert_envelope(client.get("/health"), 503, "model_unavailable")
    assert_envelope(client.get("/model-info"), 503, "model_unavailable")
    assert_envelope(client.post("/predict", json=VALID), 503, "model_unavailable")


def test_startup_with_bad_model_dir_serves_503(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))  # empty dir -> strict MODEL_DIR fails to load
    with TestClient(api.app, raise_server_exceptions=False) as c:
        body = assert_envelope(c.get("/health"), 503, "model_unavailable")
        assert "loan_pipeline.joblib" in body["detail"]
