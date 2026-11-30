"""Standalone FastAPI inference service for the 50/50 balanced Loan Approval Stacking model.

Designed to run cleanly on a 1 GiB RAM AWS Free Tier EC2 instance (t2.micro / t3.micro)
with zero dependency on the repository root directory.

Error handling
--------------
Every non-2xx response uses the same JSON envelope (see ``ErrorResponse``)::

    {
      "error": "validation_error",          # stable machine-readable code
      "message": "Invalid input in 1 field(s): cibil_score",
      "status_code": 422,
      "path": "/predict",
      "request_id": "3f9c1a2b7d4e",          # also returned in the X-Request-ID header
      "detail": [...]                        # list for 422, string otherwise
    }

| Status | error code               | When                                                    |
|--------|--------------------------|---------------------------------------------------------|
| 404    | not_found                | Unknown route                                           |
| 405    | method_not_allowed       | Wrong HTTP method (e.g. GET /predict)                   |
| 413    | payload_too_large        | Body larger than MAX_BODY_BYTES (default 1 MiB)         |
| 415    | unsupported_media_type   | POST body not sent as application/json                  |
| 422    | malformed_json           | Body is not valid JSON                                  |
| 422    | validation_error         | Missing/unknown fields, wrong types, out-of-range, NaN  |
| 500    | inference_failed         | The model raised while scoring                          |
| 500    | internal_error           | Any other unexpected server error (no traceback leaked) |
| 503    | model_unavailable        | Model artifacts failed to load at startup               |
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.exceptions import HTTPException as StarletteHTTPException

DECISION_THRESHOLD = 0.50
CATEGORICAL_COLS = frozenset({"education", "self_employed"})
MAX_BODY_BYTES = int(os.getenv("MAX_BODY_BYTES", str(1024 * 1024)))  # 1 MiB (200-item batch is ~80 KB)
REQUEST_ID_HEADER = "X-Request-ID"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("loan_api")


# --------------------------------------------------------------------------- errors
class APIError(Exception):
    """Application error rendered with the standard error envelope."""

    def __init__(self, status_code: int, error: str, message: str, detail: Any = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error = error
        self.message = message
        self.detail = detail


class ErrorResponse(BaseModel):
    """Standard error envelope returned for every non-2xx response."""

    error: str = Field(..., description="Stable machine-readable error code", examples=["validation_error"])
    message: str = Field(..., description="Human-readable summary", examples=["Invalid input in 1 field(s): cibil_score"])
    status_code: int = Field(..., examples=[422])
    path: str = Field(..., examples=["/predict"])
    request_id: str | None = Field(None, description="Correlates with server logs and the X-Request-ID header")
    detail: Any = Field(None, description="List of field errors for 422, otherwise a short string")


ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    413: {"model": ErrorResponse, "description": "Request body too large"},
    415: {"model": ErrorResponse, "description": "Content-Type is not application/json"},
    422: {"model": ErrorResponse, "description": "Malformed JSON or invalid fields"},
    500: {"model": ErrorResponse, "description": "Inference or unexpected server error"},
    503: {"model": ErrorResponse, "description": "Model not loaded"},
}

HTTP_ERROR_CODES = {
    400: "bad_request",
    404: "not_found",
    405: "method_not_allowed",
    413: "payload_too_large",
    415: "unsupported_media_type",
    422: "validation_error",
    500: "internal_error",
    503: "model_unavailable",
}


def error_response(
    request: Request,
    status_code: int,
    error: str,
    message: str,
    detail: Any = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    request_id = getattr(request.state, "request_id", None) or uuid.uuid4().hex[:12]
    body = {
        "error": error,
        "message": message,
        "status_code": status_code,
        "path": request.url.path,
        "request_id": request_id,
        "detail": message if detail is None else detail,
    }
    return JSONResponse(
        status_code=status_code,
        content=jsonable_encoder(body),
        headers={**(headers or {}), REQUEST_ID_HEADER: request_id},
    )


def _field_name(loc: tuple | list) -> str:
    parts = [str(p) for p in loc if p != "body"]
    return ".".join(parts) or "body"


def _clean_validation_errors(errors: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop noisy keys (url/ctx) and only echo scalar inputs (never whole objects/lists)."""
    cleaned = []
    for err in errors:
        item: dict[str, Any] = {"loc": list(err.get("loc", ())), "msg": err.get("msg"), "type": err.get("type")}
        value = err.get("input")
        if isinstance(value, float) and not np.isfinite(value):
            item["input"] = str(value)  # NaN/Infinity are not valid JSON, echo them as strings
        elif value is None or isinstance(value, (str, int, float, bool)):
            item["input"] = value
        cleaned.append(item)
    return cleaned


# ------------------------------------------------------------------- model loading
def resolve_model_dir() -> Path:
    """Locate the exported model directory.

    An explicit MODEL_DIR is honoured strictly (no silent fallback); otherwise ./model then ../model.
    """
    env_dir = os.getenv("MODEL_DIR")
    if env_dir:
        candidate = Path(env_dir)
        if (candidate / "loan_pipeline.joblib").is_file():
            return candidate.resolve()
        raise FileNotFoundError(f"MODEL_DIR={env_dir!r} does not contain 'loan_pipeline.joblib'.")

    here = Path(__file__).resolve().parent
    for candidate in (here / "model", here.parent / "model"):
        if (candidate / "loan_pipeline.joblib").is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        "Could not find 'loan_pipeline.joblib'. Set MODEL_DIR or place the 'model/' folder "
        "next to app.py (or one level up)."
    )


class LoanApplication(BaseModel):
    """Single retail loan application payload with strict domain validation."""

    model_config = ConfigDict(
        extra="forbid",        # unknown / misspelled fields -> 422 instead of being silently ignored
        allow_inf_nan=False,   # NaN / Infinity -> 422 instead of crashing the model
        json_schema_extra={
            "example": {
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
        },
    )

    no_of_dependents: int = Field(..., ge=0, le=20, description="Number of dependents (0-20)")
    education: Literal["Graduate", "Not Graduate"] = Field(..., description="Graduate or Not Graduate")
    self_employed: Literal["Yes", "No"] = Field(..., description="Yes or No")
    income_annum: float = Field(..., gt=0, description="Annual income (must be > 0)")
    loan_amount: float = Field(..., gt=0, description="Requested loan amount (must be > 0)")
    loan_term: int = Field(..., ge=1, le=40, description="Loan duration in years (1-40)")
    cibil_score: int = Field(..., ge=300, le=900, description="Credit bureau score (300-900)")
    residential_assets_value: float | None = Field(default=None, ge=0, description="Residential asset value (>= 0, nullable)")
    commercial_assets_value: float | None = Field(default=None, ge=0, description="Commercial asset value (>= 0, nullable)")
    luxury_assets_value: float | None = Field(default=None, ge=0, description="Luxury asset value (>= 0, nullable)")
    bank_asset_value: float | None = Field(default=None, ge=0, description="Bank asset value (>= 0, nullable)")

    @field_validator("education", "self_employed", mode="before")
    @classmethod
    def strip_strings(cls, value: Any) -> Any:
        return value.strip() if isinstance(value, str) else value


class BatchLoanRequest(BaseModel):
    """Batch request containing 1 to 200 loan applications."""

    model_config = ConfigDict(extra="forbid")

    applications: list[LoanApplication] = Field(..., min_length=1, max_length=200)


class PredictionResponse(BaseModel):
    prediction: Literal["Approved", "Rejected"]
    approval_probability: float
    confidence_band: Literal["High Confidence", "Moderate Confidence", "Borderline"]
    threshold: float
    model_name: str
    inference_ms: float


class BatchPredictionResponse(BaseModel):
    count: int
    approved_count: int
    rejected_count: int
    threshold: float
    model_name: str
    inference_ms: float
    results: list[PredictionResponse]


def build_feature_df(records: list[dict[str, Any]], feature_order: list[str]) -> pd.DataFrame:
    """Order columns strictly to feature_order with safe NaN handling for SimpleImputer."""
    cols: dict[str, pd.Series] = {}
    for col in feature_order:
        vals = [np.nan if rec.get(col) is None else rec.get(col) for rec in records]
        if col in CATEGORICAL_COLS:
            cols[col] = pd.Series(vals, dtype=object)
        else:
            cols[col] = pd.to_numeric(pd.Series(vals, dtype=float), errors="coerce")
    return pd.DataFrame(cols, columns=feature_order)


def confidence_band(prob: float) -> Literal["High Confidence", "Moderate Confidence", "Borderline"]:
    margin = abs(prob - DECISION_THRESHOLD)
    if margin >= 0.35:
        return "High Confidence"
    if margin >= 0.15:
        return "Moderate Confidence"
    return "Borderline"


def _load_artifacts(application: FastAPI) -> None:
    model_dir = resolve_model_dir()
    pipeline = joblib.load(model_dir / "loan_pipeline.joblib")
    feature_order: list[str] = json.loads((model_dir / "feature_order.json").read_text(encoding="utf-8"))
    metrics: dict[str, Any] = json.loads((model_dir / "metrics.json").read_text(encoding="utf-8"))

    # Warm up pipeline once at startup so the first HTTP request is fast
    warmup_row = build_feature_df(
        [{
            "no_of_dependents": 2,
            "education": "Graduate",
            "self_employed": "No",
            "income_annum": 5000000,
            "loan_amount": 15000000,
            "loan_term": 12,
            "cibil_score": 700,
            "residential_assets_value": 5000000,
            "commercial_assets_value": 2000000,
            "luxury_assets_value": 8000000,
            "bank_asset_value": 3000000,
        }],
        feature_order,
    )
    pipeline.predict_proba(warmup_row)

    application.state.model_dir = str(model_dir)
    application.state.pipeline = pipeline
    application.state.feature_order = feature_order
    application.state.metrics = metrics
    application.state.model_name = metrics.get("model", "Stacking Meta-Classifier")


@asynccontextmanager
async def lifespan(application: FastAPI):
    application.state.pipeline = None
    application.state.load_error = None
    try:
        _load_artifacts(application)
        logger.info("Model loaded from %s", application.state.model_dir)
    except Exception as exc:  # keep serving so clients get a clear 503 instead of "connection refused"
        application.state.pipeline = None
        application.state.load_error = f"{type(exc).__name__}: {exc}"
        logger.exception("Model failed to load - API is running in degraded mode (503 on /health and /predict)")
    yield


app = FastAPI(
    title="Loan Approval Prediction API",
    description=(
        "FastAPI inference service serving the 50/50 balanced Stacking Meta-Classifier "
        "(Decision Tree + Gradient Boosting + Random Forest -> Logistic Regression).\n\n"
        "All errors share one JSON envelope: `error`, `message`, `status_code`, `path`, "
        "`request_id`, `detail`."
    ),
    version="1.2.0",
    lifespan=lifespan,
)


# ------------------------------------------------------------- request middleware
@app.middleware("http")
async def request_context_and_guards(request: Request, call_next):
    """Assign a request id, reject wrong Content-Type (415) and oversized bodies (413) early."""
    request_id = (request.headers.get(REQUEST_ID_HEADER) or uuid.uuid4().hex[:12])[:64]
    request.state.request_id = request_id

    if request.method == "POST" and request.url.path.startswith("/predict"):
        content_type = request.headers.get("content-type", "")
        media_type = content_type.split(";", 1)[0].strip().lower()
        if media_type and media_type != "application/json" and not media_type.endswith("+json"):
            return error_response(
                request, 415, "unsupported_media_type",
                f"Content-Type '{media_type}' is not supported. Send the body as JSON with "
                "header 'Content-Type: application/json'.",
            )

        content_length = request.headers.get("content-length", "")
        if content_length.isdigit() and int(content_length) > MAX_BODY_BYTES:
            return error_response(
                request, 413, "payload_too_large",
                f"Request body is {int(content_length)} bytes; the limit is {MAX_BODY_BYTES} bytes.",
            )

    response = await call_next(request)
    response.headers[REQUEST_ID_HEADER] = request_id
    return response


# -------------------------------------------------------------- exception handlers
@app.exception_handler(APIError)
async def api_error_handler(request: Request, exc: APIError) -> JSONResponse:
    return error_response(request, exc.status_code, exc.error, exc.message, exc.detail)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    errors = exc.errors()
    json_error = next((e for e in errors if e.get("type") == "json_invalid"), None)
    if json_error is not None:
        reason = (json_error.get("ctx") or {}).get("error", "JSON decode error")
        position = json_error.get("loc", ("body", "?"))[-1]
        message = f"Request body is not valid JSON ({reason} at position {position})."
        return error_response(request, 422, "malformed_json", message, _clean_validation_errors(errors))

    fields = list(dict.fromkeys(_field_name(e.get("loc", ())) for e in errors))
    shown = ", ".join(fields[:10]) + (f" (+{len(fields) - 10} more)" if len(fields) > 10 else "")
    message = f"Invalid input in {len(fields)} field(s): {shown}"
    logger.info("422 %s %s rid=%s fields=%s", request.method, request.url.path,
                getattr(request.state, "request_id", "-"), fields[:10])
    return error_response(request, 422, "validation_error", message, _clean_validation_errors(errors))


@app.exception_handler(StarletteHTTPException)
async def http_error_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    code = HTTP_ERROR_CODES.get(exc.status_code, "http_error")
    if exc.status_code == 404:
        message = f"Route '{request.url.path}' does not exist. See /docs for available endpoints."
    elif exc.status_code == 405:
        allowed = (exc.headers or {}).get("allow", "")
        message = f"Method {request.method} is not allowed on '{request.url.path}'." + (
            f" Allowed: {allowed}." if allowed else ""
        )
    else:
        message = exc.detail if isinstance(exc.detail, str) else code.replace("_", " ").capitalize()
    return error_response(request, exc.status_code, code, message, exc.detail, headers=exc.headers)


@app.exception_handler(Exception)
async def unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
    request_id = getattr(request.state, "request_id", "-")
    logger.exception("Unhandled error on %s %s rid=%s", request.method, request.url.path, request_id)
    return error_response(
        request, 500, "internal_error",
        "An unexpected server error occurred. Quote the request_id when reporting this issue.",
    )


# ------------------------------------------------------------------------ helpers
def require_model() -> Any:
    pipeline = getattr(app.state, "pipeline", None)
    if pipeline is None:
        raise APIError(
            503, "model_unavailable",
            "The prediction model is not loaded. Check the server logs and model artifacts.",
            detail=getattr(app.state, "load_error", None) or "Model not loaded",
        )
    return pipeline


def score(records: list[dict[str, Any]]) -> np.ndarray:
    pipeline = require_model()
    df = build_feature_df(records, app.state.feature_order)
    try:
        probs = np.asarray(pipeline.predict_proba(df)[:, 1], dtype=float)
    except Exception as exc:
        logger.exception("Model inference failed")
        raise APIError(500, "inference_failed", "The model failed to score this request.",
                       detail=type(exc).__name__) from exc
    if not np.all(np.isfinite(probs)):
        raise APIError(500, "inference_failed", "The model returned a non-finite probability.")
    return probs


# ---------------------------------------------------------------------- endpoints
@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")


@app.get("/health", tags=["System"], responses={503: ERROR_RESPONSES[503]})
def health() -> dict[str, Any]:
    """Liveness and model-readiness check (503 if the model failed to load)."""
    require_model()
    return {
        "status": "ok",
        "model_loaded": True,
        "model_name": app.state.model_name,
        "training_strategy": app.state.metrics.get("training_strategy", "random_undersampling_50_50"),
    }


@app.get("/model-info", tags=["System"], responses={503: ERROR_RESPONSES[503]})
def model_info() -> dict[str, Any]:
    """Return model metadata, canonical input features, and held-out test metrics."""
    require_model()
    return {
        "model_name": app.state.model_name,
        "training_strategy": app.state.metrics.get("training_strategy", "random_undersampling_50_50"),
        "decision_threshold": DECISION_THRESHOLD,
        "feature_count": len(app.state.feature_order),
        "feature_order": app.state.feature_order,
        "metrics": {
            k: v for k, v in app.state.metrics.items() if k not in ("model", "training_strategy")
        },
    }


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"], responses=ERROR_RESPONSES)
def predict(application: LoanApplication) -> PredictionResponse:
    """Score a single loan application (synchronous so scikit-learn runs in Starlette's threadpool)."""
    t0 = time.perf_counter()
    prob = float(score([application.model_dump()])[0])
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return PredictionResponse(
        prediction="Approved" if prob >= DECISION_THRESHOLD else "Rejected",
        approval_probability=round(prob, 4),
        confidence_band=confidence_band(prob),
        threshold=DECISION_THRESHOLD,
        model_name=app.state.model_name,
        inference_ms=elapsed_ms,
    )


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Inference"], responses=ERROR_RESPONSES)
def predict_batch(payload: BatchLoanRequest) -> BatchPredictionResponse:
    """Score up to 200 loan applications in a single vectorized call."""
    t0 = time.perf_counter()
    records = [item.model_dump() for item in payload.applications]
    probs = score(records)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    per_item_ms = round(elapsed_ms / len(probs), 2)

    results = [
        PredictionResponse(
            prediction="Approved" if float(p) >= DECISION_THRESHOLD else "Rejected",
            approval_probability=round(float(p), 4),
            confidence_band=confidence_band(float(p)),
            threshold=DECISION_THRESHOLD,
            model_name=app.state.model_name,
            inference_ms=per_item_ms,
        )
        for p in probs
    ]
    approved = sum(1 for r in results if r.prediction == "Approved")
    return BatchPredictionResponse(
        count=len(results),
        approved_count=approved,
        rejected_count=len(results) - approved,
        threshold=DECISION_THRESHOLD,
        model_name=app.state.model_name,
        inference_ms=elapsed_ms,
        results=results,
    )
