"""Standalone FastAPI web app and inference service for the 50/50 balanced Loan Approval Stacking model.

Serves the Warm Magazine Cream editorial web UI at GET / (from ./static) alongside
all four trained pipelines (Stacking Meta-Classifier + Random Forest + Gradient Boosting
+ Decision Tree) with a lean memory footprint suitable for 1 GiB RAM AWS Free Tier EC2
(t2.micro / t3.micro) and zero dependency on the repository root directory.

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
| 429    | rate_limit_exceeded      | Per-IP sliding-window limit exceeded on /predict*       |
| 500    | inference_failed         | The model raised while scoring                          |
| 500    | internal_error           | Any other unexpected server error (no traceback leaked) |
| 503    | model_unavailable        | Model artifacts failed to load at startup               |
"""

from __future__ import annotations

import csv
import json
import logging
import math
import os
import threading
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.datastructures import State
from starlette.exceptions import HTTPException as StarletteHTTPException

DECISION_THRESHOLD = 0.50
CATEGORICAL_COLS = frozenset({"education", "self_employed"})
ASSET_COLS: tuple[str, ...] = (
    "residential_assets_value",
    "commercial_assets_value",
    "luxury_assets_value",
    "bank_asset_value",
)
ASSET_PRETTY_NAMES: dict[str, str] = {
    "residential_assets_value": "Residential Assets",
    "commercial_assets_value": "Commercial Assets",
    "luxury_assets_value": "Luxury Assets",
    "bank_asset_value": "Bank Assets",
}

MAX_BODY_BYTES = int(os.getenv("MAX_BODY_BYTES", str(1024 * 1024)))  # 1 MiB (200-item batch is ~80 KB)
RATE_LIMIT_MAX_REQUESTS = int(os.getenv("RATE_LIMIT_MAX_REQUESTS", "60"))
RATE_LIMIT_WINDOW_SECONDS = float(os.getenv("RATE_LIMIT_WINDOW_SECONDS", "60"))
REQUEST_ID_HEADER = "X-Request-ID"
STATIC_DIR = Path(__file__).resolve().parent / "static"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("loan_api")

BASE_MODEL_SPECS: tuple[dict[str, Any], ...] = (
    {
        "id": "random_forest",
        "filename": "random_forest_pipeline.joblib",
        "name": "Random Forest (tuned)",
        "csv_key": "Random Forest (tuned)",
        "default_weight": 4.696,
        "default_metrics": {
            "cv_f1": 0.9763,
            "test_accuracy": 0.9789,
            "test_roc_auc": 0.9984,
        },
    },
    {
        "id": "gradient_boosting",
        "filename": "gradient_boosting_pipeline.joblib",
        "name": "Gradient Boosting (tuned)",
        "csv_key": "Gradient Boosting (tuned)",
        "default_weight": 3.094,
        "default_metrics": {
            "cv_f1": 0.9815,
            "test_accuracy": 0.9824,
            "test_roc_auc": 0.9985,
        },
    },
    {
        "id": "decision_tree",
        "filename": "decision_tree_pipeline.joblib",
        "name": "Decision Tree (tuned)",
        "csv_key": "Decision Tree (tuned)",
        "default_weight": 2.043,
        "default_metrics": {
            "cv_f1": 0.9809,
            "test_accuracy": 0.9813,
            "test_roc_auc": 0.9913,
        },
    },
)

CURRENCY_CONFIG: dict[str, Any] = {
    "primary": "INR",
    "symbol": "\u20b9",
    "secondary": "USD",
    "usd_rate": 85.0,
    "rate_note": "Approximate conversion at 1 USD = 85 INR",
}

FEATURE_RANGES: dict[str, dict[str, Any]] = {
    "cibil_score": {
        "min": 300,
        "max": 900,
        "median": 600,
        "step": 1,
        "unit": "score",
        "nullable": False,
        "hard_min": 300,
        "hard_max": 900,
        "hint": "Credit bureau score from 300 to 900. Scores at or above 550 strongly favor approval.",
    },
    "loan_term": {
        "min": 2,
        "max": 20,
        "median": 10,
        "step": 1,
        "unit": "years",
        "nullable": False,
        "hard_min": 1,
        "hard_max": 40,
        "hint": "Dataset range is 2 to 20 years (API accepts 1 to 40). Short 2 to 4 year terms can rescue lower CIBIL scores.",
    },
    "no_of_dependents": {
        "min": 0,
        "max": 5,
        "median": 3,
        "step": 1,
        "unit": "dependents",
        "nullable": False,
        "hard_min": 0,
        "hard_max": 20,
        "hint": "Dataset range is 0 to 5 dependents (API accepts 0 to 20).",
    },
    "income_annum": {
        "min": 200000,
        "max": 9900000,
        "median": 5100000,
        "step": 100000,
        "unit": "INR",
        "nullable": False,
        "hard_min": 1,
        "hard_max": None,
        "hint": "Annual income in INR (dataset range: 200,000 to 9,900,000).",
    },
    "loan_amount": {
        "min": 300000,
        "max": 39500000,
        "median": 14500000,
        "step": 100000,
        "unit": "INR",
        "nullable": False,
        "hard_min": 1,
        "hard_max": None,
        "hint": "Requested loan principal in INR (dataset range: 300,000 to 39,500,000).",
    },
    "residential_assets_value": {
        "min": 0,
        "max": 29100000,
        "median": 5600000,
        "step": 100000,
        "unit": "INR",
        "nullable": True,
        "hard_min": 0,
        "hard_max": None,
        "hint": "Optional residential property value in INR. Leave blank to test server median imputation.",
    },
    "commercial_assets_value": {
        "min": 0,
        "max": 19400000,
        "median": 3700000,
        "step": 100000,
        "unit": "INR",
        "nullable": True,
        "hard_min": 0,
        "hard_max": None,
        "hint": "Optional commercial property value in INR. Leave blank to test server median imputation.",
    },
    "luxury_assets_value": {
        "min": 0,
        "max": 39200000,
        "median": 14600000,
        "step": 100000,
        "unit": "INR",
        "nullable": True,
        "hard_min": 0,
        "hard_max": None,
        "hint": "Optional luxury asset value in INR. Leave blank to test server median imputation.",
    },
    "bank_asset_value": {
        "min": 0,
        "max": 14700000,
        "median": 4600000,
        "step": 100000,
        "unit": "INR",
        "nullable": True,
        "hard_min": 0,
        "hard_max": None,
        "hint": "Optional bank deposits and liquid savings in INR. Leave blank to test server median imputation.",
    },
}

VERIFIED_PRESETS: list[dict[str, Any]] = [
    {
        "id": "strong_approval",
        "label": "Strong Approval: High CIBIL 778, 12 yr",
        "description": "High credit score well above the 550 cliff with unanimous 3 of 3 tree approval.",
        "expected_outcome": "Approved",
        "expect_validation_error": False,
        "payload": {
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
        },
    },
    {
        "id": "clear_rejection",
        "label": "Clear Rejection: Low CIBIL 420, 14 yr",
        "description": "Low credit score combined with a 14 year term leads to unanimous 3 of 3 rejection.",
        "expected_outcome": "Rejected",
        "expect_validation_error": False,
        "payload": {
            "no_of_dependents": 3,
            "education": "Not Graduate",
            "self_employed": "Yes",
            "income_annum": 4100000,
            "loan_amount": 16200000,
            "loan_term": 14,
            "cibil_score": 420,
            "residential_assets_value": 1200000,
            "commercial_assets_value": 500000,
            "luxury_assets_value": 4500000,
            "bank_asset_value": 900000,
        },
    },
    {
        "id": "short_term_rescue",
        "label": "Short-Term Rescue: Low CIBIL 483, 4 yr",
        "description": "CIBIL sits below 550, yet a compact 4 year term flips all 3 models to Approved. Slide term to 14 years to watch it flip.",
        "expected_outcome": "Approved",
        "expect_validation_error": False,
        "payload": {
            "no_of_dependents": 3,
            "education": "Not Graduate",
            "self_employed": "No",
            "income_annum": 6400000,
            "loan_amount": 24400000,
            "loan_term": 4,
            "cibil_score": 483,
            "residential_assets_value": 7800000,
            "commercial_assets_value": 2400000,
            "luxury_assets_value": 19100000,
            "bank_asset_value": 4500000,
        },
    },
    {
        "id": "borderline_split",
        "label": "Borderline Split Vote: CIBIL 483, Modest Income",
        "description": "Genuine base-model disagreement near 50%: Gradient Boosting approves while Random Forest and Decision Tree reject.",
        "expected_outcome": "Rejected",
        "expect_validation_error": False,
        "payload": {
            "no_of_dependents": 5,
            "education": "Not Graduate",
            "self_employed": "Yes",
            "income_annum": 400000,
            "loan_amount": 1400000,
            "loan_term": 4,
            "cibil_score": 483,
            "residential_assets_value": 1100000,
            "commercial_assets_value": 700000,
            "luxury_assets_value": 800000,
            "bank_asset_value": 100000,
        },
    },
    {
        "id": "high_income_low_credit",
        "label": "High Income, Low Credit: CIBIL 380, 16 yr",
        "description": "Top-tier annual income (9.6M INR) and large collateral still cannot beat a 380 CIBIL score on a 16 year term.",
        "expected_outcome": "Rejected",
        "expect_validation_error": False,
        "payload": {
            "no_of_dependents": 1,
            "education": "Graduate",
            "self_employed": "No",
            "income_annum": 9600000,
            "loan_amount": 28000000,
            "loan_term": 16,
            "cibil_score": 380,
            "residential_assets_value": 18500000,
            "commercial_assets_value": 12000000,
            "luxury_assets_value": 25000000,
            "bank_asset_value": 11000000,
        },
    },
    {
        "id": "education_parity",
        "label": "Education Parity Check: Not Graduate, Self-Employed",
        "description": "Identical finances and CIBIL 778 as Strong Approval, proving education and self-employment barely change the score.",
        "expected_outcome": "Approved",
        "expect_validation_error": False,
        "payload": {
            "no_of_dependents": 2,
            "education": "Not Graduate",
            "self_employed": "Yes",
            "income_annum": 9600000,
            "loan_amount": 29900000,
            "loan_term": 12,
            "cibil_score": 778,
            "residential_assets_value": 2400000,
            "commercial_assets_value": 17600000,
            "luxury_assets_value": 22700000,
            "bank_asset_value": 8000000,
        },
    },
    {
        "id": "missing_assets",
        "label": "Missing Assets Imputation: All 4 Assets Blank",
        "description": "All four collateral values are null, demonstrating automatic median imputation inside the scikit-learn pipeline.",
        "expected_outcome": "Approved",
        "expect_validation_error": False,
        "payload": {
            "no_of_dependents": 2,
            "education": "Graduate",
            "self_employed": "No",
            "income_annum": 6200000,
            "loan_amount": 18500000,
            "loan_term": 10,
            "cibil_score": 720,
            "residential_assets_value": None,
            "commercial_assets_value": None,
            "luxury_assets_value": None,
            "bank_asset_value": None,
        },
    },
    {
        "id": "invalid_demo",
        "label": "Invalid Input Error Demo: Triggers HTTP 422",
        "description": "Intentionally out-of-range values (CIBIL 999, negative income, 60 year term) to demonstrate live validation and 422 handling.",
        "expected_outcome": "Validation Error (422)",
        "expect_validation_error": True,
        "payload": {
            "no_of_dependents": 2,
            "education": "Graduate",
            "self_employed": "No",
            "income_annum": -50000,
            "loan_amount": 15000000,
            "loan_term": 60,
            "cibil_score": 999,
            "residential_assets_value": 5000000,
            "commercial_assets_value": 2000000,
            "luxury_assets_value": 8000000,
            "bank_asset_value": 3000000,
        },
    },
]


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
    429: {"model": ErrorResponse, "description": "Rate limit exceeded"},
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
    429: "rate_limit_exceeded",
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


class SlidingWindowRateLimiter:
    """Lightweight thread-safe in-memory per-IP sliding-window rate limiter."""

    def __init__(self, max_requests: int = 60, window_seconds: float = 60.0) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, client_key: str) -> tuple[bool, int]:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            if len(self._hits) > 1000:
                stale_keys = [
                    k for k, dq in self._hits.items() if not dq or dq[-1] <= cutoff
                ]
                for k in stale_keys:
                    del self._hits[k]

            bucket = self._hits[client_key]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= self.max_requests:
                retry_after = max(1, int(math.ceil(bucket[0] + self.window_seconds - now)))
                return False, retry_after

            bucket.append(now)
            return True, 0

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


def get_client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        first_ip = forwarded.split(",")[0].strip()
        if first_ip:
            return first_ip
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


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


def load_model_comparison(model_dir: Path) -> dict[str, dict[str, float]]:
    """Read per-model CV F1, test accuracy, and test ROC-AUC from model_comparison.csv if present."""
    csv_path = model_dir / "model_comparison.csv"
    parsed: dict[str, dict[str, float]] = {}
    if not csv_path.is_file():
        return parsed
    try:
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                model_label = (row.get("") or "").strip()
                if not model_label:
                    continue
                parsed[model_label] = {
                    "cv_f1": round(float(row["CV F1"]), 4),
                    "test_accuracy": round(float(row["Accuracy"]), 4),
                    "test_roc_auc": round(float(row["ROC-AUC"]), 4),
                }
    except Exception as exc:
        logger.warning("Could not parse model_comparison.csv (%s); using default metrics.", exc)
    return parsed


def extract_meta_weights(stacking_pipeline: Any) -> dict[str, float]:
    """Extract meta-classifier LogisticRegression coefficients for each base model."""
    weights: dict[str, float] = {
        spec["id"]: spec["default_weight"] for spec in BASE_MODEL_SPECS
    }
    try:
        clf = stacking_pipeline.named_steps.get("classifier") or stacking_pipeline.steps[-1][1]
        estimator_names = [name for name, _ in clf.estimators]
        coefs = clf.final_estimator_.coef_[0]
        for name, coef in zip(estimator_names, coefs):
            if name in weights:
                weights[name] = round(float(coef), 3)
    except Exception as exc:
        logger.warning("Using default meta-classifier weights (%s).", exc)
    return weights


# ------------------------------------------------------------------------- schemas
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

    no_of_dependents: int = Field(..., ge=0, le=20, description="Number of dependents (0 to 20)")
    education: Literal["Graduate", "Not Graduate"] = Field(..., description="Graduate or Not Graduate")
    self_employed: Literal["Yes", "No"] = Field(..., description="Yes or No")
    income_annum: float = Field(..., gt=0, description="Annual income in INR (must be > 0)")
    loan_amount: float = Field(..., gt=0, description="Requested loan amount in INR (must be > 0)")
    loan_term: int = Field(..., ge=1, le=40, description="Loan duration in years (1 to 40)")
    cibil_score: int = Field(..., ge=300, le=900, description="Credit bureau score (300 to 900)")
    residential_assets_value: float | None = Field(
        default=None, ge=0, description="Residential asset value in INR (>= 0, nullable)"
    )
    commercial_assets_value: float | None = Field(
        default=None, ge=0, description="Commercial asset value in INR (>= 0, nullable)"
    )
    luxury_assets_value: float | None = Field(
        default=None, ge=0, description="Luxury asset value in INR (>= 0, nullable)"
    )
    bank_asset_value: float | None = Field(
        default=None, ge=0, description="Bank asset value in INR (>= 0, nullable)"
    )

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


class CommitteeConsensus(BaseModel):
    approved_votes: int
    rejected_votes: int
    total_voters: int
    summary: str


class BaseModelVote(BaseModel):
    id: str
    name: str
    meta_weight: float
    prediction: Literal["Approved", "Rejected"]
    approval_probability: float
    cv_f1: float
    test_accuracy: float
    test_roc_auc: float


class DriverBullet(BaseModel):
    tag: str
    tone: Literal["positive", "negative", "neutral", "warning"]
    text: str


class CommitteePredictionResponse(BaseModel):
    prediction: Literal["Approved", "Rejected"]
    approval_probability: float
    confidence_band: Literal["High Confidence", "Moderate Confidence", "Borderline"]
    threshold: float
    model_name: str
    inference_ms: float
    consensus: CommitteeConsensus
    committee: list[BaseModelVote]
    drivers: list[DriverBullet]
    imputed_fields: list[str]


# --------------------------------------------------------------- feature helpers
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


def build_drivers(
    application: LoanApplication,
    imputed_fields: list[str],
) -> list[DriverBullet]:
    """Generate 3 to 4 plain-English feature driver explanations."""
    bullets: list[DriverBullet] = []
    cibil = application.cibil_score
    term = application.loan_term
    lti = application.loan_amount / application.income_annum

    # 1. CIBIL score vs 550 cliff
    if cibil >= 700:
        bullets.append(
            DriverBullet(
                tag="CIBIL SCORE",
                tone="positive",
                text=(
                    f"CIBIL {cibil} sits well above the 550 credit cliff, "
                    "which is the strongest positive signal in this dataset."
                ),
            )
        )
    elif cibil >= 550:
        bullets.append(
            DriverBullet(
                tag="CIBIL SCORE",
                tone="positive",
                text=(
                    f"CIBIL {cibil} clears the 550 credit cliff, "
                    "providing a strong baseline toward approval."
                ),
            )
        )
    elif cibil >= 500:
        bullets.append(
            DriverBullet(
                tag="CIBIL SCORE",
                tone="warning",
                text=(
                    f"CIBIL {cibil} sits just below the 550 credit cliff, "
                    "making loan term and repayment size decisive."
                ),
            )
        )
    else:
        bullets.append(
            DriverBullet(
                tag="CIBIL SCORE",
                tone="negative",
                text=(
                    f"CIBIL {cibil} is well below the 550 credit cliff; "
                    "only a short 2 to 4 year term typically rescues approval."
                ),
            )
        )

    # 2. Loan term vs 2 to 4 year short-term rescue window
    if term <= 4:
        if cibil < 550:
            term_text = (
                f"Short {term} year loan term falls inside the 2 to 4 year window "
                "that can rescue applicants below CIBIL 550."
            )
        else:
            term_text = (
                f"Short {term} year repayment window lowers lender risk "
                "and reinforces the strong credit profile."
            )
        bullets.append(DriverBullet(tag="LOAN TERM", tone="positive", text=term_text))
    elif term <= 12:
        bullets.append(
            DriverBullet(
                tag="LOAN TERM",
                tone="neutral",
                text=(
                    f"Standard {term} year repayment term sits near the dataset median "
                    "(2 to 20 year range)."
                ),
            )
        )
    else:
        term_tone: Literal["warning", "negative"] = "negative" if cibil < 550 else "warning"
        bullets.append(
            DriverBullet(
                tag="LOAN TERM",
                tone=term_tone,
                text=(
                    f"Long {term} year repayment horizon adds exposure and provides "
                    "no short-term rescue below the 550 CIBIL cliff."
                ),
            )
        )

    # 3. Loan-to-Income ratio
    if lti <= 2.5:
        bullets.append(
            DriverBullet(
                tag="LOAN TO INCOME",
                tone="positive",
                text=(
                    f"Loan-to-income ratio of {lti:.2f}x is conservative compared "
                    "with the typical dataset ratio (~2.8x median)."
                ),
            )
        )
    elif lti <= 3.8:
        bullets.append(
            DriverBullet(
                tag="LOAN TO INCOME",
                tone="neutral",
                text=(
                    f"Loan-to-income ratio of {lti:.2f}x is within the normal dataset "
                    "band (typically 2.0x to 4.0x)."
                ),
            )
        )
    else:
        bullets.append(
            DriverBullet(
                tag="LOAN TO INCOME",
                tone="warning",
                text=(
                    f"Loan-to-income ratio of {lti:.2f}x is elevated, adding repayment "
                    "pressure on borderline credit profiles."
                ),
            )
        )

    # 4. Imputed asset fields (when any optional collateral asset is omitted / null)
    if imputed_fields:
        pretty = ", ".join(ASSET_PRETTY_NAMES.get(col, col) for col in imputed_fields)
        bullets.append(
            DriverBullet(
                tag="IMPUTED ASSETS",
                tone="neutral",
                text=(
                    f"{len(imputed_fields)} of 4 optional asset fields ({pretty}) were left blank "
                    "and auto-filled with training medians by SimpleImputer."
                ),
            )
        )

    return bullets


def build_consensus_summary(approved_votes: int, rejected_votes: int) -> str:
    total = approved_votes + rejected_votes
    if total == 0:
        return "Stacking meta-classifier active (base models unavailable)"
    if approved_votes == total:
        return f"Unanimous: all {total} base tree models vote Approved"
    if rejected_votes == total:
        return f"Unanimous: all {total} base tree models vote Rejected"
    return (
        f"Split vote: {approved_votes} Approved, {rejected_votes} Rejected "
        "(meta-classifier weighs the decision)"
    )


# ------------------------------------------------------------------ startup / state
def _load_artifacts(application: FastAPI) -> None:
    model_dir = resolve_model_dir()
    pipeline = joblib.load(model_dir / "loan_pipeline.joblib")
    feature_order: list[str] = json.loads((model_dir / "feature_order.json").read_text(encoding="utf-8"))
    metrics: dict[str, Any] = json.loads((model_dir / "metrics.json").read_text(encoding="utf-8"))
    comparison_metrics = load_model_comparison(model_dir)
    meta_weights = extract_meta_weights(pipeline)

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

    # Load optional base models gracefully for /predict/committee
    committee_models: list[dict[str, Any]] = []
    models_loaded: list[str] = ["stacking"]
    for spec in BASE_MODEL_SPECS:
        model_path = model_dir / spec["filename"]
        if not model_path.is_file():
            logger.warning("Optional base model '%s' not found at %s; skipping.", spec["id"], model_path)
            continue
        try:
            base_pipe = joblib.load(model_path)
            base_pipe.predict_proba(warmup_row)
            csv_stats = comparison_metrics.get(spec["csv_key"], spec["default_metrics"])
            committee_models.append(
                {
                    "id": spec["id"],
                    "name": spec["name"],
                    "meta_weight": meta_weights.get(spec["id"], spec["default_weight"]),
                    "pipeline": base_pipe,
                    "cv_f1": csv_stats["cv_f1"],
                    "test_accuracy": csv_stats["test_accuracy"],
                    "test_roc_auc": csv_stats["test_roc_auc"],
                }
            )
            models_loaded.append(spec["id"])
        except Exception as exc:
            logger.warning("Failed to load base model '%s': %s", spec["id"], exc)

    application.state.model_dir = str(model_dir)
    application.state.pipeline = pipeline
    application.state.committee_models = committee_models
    application.state.models_loaded = models_loaded
    application.state.feature_order = feature_order
    application.state.metrics = metrics
    application.state.model_name = metrics.get("model", "Stacking Meta-Classifier")


@asynccontextmanager
async def lifespan(application: FastAPI):
    application.state.pipeline = None
    application.state.committee_models = []
    application.state.models_loaded = []
    application.state.load_error = None
    application.state.rate_limiter.reset()
    try:
        _load_artifacts(application)
        logger.info(
            "Loaded %d model(s) from %s: %s",
            len(application.state.models_loaded),
            application.state.model_dir,
            ", ".join(application.state.models_loaded),
        )
    except Exception as exc:  # keep serving so clients get a clear 503 instead of "connection refused"
        application.state.pipeline = None
        application.state.committee_models = []
        application.state.models_loaded = []
        application.state.load_error = f"{type(exc).__name__}: {exc}"
        logger.exception("Model failed to load; API is running in degraded mode (503 on /health and /predict)")
    yield


class _AppState(State):
    """Starlette State storing keys in __dict__ as well as _state for pytest 9 monkeypatch compatibility."""

    def __setattr__(self, key: str, value: Any) -> None:
        if key == "_state":
            super().__setattr__(key, value)
        else:
            self._state[key] = value
            object.__setattr__(self, key, value)

    def __delattr__(self, key: str) -> None:
        self._state.pop(key, None)
        if key in self.__dict__:
            object.__delattr__(self, key)


app = FastAPI(
    title="Loan Approval Prediction API",
    description=(
        "FastAPI web app and inference service serving the 50/50 balanced Stacking Meta-Classifier "
        "(Decision Tree + Gradient Boosting + Random Forest -> Logistic Regression).\n\n"
        "All errors share one JSON envelope: `error`, `message`, `status_code`, `path`, "
        "`request_id`, `detail`."
    ),
    version="1.3.0",
    lifespan=lifespan,
)

app.state = _AppState()
app.state.rate_limiter = SlidingWindowRateLimiter(
    max_requests=RATE_LIMIT_MAX_REQUESTS,
    window_seconds=RATE_LIMIT_WINDOW_SECONDS,
)


# ------------------------------------------------------------- request middleware
@app.middleware("http")
async def request_context_and_guards(request: Request, call_next):
    """Assign a request id, enforce Content-Type (415), body size (413), and rate limit (429)."""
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

        limiter: SlidingWindowRateLimiter = request.app.state.rate_limiter
        allowed, retry_after = limiter.check(get_client_ip(request))
        if not allowed:
            return error_response(
                request, 429, "rate_limit_exceeded",
                "Rate limit exceeded. Please wait a few seconds and try again.",
                headers={"Retry-After": str(retry_after)},
            )

    response = await call_next(request)
    response.headers[REQUEST_ID_HEADER] = request_id
    return response


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount(
    "/static",
    StaticFiles(directory=str(STATIC_DIR), check_dir=False),
    name="static",
)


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


def _predict_probs(pipeline: Any, df: pd.DataFrame) -> np.ndarray:
    try:
        probs = np.asarray(pipeline.predict_proba(df)[:, 1], dtype=float)
    except Exception as exc:
        logger.exception("Model inference failed")
        raise APIError(
            500, "inference_failed", "The model failed to score this request.",
            detail=type(exc).__name__,
        ) from exc
    if not np.all(np.isfinite(probs)):
        raise APIError(500, "inference_failed", "The model returned a non-finite probability.")
    return probs


def score(records: list[dict[str, Any]]) -> np.ndarray:
    pipeline = require_model()
    df = build_feature_df(records, app.state.feature_order)
    return _predict_probs(pipeline, df)


# ---------------------------------------------------------------------- endpoints
@app.get("/", include_in_schema=False)
def root():
    index_file = STATIC_DIR / "index.html"
    if index_file.is_file():
        return FileResponse(index_file, media_type="text/html")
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
        "models_loaded": list(getattr(app.state, "models_loaded", ["stacking"])),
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


@app.get("/api/config", tags=["Web App"], responses={503: ERROR_RESPONSES[503]})
def api_config() -> dict[str, Any]:
    """Return currency rates, dataset statistics, input ranges, and 8 verified presets."""
    require_model()
    metrics = app.state.metrics
    return {
        "currency": CURRENCY_CONFIG,
        "threshold": DECISION_THRESHOLD,
        "dataset_stats": {
            "rows": 4269,
            "features": len(app.state.feature_order),
            "test_rows": 854,
            "test_accuracy": float(metrics.get("accuracy", 0.9813)),
            "test_roc_auc": float(metrics.get("roc_auc", 0.9987)),
            "test_pr_auc": float(metrics.get("pr_auc", 0.9992)),
        },
        "ranges": FEATURE_RANGES,
        "presets": VERIFIED_PRESETS,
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


@app.post(
    "/predict/committee",
    response_model=CommitteePredictionResponse,
    tags=["Inference"],
    responses=ERROR_RESPONSES,
)
def predict_committee(application: LoanApplication) -> CommitteePredictionResponse:
    """Score an application across the Stacking Meta-Classifier and all 3 base tree models."""
    pipeline = require_model()
    t0 = time.perf_counter()
    record = application.model_dump()
    df = build_feature_df([record], app.state.feature_order)

    meta_prob = float(_predict_probs(pipeline, df)[0])
    meta_pred: Literal["Approved", "Rejected"] = (
        "Approved" if meta_prob >= DECISION_THRESHOLD else "Rejected"
    )

    votes: list[BaseModelVote] = []
    for entry in getattr(app.state, "committee_models", []):
        base_prob = float(_predict_probs(entry["pipeline"], df)[0])
        base_pred: Literal["Approved", "Rejected"] = (
            "Approved" if base_prob >= DECISION_THRESHOLD else "Rejected"
        )
        votes.append(
            BaseModelVote(
                id=entry["id"],
                name=entry["name"],
                meta_weight=entry["meta_weight"],
                prediction=base_pred,
                approval_probability=round(base_prob, 4),
                cv_f1=entry["cv_f1"],
                test_accuracy=entry["test_accuracy"],
                test_roc_auc=entry["test_roc_auc"],
            )
        )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    approved_votes = sum(1 for v in votes if v.prediction == "Approved")
    rejected_votes = len(votes) - approved_votes
    imputed_fields = [col for col in ASSET_COLS if record.get(col) is None]

    return CommitteePredictionResponse(
        prediction=meta_pred,
        approval_probability=round(meta_prob, 4),
        confidence_band=confidence_band(meta_prob),
        threshold=DECISION_THRESHOLD,
        model_name=app.state.model_name,
        inference_ms=elapsed_ms,
        consensus=CommitteeConsensus(
            approved_votes=approved_votes,
            rejected_votes=rejected_votes,
            total_voters=len(votes),
            summary=build_consensus_summary(approved_votes, rejected_votes),
        ),
        committee=votes,
        drivers=build_drivers(application, imputed_fields),
        imputed_fields=imputed_fields,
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


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)
