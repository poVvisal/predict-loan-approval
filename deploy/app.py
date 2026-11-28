"""Standalone FastAPI inference service for the 50/50 balanced Loan Approval Stacking model.

Designed to run cleanly on a 1 GiB RAM AWS Free Tier EC2 instance (t2.micro / t3.micro)
with zero dependency on the repository root directory.
"""

from __future__ import annotations

import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

DECISION_THRESHOLD = 0.50
CATEGORICAL_COLS = frozenset({"education", "self_employed"})


def resolve_model_dir() -> Path:
    """Locate the exported model directory (MODEL_DIR env -> ./model -> ../model)."""
    here = Path(__file__).resolve().parent
    env_dir = os.getenv("MODEL_DIR")
    candidates = [
        Path(env_dir) if env_dir else None,
        here / "model",
        here.parent / "model",
    ]
    for candidate in candidates:
        if candidate and (candidate / "loan_pipeline.joblib").is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        "Could not find 'loan_pipeline.joblib'. Set MODEL_DIR or place the 'model/' folder "
        "next to app.py (or one level up in 2submit/model/)."
    )


class LoanApplication(BaseModel):
    """Single retail loan application payload with strict domain validation."""

    model_config = ConfigDict(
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
        }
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


@asynccontextmanager
async def lifespan(application: FastAPI):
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
    yield


app = FastAPI(
    title="Loan Approval Prediction API",
    description=(
        "FastAPI inference service serving the 50/50 balanced Stacking Meta-Classifier "
        "(Decision Tree + Gradient Boosting + Random Forest -> Logistic Regression)."
    ),
    version="1.1.0",
    lifespan=lifespan,
)


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")


@app.get("/health", tags=["System"])
def health() -> dict[str, Any]:
    """Liveness and model-readiness check."""
    loaded = hasattr(app.state, "pipeline") and app.state.pipeline is not None
    if not loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {
        "status": "ok",
        "model_loaded": True,
        "model_name": app.state.model_name,
        "training_strategy": app.state.metrics.get("training_strategy", "random_undersampling_50_50"),
    }


@app.get("/model-info", tags=["System"])
def model_info() -> dict[str, Any]:
    """Return model metadata, canonical input features, and held-out test metrics."""
    if not hasattr(app.state, "pipeline"):
        raise HTTPException(status_code=503, detail="Model not loaded")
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


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
def predict(application: LoanApplication) -> PredictionResponse:
    """Score a single loan application (synchronous so scikit-learn runs in Starlette's threadpool)."""
    t0 = time.perf_counter()
    df = build_feature_df([application.model_dump()], app.state.feature_order)
    prob = float(app.state.pipeline.predict_proba(df)[0, 1])
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return PredictionResponse(
        prediction="Approved" if prob >= DECISION_THRESHOLD else "Rejected",
        approval_probability=round(prob, 4),
        confidence_band=confidence_band(prob),
        threshold=DECISION_THRESHOLD,
        model_name=app.state.model_name,
        inference_ms=elapsed_ms,
    )


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Inference"])
def predict_batch(payload: BatchLoanRequest) -> BatchPredictionResponse:
    """Score up to 200 loan applications in a single vectorized call."""
    t0 = time.perf_counter()
    records = [item.model_dump() for item in payload.applications]
    df = build_feature_df(records, app.state.feature_order)
    probs = app.state.pipeline.predict_proba(df)[:, 1]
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
