from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
import pandas as pd
import joblib
import json
import os
from datetime import datetime

import drift

# ── Load model ───────────────────────────────────────────────────────────────
model = joblib.load("failure_predictor.pkl")  # swapped to v2 model — see README

FEATURE_NAMES = ["cpu", "memory", "latency", "requests", "error_rate"]
MODEL_LOADED_AT = datetime.now().isoformat()

# Cost-optimal decision threshold (replaces hardcoded 0.5/0.8 from v1).
# Selected via train_v2.py to minimize expected cost assuming a missed
# failure (false negative) costs 10x an unnecessary alert (false positive).
# Falls back to this literal if model_meta_v2.json isn't present.
DEFAULT_THRESHOLD = 0.1736
HIGH_RISK_MULTIPLIER = 2.0  # HIGH risk band = 2x the base decision threshold


def _load_threshold() -> float:
    meta_path = "model_meta_v2.json"
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        return float(meta.get("chosen_threshold", DEFAULT_THRESHOLD))
    return DEFAULT_THRESHOLD


DECISION_THRESHOLD = _load_threshold()

app = FastAPI(
    title="Microservice Failure Prediction API",
    description="Predicts microservice failures using XGBoost. Includes batch prediction, feature importance, model metadata, and live drift monitoring.",
    version="3.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup_event():
    """
    Load the training data distribution as the drift reference baseline.
    If the v2 dataset isn't present, drift endpoints report not_initialized
    instead of crashing the API.
    """
    try:
        drift.load_reference("final_dataset_v2.csv")
        print("[startup] Drift reference distribution loaded from final_dataset_v2.csv")
    except FileNotFoundError:
        print("[startup] WARNING: final_dataset_v2.csv not found — /drift will report not_initialized")


# ── Schemas ──────────────────────────────────────────────────────────────────
class Metrics(BaseModel):
    cpu:        float = Field(..., ge=0, le=100,   description="CPU usage percent")
    memory:     float = Field(..., ge=0, le=100,   description="Memory usage percent")
    latency:    float = Field(..., ge=0,            description="Response latency in ms")
    requests:   int   = Field(..., ge=0,            description="Number of active requests")
    error_rate: float = Field(..., ge=0, le=100,   description="Error rate percent")

    @field_validator("cpu", "memory", "error_rate")
    @classmethod
    def must_be_percentage(cls, v):
        if not (0 <= v <= 100):
            raise ValueError("Must be between 0 and 100")
        return v


class ServiceMetrics(BaseModel):
    service: str
    metrics: Metrics


# ── Shared prediction logic ───────────────────────────────────────────────────
def run_prediction(m: Metrics) -> dict:
    data = pd.DataFrame([{
        "cpu":        m.cpu,
        "memory":     m.memory,
        "latency":    m.latency,
        "requests":   m.requests,
        "error_rate": m.error_rate,
    }])

    probability = float(model.predict_proba(data)[0][1])
    prediction = int(probability >= DECISION_THRESHOLD)

    # Risk bands derived from the cost-optimal threshold rather than fixed
    # 0.5/0.8 round numbers. MEDIUM starts at the cost-optimal threshold;
    # HIGH starts at a configurable multiple of it.
    high_cutoff = min(DECISION_THRESHOLD * HIGH_RISK_MULTIPLIER, 0.95)
    if probability >= high_cutoff:
        risk = "HIGH"
    elif probability >= DECISION_THRESHOLD:
        risk = "MEDIUM"
    else:
        risk = "LOW"

    root_cause = "Normal Operation"
    if m.memory > 90:
        root_cause = "Memory Saturation"
    elif m.cpu > 90:
        root_cause = "CPU Overload"
    elif m.error_rate > 10:
        root_cause = "Error Spike"
    elif m.latency > 1000:
        root_cause = "Latency Surge"

    # Feed the live drift monitor on every prediction request
    drift.record_live_sample({
        "cpu": m.cpu, "memory": m.memory, "latency": m.latency,
        "requests": m.requests, "error_rate": m.error_rate,
    })

    return {
        "prediction":          prediction,
        "failure_probability": round(probability, 4),
        "risk":                risk,
        "root_cause":          root_cause,
        "decision_threshold":  round(DECISION_THRESHOLD, 4),
    }


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/")
def home():
    return {"message": "Microservice Failure Prediction API v3.0 is running"}


@app.get("/health")
def health():
    return {
        "status":       "healthy",
        "model_loaded": True,
        "version":      "3.0.0",
        "loaded_at":    MODEL_LOADED_AT,
        "decision_threshold": DECISION_THRESHOLD,
    }


# Single prediction (original endpoint — unchanged so existing code still works)
@app.post("/predict")
def predict(metrics: Metrics):
    return run_prediction(metrics)


# Batch prediction — all 3 services in 1 HTTP call
@app.post("/predict/batch")
def predict_batch(services: list[ServiceMetrics]):
    """
    Accept metrics for multiple services in one request.
    Reduces 3 round-trips to 1 — used by the dashboard.
    """
    if len(services) > 10:
        raise HTTPException(status_code=400, detail="Max 10 services per batch")

    results = {}
    for item in services:
        results[item.service] = run_prediction(item.metrics)

    return {"results": results, "count": len(results)}


# Feature importance — which metric drives predictions most
@app.get("/feature-importance")
def feature_importance():
    """
    Returns XGBoost feature importances.
    Tells you which metric (cpu/memory/latency/etc) matters most for failure prediction.
    """
    importances = model.feature_importances_
    ranked = sorted(
        [
            {
                "feature":    name,
                "importance": round(float(imp), 6),
                "importance_pct": round(float(imp) * 100, 2),
            }
            for name, imp in zip(FEATURE_NAMES, importances)
        ],
        key=lambda x: x["importance"],
        reverse=True,
    )
    return {
        "feature_importance": ranked,
        "most_important":     ranked[0]["feature"],
        "note": "Higher value = stronger driver of failure prediction. "
                "See /drift for SHAP-based per-prediction explanations (offline, in model_v2/shap_summary.png).",
    }


# Model metadata — algorithm, training info, evaluation metrics
@app.get("/model-info")
def model_info():
    """
    Returns model metadata and evaluation results.
    Loaded from model_meta_v2.json if available, otherwise falls back to
    model_meta.json (v1), otherwise returns defaults.

    For v2 files, flattens the cost-optimal-threshold XGBoost metrics to
    top-level fields (algorithm, accuracy, f1_score, precision, recall,
    cv_f1_mean, train_samples, test_samples) for backward compatibility
    with the existing dashboard, while still returning the full
    model_comparison breakdown for anyone who wants the detailed numbers.
    """
    if os.path.exists("model_meta_v2.json"):
        with open("model_meta_v2.json") as f:
            meta = json.load(f)

        comparison = meta.get("model_comparison", {})
        xgb_tuned = comparison.get("xgboost_tuned", {})
        xgb_optimal = comparison.get("xgboost_cost_optimal_threshold", {})
        optimal_metrics = xgb_optimal.get("metrics", {})

        flattened = {
            "algorithm": "XGBoostClassifier (tuned, cost-optimal threshold)",
            "accuracy": optimal_metrics.get("accuracy"),
            "f1_score": optimal_metrics.get("f1"),
            "precision": optimal_metrics.get("precision"),
            "recall": optimal_metrics.get("recall"),
            "cv_f1_mean": xgb_tuned.get("cv_f1"),
            "train_samples": meta.get("train_rows"),
            "test_samples": meta.get("test_rows"),
        }

        return {**flattened, **meta}

    if os.path.exists("model_meta.json"):
        with open("model_meta.json") as f:
            return json.load(f)

    return {
        "algorithm":        "XGBoostClassifier",
        "note":             "model_meta_v2.json not found — run model/train_v2.py to generate it",
        "features":         FEATURE_NAMES,
        "trained_at":       "unknown",
    }


# Drift monitoring — compares live request distributions to training baseline
@app.get("/drift")
def drift_report():
    """
    Population Stability Index (PSI) drift report.

    Compares the rolling window of recent live /predict inputs against the
    training data distribution. PSI < 0.1 = stable, 0.1-0.25 = moderate
    shift worth investigating, > 0.25 = significant shift, model likely
    needs retraining.

    This closes the loop on the project's premise: it's not enough to
    predict failure once at training time, you also need to know when the
    model itself has stopped applying to current conditions.
    """
    return drift.compute_drift_report()
