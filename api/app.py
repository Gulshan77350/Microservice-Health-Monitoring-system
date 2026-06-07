from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
import pandas as pd
import joblib
import json
import os
from datetime import datetime

# ── Load model ───────────────────────────────────────────────────────────────
model = joblib.load("failure_predictor.pkl")

FEATURE_NAMES = ["cpu", "memory", "latency", "requests", "error_rate"]
MODEL_LOADED_AT = datetime.now().isoformat()

app = FastAPI(
    title="Microservice Failure Prediction API",
    description="Predicts microservice failures using XGBoost. Includes batch prediction, feature importance, and model metadata.",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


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

    prediction  = model.predict(data)[0]
    probability = model.predict_proba(data)[0][1]

    if probability >= 0.8:
        risk = "HIGH"
    elif probability >= 0.5:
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

    return {
        "prediction":          int(prediction),
        "failure_probability": round(float(probability), 4),
        "risk":                risk,
        "root_cause":          root_cause,
    }


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/")
def home():
    return {"message": "Microservice Failure Prediction API v2.0 is running"}


@app.get("/health")
def health():
    return {
        "status":       "healthy",
        "model_loaded": True,
        "version":      "2.0.0",
        "loaded_at":    MODEL_LOADED_AT,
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
        "note": "Higher value = stronger driver of failure prediction",
    }


# Model metadata — algorithm, training info, evaluation metrics
@app.get("/model-info")
def model_info():
    """
    Returns model metadata and evaluation results.
    Loaded from model_meta.json if available, otherwise returns defaults.
    """
    meta_path = "model_meta.json"
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
    else:
        # Fallback defaults (replaced when you run updated train.py)
        meta = {
            "algorithm":        "XGBoostClassifier",
            "n_estimators":     100,
            "max_depth":        5,
            "learning_rate":    0.1,
            "accuracy":         1.0,
            "precision":        1.0,
            "recall":           1.0,
            "f1_score":         1.0,
            "cv_f1_mean":       1.0,
            "cv_f1_std":        0.0,
            "train_samples":    1073,
            "test_samples":     269,
            "features":         FEATURE_NAMES,
            "trained_at":       "unknown",
            "note":             "model_meta.json not found — run model/train.py to generate it",
        }

    return meta
