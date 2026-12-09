"""
Customer Churn Prediction - FastAPI server
==========================================
Run:  uvicorn api:app
Env:  CHURN_MODEL_PATH (default: churn_model.pkl next to this file)

GET  /         health + model info
POST /predict  one customer (all 19 raw fields required; unknown fields -> 422)

Risk bands are relative to the validation-chosen decision threshold t:
    High   : p >= t          (also churn_predicted = true)
    Medium : t/2 <= p < t
    Low    : p < t/2
"""
import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, Request

from schema import FEATURES, CustomerFeatures

MODEL_PATH = Path(os.environ.get("CHURN_MODEL_PATH", Path(__file__).parent / "churn_model.pkl"))


def risk_level(p, threshold):
    if p >= threshold:
        return "High"
    return "Medium" if p >= threshold / 2 else "Low"


@asynccontextmanager
async def lifespan(app):
    path = Path(os.environ.get("CHURN_MODEL_PATH", MODEL_PATH))
    if not path.exists():
        raise RuntimeError(f"Model file not found: {path}. Run `python train.py` first.")
    app.state.bundle = joblib.load(path)
    yield


app = FastAPI(
    title="Customer Churn Prediction API",
    description="Churn probability from a logistic-regression pipeline.",
    version="2.0.0",
    lifespan=lifespan,
)


@app.get("/")
def home(request: Request):
    b = request.app.state.bundle
    return {"message": "Churn Prediction API is running", "threshold": b["threshold"]}


@app.post("/predict")
def predict(customer: CustomerFeatures, request: Request):
    b = request.app.state.bundle
    row = pd.DataFrame([customer.model_dump()])[FEATURES]
    prob = float(b["model"].predict_proba(row)[0, 1])
    t = b["threshold"]
    return {
        "churn_probability": round(prob, 3),
        "churn_predicted": prob >= t,
        "threshold_used": t,
        "risk_level": risk_level(prob, t),
    }
