"""
Customer Churn Prediction — FastAPI Backend
============================================
Serves real-time churn predictions via REST API.

Run:
    uvicorn api:app --reload

Endpoints:
    GET  /         — health check
    POST /predict  — predict churn probability for a customer
"""

from fastapi import FastAPI, HTTPException
import joblib
import pandas as pd

app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predicts customer churn probability using logistic regression.",
    version="1.0.0"
)

# Load trained model
model = joblib.load("churn_model.pkl")

THRESHOLD = 0.4  # probability threshold for churn classification


# ==============================
# ROUTES
# ==============================

@app.get("/")
def home():
    return {
        "message": "Churn Prediction API is running",
        "usage"  : "POST /predict with customer data to get churn probability"
    }


@app.post("/predict")
def predict(data: dict):
    """
    Predict churn probability for a single customer.

    Example request body:
    {
        "tenure": 12,
        "MonthlyCharges": 65.5,
        "TotalCharges": 786.0,
        "Contract_One year": 0,
        "Contract_Two year": 1,
        ...
    }
    """
    try:
        df = pd.DataFrame([data])

        # One-hot encode any categorical fields passed as raw strings
        df = pd.get_dummies(df)

        # Align with training feature set — fills missing columns with 0
        df = df.reindex(columns=model.feature_names_in_, fill_value=0)

        prob = model.predict_proba(df)[0][1]
        prediction = int(prob >= THRESHOLD)

        return {
            "churn_probability": round(float(prob), 3),
            "churn_predicted"  : bool(prediction),
            "threshold_used"   : THRESHOLD,
            "risk_level"       : "High" if prob >= 0.6 else "Medium" if prob >= 0.4 else "Low"
        }

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
