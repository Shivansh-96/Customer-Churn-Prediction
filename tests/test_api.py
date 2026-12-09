import os
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import train  # noqa: E402
import api  # noqa: E402

VALID = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
    "tenure": 1, "PhoneService": "No", "MultipleLines": "No phone service",
    "InternetService": "DSL", "OnlineSecurity": "No", "OnlineBackup": "Yes",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
    "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 29.85, "TotalCharges": 29.85,
}


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    out = tmp_path_factory.mktemp("model")
    train.train(ROOT / "Churn.csv", out)
    os.environ["CHURN_MODEL_PATH"] = str(out / "churn_model.pkl")
    with TestClient(api.app) as c:
        yield c


def test_health(client):
    assert client.get("/").status_code == 200


def test_valid_prediction(client):
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["churn_probability"] <= 1
    assert body["risk_level"] in {"Low", "Medium", "High"}
    assert body["churn_predicted"] == (body["risk_level"] == "High")


def test_misspelled_field_rejected(client):
    bad = {k: v for k, v in VALID.items() if k != "tenure"} | {"tenur": 999}
    assert client.post("/predict", json=bad).status_code == 422


def test_partial_payload_rejected(client):
    assert client.post("/predict", json={"tenure": 12}).status_code == 422
    assert client.post("/predict", json={}).status_code == 422


def test_bad_values_rejected(client):
    assert client.post("/predict", json=VALID | {"tenure": -1}).status_code == 422
    assert client.post("/predict", json=VALID | {"Contract": "Weekly"}).status_code == 422
    assert client.post("/predict", json=VALID | {"MonthlyCharges": "abc"}).status_code == 422


def test_extra_field_rejected(client):
    assert client.post("/predict", json=VALID | {"foo": 1}).status_code == 422


def test_risk_bands():
    assert api.risk_level(0.6, 0.5) == "High"
    assert api.risk_level(0.3, 0.5) == "Medium"
    assert api.risk_level(0.1, 0.5) == "Low"


def test_missing_model_fails_clearly(tmp_path, monkeypatch):
    monkeypatch.setenv("CHURN_MODEL_PATH", str(tmp_path / "nope.pkl"))
    with pytest.raises(RuntimeError, match="python train.py"):
        with TestClient(api.app):
            pass
