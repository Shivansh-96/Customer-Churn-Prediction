"""
Customer Churn Prediction - training
====================================
Data   : IBM Telco Customer Churn (Churn.csv)
Model  : sklearn Pipeline (impute/scale numerics, one-hot categoricals) + LogisticRegression
Split  : stratified 60 / 20 / 20 train / validation / test
Threshold: chosen on the VALIDATION set only (maximises F2, i.e. recall-weighted);
           the TEST set is used once, for the final reported metrics.

Usage:
    python train.py [--data Churn.csv] [--out-dir .]
Writes churn_model.pkl (model + threshold + feature list) and metrics.json.
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, fbeta_score, precision_score,
                             recall_score, roc_auc_score, accuracy_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from schema import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES

SEED = 42
BETA = 2.0  # F2: recall counts 4x as much as precision (missing a churner is costlier)
THRESHOLD_GRID = np.round(np.arange(0.05, 0.96, 0.01), 2)


def load_data(path):
    df = pd.read_csv(path)
    # TotalCharges is blank for customers with tenure == 0 (no bill yet) -> 0.0
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df.loc[(df["tenure"] == 0) & df["TotalCharges"].isna(), "TotalCharges"] = 0.0
    X = df[FEATURES].copy()
    y = df["Churn"].map({"No": 0, "Yes": 1})
    return X, y


def build_pipeline():
    pre = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])
    return Pipeline([("pre", pre),
                     ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))])


def pick_threshold(y_val, p_val):
    scores = [fbeta_score(y_val, (p_val >= t).astype(int), beta=BETA) for t in THRESHOLD_GRID]
    return float(THRESHOLD_GRID[int(np.argmax(scores))])


def report(y, p, t):
    pred = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {
        "n": int(len(y)), "churn_rate": round(float(y.mean()), 4),
        "accuracy": round(accuracy_score(y, pred), 4),
        "precision": round(precision_score(y, pred), 4),
        "recall": round(recall_score(y, pred), 4),
        f"f{int(BETA)}": round(fbeta_score(y, pred, beta=BETA), 4),
        "roc_auc": round(roc_auc_score(y, p), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def train(data_path="Churn.csv", out_dir="."):
    X, y = load_data(data_path)
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=SEED)  # 0.25*0.8 = 0.2

    model = build_pipeline().fit(X_train, y_train)
    p_val = model.predict_proba(X_val)[:, 1]
    threshold = pick_threshold(y_val, p_val)
    p_test = model.predict_proba(X_test)[:, 1]

    metrics = {
        "threshold": threshold,
        "threshold_criterion": f"max F{int(BETA)} on validation set",
        "split": {"train": len(X_train), "val": len(X_val), "test": len(X_test)},
        "validation": report(y_val, p_val, threshold),
        "test": report(y_test, p_test, threshold),
        "test_at_default_0.5": report(y_test, p_test, 0.5),
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "threshold": threshold, "features": FEATURES}, out / "churn_model.pkl")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="Churn.csv")
    ap.add_argument("--out-dir", default=".")
    a = ap.parse_args()
    m = train(a.data, a.out_dir)
    print(json.dumps(m, indent=2))
    print(f"\nSaved {Path(a.out_dir) / 'churn_model.pkl'} and metrics.json")
