"""
Customer Churn Prediction — Model Training
==========================================
Dataset : Telco Customer Churn (IBM Sample Dataset)
Model   : Logistic Regression with threshold optimization
Target  : Predict customer churn (binary classification)

Usage:
    python train.py
    Saves trained model to churn_model.pkl
"""

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score


# ==============================
# 1. LOAD & CLEAN DATA
# ==============================
df = pd.read_csv("Churn.csv")

# Fix TotalCharges — some entries are whitespace, coerce to numeric
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["TotalCharges"].fillna(df["TotalCharges"].median(), inplace=True)

# Drop non-predictive ID column
df = df.drop("customerID", axis=1)

# Encode target
df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})


# ==============================
# 2. FEATURES & SPLIT
# ==============================
X = df.drop("Churn", axis=1)
y = df["Churn"]

# One-hot encode categorical features
X = pd.get_dummies(X, drop_first=True)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"Train size : {len(X_train)}")
print(f"Test size  : {len(X_test)}")
print(f"Churn rate : {y.mean():.1%}")


# ==============================
# 3. MODEL
# ==============================
# class_weight="balanced" compensates for class imbalance (~27% churn)
model = LogisticRegression(max_iter=2000, class_weight="balanced")
model.fit(X_train, y_train)


# ==============================
# 4. THRESHOLD OPTIMIZATION
# ==============================
# Default threshold (0.5) misses many churners — we evaluate multiple thresholds
# to find the best balance between precision and recall for churn detection.

probs = model.predict_proba(X_test)[:, 1]

print("\n" + "=" * 50)
print("Threshold Analysis")
print("=" * 50)

for threshold in [0.3, 0.4, 0.5, 0.6]:
    preds = (probs >= threshold).astype(int)
    print(f"\nThreshold: {threshold}")
    print(classification_report(y_test, preds, target_names=["No Churn", "Churn"]))

# Final evaluation at chosen threshold (0.4 — better recall for churn class)
THRESHOLD = 0.4
final_preds = (probs >= THRESHOLD).astype(int)

print("=" * 50)
print(f"Final Model — Threshold: {THRESHOLD}")
print("=" * 50)
print(f"Accuracy : {accuracy_score(y_test, final_preds):.3f}")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, final_preds))
print("\nClassification Report:")
print(classification_report(y_test, final_preds, target_names=["No Churn", "Churn"]))


# ==============================
# 5. SAVE MODEL
# ==============================
joblib.dump(model, "churn_model.pkl")
print("\nModel saved to churn_model.pkl")
