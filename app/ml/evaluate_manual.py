
from pathlib import Path

import pandas as pd
import joblib

from sklearn.metrics import accuracy_score, classification_report


# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "manual_test_cases.csv"

CATEGORY_MODEL_PATH = PROJECT_ROOT / "models" / "category_classifier.joblib"
INTENT_MODEL_PATH = PROJECT_ROOT / "models" / "intent_classifier.joblib"


# --------------------------------------------------
# 2. LOAD DATA AND MODELS
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

category_model = joblib.load(CATEGORY_MODEL_PATH)
intent_model = joblib.load(INTENT_MODEL_PATH)

required_columns = [
    "instruction",
    "expected_category",
    "expected_intent"
]

if not all(col in df.columns for col in required_columns):
    raise ValueError("Required columns are missing.")

if df[required_columns].isnull().any().any():
    raise ValueError("Missing values found in manual test dataset.")

X = df["instruction"].astype(str)

# Actual labels
y_category = df["expected_category"].astype(str)
y_intent = df["expected_intent"].astype(str)


# --------------------------------------------------
# 3. PREDICTIONS
# --------------------------------------------------

df["predicted_category"] = category_model.predict(X)
df["predicted_intent"] = intent_model.predict(X)

df["category_correct"] = (
    df["expected_category"] == df["predicted_category"]
)

df["intent_correct"] = (
    df["expected_intent"] == df["predicted_intent"]
)


# --------------------------------------------------
# 4. CATEGORY EVALUATION
# --------------------------------------------------

category_accuracy = accuracy_score(
    y_category,
    df["predicted_category"]
)

print("\n========== CATEGORY EVALUATION ==========")

print(f"Accuracy: {category_accuracy:.4f}")
print("\nClassification Report:")

print(
    classification_report(
        y_category,
        df["predicted_category"],
        zero_division=0
    )
)


# --------------------------------------------------
# 5. INTENT EVALUATION
# --------------------------------------------------

intent_accuracy = accuracy_score(
    y_intent,
    df["predicted_intent"]
)

print("\n========== INTENT EVALUATION ==========")

print(f"Accuracy: {intent_accuracy:.4f}")
print("\nClassification Report:")

print(
    classification_report(
        y_intent,
        df["predicted_intent"],
        zero_division=0
    )
)


# --------------------------------------------------
# 6. INCORRECT PREDICTIONS
# --------------------------------------------------

print("\n========== INCORRECT CATEGORY PREDICTIONS ==========")

print(
    df.loc[
        ~df["category_correct"],
        [
            "instruction",
            "expected_category",
            "predicted_category"
        ]
    ].to_string(index=False)
)


print("\n========== INCORRECT INTENT PREDICTIONS ==========")

print(
    df.loc[
        ~df["intent_correct"],
        [
            "instruction",
            "expected_intent",
            "predicted_intent"
        ]
    ].to_string(index=False)
)


# --------------------------------------------------
# 7. SAVE EVALUATION RESULTS
# --------------------------------------------------

RESULT_PATH = PROJECT_ROOT / "data" / "processed" / "manual_evaluation_results.csv"

df.to_csv(RESULT_PATH, index=False)

print("\nEvaluation results saved to:")
print(RESULT_PATH)
