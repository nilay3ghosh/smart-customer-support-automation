
from pathlib import Path

import pandas as pd
import joblib

from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "models" / "ticket_classifier.joblib"

TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train_data.csv"
TEST_PATH = PROJECT_ROOT / "data" / "processed" / "test_data.csv"

REPORT_DIR = PROJECT_ROOT / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD DATA AND MODEL
# --------------------------------------------------

train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

model = joblib.load(MODEL_PATH)

X_train = train_df["ticket_text"]
y_train = train_df["ticket_category"]

X_test = test_df["ticket_text"]
y_test = test_df["ticket_category"]


# --------------------------------------------------
# 3. MODEL PREDICTIONS
# --------------------------------------------------

y_pred = model.predict(X_test)


# --------------------------------------------------
# 4. BASELINE MODEL
# --------------------------------------------------

baseline = DummyClassifier(strategy="most_frequent")

baseline.fit(X_train, y_train)

baseline_pred = baseline.predict(X_test)


# --------------------------------------------------
# 5. PERFORMANCE COMPARISON
# --------------------------------------------------

print("\n========== PERFORMANCE COMPARISON ==========")

print(
    "Baseline Accuracy:",
    round(accuracy_score(y_test, baseline_pred), 4)
)

print(
    "ML Model Accuracy:",
    round(accuracy_score(y_test, y_pred), 4)
)

print(
    "Baseline Macro F1:",
    round(f1_score(y_test, baseline_pred, average="macro"), 4)
)

print(
    "ML Model Macro F1:",
    round(f1_score(y_test, y_pred, average="macro"), 4)
)


# --------------------------------------------------
# 6. CLASSIFICATION REPORT
# --------------------------------------------------

print("\n========== CLASSIFICATION REPORT ==========")

report = classification_report(
    y_test,
    y_pred,
    zero_division=0
)

print(report)

report_path = REPORT_DIR / "classification_report.txt"

with open(report_path, "w", encoding="utf-8") as file:
    file.write(report)


# --------------------------------------------------
# 7. CONFUSION MATRIX
# --------------------------------------------------

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=model.classes_
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=model.classes_
)

display.plot(
    xticks_rotation=45,
    cmap="Blues"
)

plt.title("Customer Support Ticket Classification")
plt.tight_layout()

matrix_path = REPORT_DIR / "confusion_matrix.png"

plt.savefig(matrix_path, dpi=300)
plt.show()

print("\nEvaluation completed.")
print("Report saved:", report_path)
print("Confusion matrix saved:", matrix_path)
