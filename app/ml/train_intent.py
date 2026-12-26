
from pathlib import Path

import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score, classification_report


# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "bitext_cleaned.csv"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "intent_classifier.joblib"

MODEL_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD AND VALIDATE DATA
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

required_columns = ["instruction", "intent"]

if not all(column in df.columns for column in required_columns):
    raise ValueError(f"Dataset must contain columns: {required_columns}")

df = df.dropna(subset=required_columns).copy()

X = df["instruction"].astype(str)
y = df["intent"].astype(str)

print("\n========== INTENT DATASET ==========")
print("Total records:", len(df))
print("Unique intents:", y.nunique())


# --------------------------------------------------
# 3. TRAIN-TEST SPLIT
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# --------------------------------------------------
# 4. WORD TF-IDF + LINEAR SVC
# --------------------------------------------------

model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95,
            sublinear_tf=True
        )
    ),
    (
        "classifier",
        LinearSVC(
            class_weight="balanced",
            random_state=42,
            max_iter=10000
        )
    )
])


# --------------------------------------------------
# 5. TRAIN MODEL
# --------------------------------------------------

print("\nTraining intent classifier...")

model.fit(X_train, y_train)


# --------------------------------------------------
# 6. EVALUATION
# --------------------------------------------------

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)
macro_f1 = f1_score(y_test, predictions, average="macro")
weighted_f1 = f1_score(y_test, predictions, average="weighted")

print("\n========== INTENT MODEL RESULTS ==========")
print(f"Accuracy:   {accuracy:.4f}")
print(f"Macro F1:   {macro_f1:.4f}")
print(f"Weighted F1:{weighted_f1:.4f}")

print("\n========== CLASSIFICATION REPORT ==========")
print(classification_report(y_test, predictions, zero_division=0))


# --------------------------------------------------
# 7. SAVE MODEL
# --------------------------------------------------

joblib.dump(model, MODEL_PATH)

print("\nIntent model saved successfully:")
print(MODEL_PATH)
