
from pathlib import Path

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.pipeline import FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score


# --------------------------------------------------
# 1. PATHS AND CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "bitext_cleaned.csv"
MANUAL_PATH = PROJECT_ROOT / "data" / "processed" / "manual_test_cases.csv"

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

RANDOM_STATE = 42
TEST_SIZE = 0.20


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)
manual_df = pd.read_csv(MANUAL_PATH)

required_data_columns = ["instruction", "category", "intent"]
required_manual_columns = [
    "instruction",
    "expected_category",
    "expected_intent"
]

if not all(col in df.columns for col in required_data_columns):
    raise ValueError("Training dataset is missing required columns.")

if not all(col in manual_df.columns for col in required_manual_columns):
    raise ValueError("Manual dataset is missing required columns.")

if df[required_data_columns].isnull().any().any():
    raise ValueError("Missing values found in training dataset.")

if manual_df[required_manual_columns].isnull().any().any():
    raise ValueError("Missing values found in manual dataset.")

df["instruction"] = df["instruction"].astype(str).str.strip()
manual_df["instruction"] = manual_df["instruction"].astype(str).str.strip()

if manual_df["instruction"].duplicated().any():
    raise ValueError("Duplicate instructions found in manual test dataset.")

print("\n========== DATASET INFORMATION ==========")
print("Training records:", len(df))
print("Manual test records:", len(manual_df))


# --------------------------------------------------
# 3. MODEL CONFIGURATIONS
# --------------------------------------------------

def create_models():

    models = {}

    # Experiment A: Existing baseline
    models["A_Word_LR"] = Pipeline([
        (
            "features",
            TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=2,
                max_df=0.95,
                sublinear_tf=True
            )
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=RANDOM_STATE
            )
        )
    ])

    # Experiment B: Word TF-IDF + LinearSVC
    models["B_Word_SVC"] = Pipeline([
        (
            "features",
            TfidfVectorizer(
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
                random_state=RANDOM_STATE,
                max_iter=5000
            )
        )
    ])

    # Experiment C: Combined word and character TF-IDF
    combined_features = FeatureUnion([
        (
            "word",
            TfidfVectorizer(
                analyzer="word",
                ngram_range=(1, 2),
                min_df=2,
                max_df=0.95,
                sublinear_tf=True,
                max_features=100000
            )
        ),
        (
            "char",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                min_df=2,
                sublinear_tf=True,
                max_features=150000
            )
        )
    ])

    models["C_Word_Char_SVC"] = Pipeline([
        ("features", combined_features),
        (
            "classifier",
            LinearSVC(
                class_weight="balanced",
                random_state=RANDOM_STATE,
                max_iter=5000
            )
        )
    ])

    return models


# --------------------------------------------------
# 4. EXPERIMENT FUNCTION
# --------------------------------------------------

all_metrics = []
all_errors = []


def evaluate_model(
    model_name,
    target_name,
    model,
    X_train,
    X_test,
    y_train,
    y_test,
    manual_X,
    manual_y
):

    print("\n" + "=" * 60)
    print(f"TARGET: {target_name.upper()}")
    print(f"MODEL: {model_name}")
    print("=" * 60)

    # Train
    model.fit(X_train, y_train)

    # Original test split
    test_predictions = model.predict(X_test)

    test_accuracy = accuracy_score(y_test, test_predictions)
    test_macro_f1 = f1_score(
        y_test, test_predictions, average="macro"
    )
    test_weighted_f1 = f1_score(
        y_test, test_predictions, average="weighted"
    )

    # Manual evaluation
    manual_predictions = model.predict(manual_X)

    manual_accuracy = accuracy_score(manual_y, manual_predictions)
    manual_macro_f1 = f1_score(
        manual_y, manual_predictions, average="macro"
    )
    manual_weighted_f1 = f1_score(
        manual_y, manual_predictions, average="weighted"
    )

    print("\n--- ORIGINAL TEST SET ---")
    print(f"Accuracy: {test_accuracy:.4f}")
    print(f"Macro F1: {test_macro_f1:.4f}")
    print(f"Weighted F1: {test_weighted_f1:.4f}")

    print("\n--- MANUAL TEST SET ---")
    print(f"Accuracy: {manual_accuracy:.4f}")
    print(f"Macro F1: {manual_macro_f1:.4f}")
    print(f"Weighted F1: {manual_weighted_f1:.4f}")

    all_metrics.append({
        "target": target_name,
        "model": model_name,
        "test_accuracy": test_accuracy,
        "test_macro_f1": test_macro_f1,
        "test_weighted_f1": test_weighted_f1,
        "manual_accuracy": manual_accuracy,
        "manual_macro_f1": manual_macro_f1,
        "manual_weighted_f1": manual_weighted_f1
    })

    # Record manual mistakes
    for text, actual, predicted in zip(
        manual_X,
        manual_y,
        manual_predictions
    ):

        if actual != predicted:
            all_errors.append({
                "target": target_name,
                "model": model_name,
                "instruction": text,
                "expected": actual,
                "predicted": predicted
            })


# --------------------------------------------------
# 5. TRAIN AND EVALUATE BOTH CLASSIFIERS
# --------------------------------------------------

for target_name in ["category", "intent"]:

    print("\n\n")
    print("#" * 60)
    print(f"STARTING {target_name.upper()} EXPERIMENTS")
    print("#" * 60)

    X = df["instruction"]

    y = df[target_name]

    manual_label_column = f"expected_{target_name}"

    manual_X = manual_df["instruction"]
    manual_y = manual_df[manual_label_column]

    # Validate manual labels
    unknown_labels = set(manual_y.unique()) - set(y.unique())

    if unknown_labels:
        raise ValueError(
            f"Unknown {target_name} labels in manual dataset: "
            f"{unknown_labels}"
        )

    # Same split settings for all model comparisons
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    models = create_models()

    for model_name, model in models.items():

        evaluate_model(
            model_name=model_name,
            target_name=target_name,
            model=model,
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            manual_X=manual_X,
            manual_y=manual_y
        )


# --------------------------------------------------
# 6. SAVE COMPARISON RESULTS
# --------------------------------------------------

metrics_df = pd.DataFrame(all_metrics)

metrics_path = OUTPUT_DIR / "classifier_experiment_metrics.csv"

metrics_df.to_csv(metrics_path, index=False)

errors_df = pd.DataFrame(all_errors)

errors_path = OUTPUT_DIR / "classifier_experiment_errors.csv"

errors_df.to_csv(errors_path, index=False)

print("\n\n========== FINAL MODEL COMPARISON ==========")

print(
    metrics_df.sort_values(
        by=["target", "manual_macro_f1"],
        ascending=[True, False]
    ).to_string(index=False)
)

print("\nMetrics saved to:")
print(metrics_path)

print("\nManual errors saved to:")
print(errors_path)

print("\nExperiment completed.")
