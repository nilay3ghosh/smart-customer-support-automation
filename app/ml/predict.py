
from pathlib import Path

import joblib
import numpy as np


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CATEGORY_MODEL_PATH = PROJECT_ROOT / "models" / "category_classifier.joblib"
INTENT_MODEL_PATH = PROJECT_ROOT / "models" / "intent_classifier.joblib"


# --------------------------------------------------
# 2. LOAD TRAINED MODELS
# --------------------------------------------------

if not CATEGORY_MODEL_PATH.exists():
    raise FileNotFoundError(
        "Category model not found. Run the category training script first."
    )

if not INTENT_MODEL_PATH.exists():
    raise FileNotFoundError(
        "Intent model not found. Run the intent training script first."
    )

category_model = joblib.load(CATEGORY_MODEL_PATH)
intent_model = joblib.load(INTENT_MODEL_PATH)


# --------------------------------------------------
# 3. GENERIC TOP-K PREDICTION
# --------------------------------------------------

def get_top_predictions(model, text, label_name, top_k=3):

    classes = model.classes_

    if hasattr(model, "predict_proba"):
        values = model.predict_proba([text])[0]
        score_type = "probability"

    elif hasattr(model, "decision_function"):
        values = np.asarray(model.decision_function([text]))

        # Handle binary classification output.
        if values.ndim == 1:
            if len(classes) == 2:
                values = np.array([-values[0], values[0]])
            else:
                values = values.reshape(1, -1)

        values = values.flatten()
        score_type = "decision_score"

    else:
        raise TypeError(
            "Model must support predict_proba() or decision_function()."
        )

    top_indices = np.argsort(values)[-top_k:][::-1]

    predictions = [
        {
            label_name: str(classes[i]),
            "score": round(float(values[i]), 4)
        }
        for i in top_indices
    ]

    return predictions, score_type


# --------------------------------------------------
# 4. MAIN TICKET PREDICTION
# --------------------------------------------------

def predict_ticket(ticket_text):

    if not isinstance(ticket_text, str) or not ticket_text.strip():
        raise ValueError("Please provide a valid customer message.")

    ticket_text = ticket_text.strip()

    category_top3, category_score_type = get_top_predictions(
        category_model,
        ticket_text,
        "category"
    )

    intent_top3, intent_score_type = get_top_predictions(
        intent_model,
        ticket_text,
        "intent"
    )

    return {
        "ticket_text": ticket_text,

        "predicted_category": category_top3[0]["category"],
        "predicted_intent": intent_top3[0]["intent"],

        "category_top3": category_top3,
        "intent_top3": intent_top3,

        "category_score_type": category_score_type,
        "intent_score_type": intent_score_type
    }


# --------------------------------------------------
# 5. TEST THE PREDICTION FUNCTION
# --------------------------------------------------

if __name__ == "__main__":

    print("\n========== SMART CUSTOMER SUPPORT ==========")

    while True:

        user_input = input("\nEnter customer message (or type 'exit'): ")

        if user_input.strip().lower() == "exit":
            print("Exiting prediction system.")
            break

        try:
            result = predict_ticket(user_input)

            print("\nPredicted Category:", result["predicted_category"])
            print("Predicted Intent:", result["predicted_intent"])

            print("\n========== TOP 3 CATEGORY PREDICTIONS ==========")
            for item in result["category_top3"]:
                print(item["category"], "-", item["score"])

            print("\nCategory score type:", result["category_score_type"])

            print("\n========== TOP 3 INTENT PREDICTIONS ==========")
            for item in result["intent_top3"]:
                print(item["intent"], "-", item["score"])

            print("\nIntent score type:", result["intent_score_type"])

        except (ValueError, TypeError) as error:
            print("Error:", error)
