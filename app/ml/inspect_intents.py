
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "bitext_cleaned.csv"
)

df = pd.read_csv(DATA_PATH)

target_intents = [
    "track_order",
    "track_refund",
    "delivery_period"
]

print("\n========== INTENT-CATEGORY MAPPING ==========")

print(
    df[df["intent"].isin(target_intents)]
    .groupby(["intent", "category"])
    .size()
    .to_string()
)

print("\n========== TRAINING EXAMPLES ==========")

for intent in target_intents:

    subset = df[df["intent"] == intent]

    print(f"\n--- {intent} ---")
    print("Total examples:", len(subset))

    print(
        subset[["instruction", "category"]]
        .sample(min(10, len(subset)), random_state=42)
        .to_string(index=False)
    )
