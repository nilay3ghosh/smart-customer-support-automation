
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "tickets_cleaned.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "training_data.csv"
)

df = pd.read_csv(INPUT_PATH)

print("\n========== FINAL DATASET CLEANING ==========")

original_count = len(df)

# Find unique category count for each message
label_counts = (
    df.groupby("ticket_text")["ticket_category"]
    .nunique()
)

# Identify messages having conflicting labels
conflicting_messages = label_counts[
    label_counts > 1
].index

print(
    "Conflicting unique messages:",
    len(conflicting_messages)
)

# Remove every row belonging to conflicting messages
clean_df = df[
    ~df["ticket_text"].isin(conflicting_messages)
].copy()

# Remove duplicate messages with consistent labels
clean_df = clean_df.drop_duplicates(
    subset=["ticket_text"],
    keep="first"
)

# Reset row index
clean_df = clean_df.reset_index(drop=True)

# Save final dataset
clean_df.to_csv(
    OUTPUT_PATH,
    index=False,
    encoding="utf-8"
)

print("\nOriginal records:", original_count)
print("Final records:", len(clean_df))
print("Removed records:", original_count - len(clean_df))

print("\nFinal category distribution:")
print(clean_df["ticket_category"].value_counts())

print(
    "\nRemaining duplicate messages:",
    clean_df["ticket_text"].duplicated().sum()
)

print("\nSaved final dataset:")
print(OUTPUT_PATH)
