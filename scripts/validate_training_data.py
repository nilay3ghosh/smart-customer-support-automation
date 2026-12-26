
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "tickets_cleaned.csv"
)

df = pd.read_csv(DATA_PATH)

print("\n========== TRAINING DATA VALIDATION ==========")

# 1. Identify duplicate messages
duplicate_mask = df["ticket_text"].duplicated(keep=False)

duplicates = df[duplicate_mask].copy()

print("\nTotal rows involved in duplicate messages:", len(duplicates))

# 2. Check whether duplicate messages have conflicting labels
label_counts = (
    df.groupby("ticket_text")["ticket_category"]
    .nunique()
)

conflicting_texts = label_counts[label_counts > 1]

print(
    "\nUnique messages with conflicting categories:",
    len(conflicting_texts)
)

if len(conflicting_texts) > 0:
    print("\nConflicting examples:")

    conflict_df = df[
        df["ticket_text"].isin(conflicting_texts.index)
    ]

    for text, group in conflict_df.groupby("ticket_text"):
        print("\nMessage:", text[:150])
        print("Labels:", group["ticket_category"].unique())

# 3. Count duplicate messages with consistent labels
consistent_duplicate_count = (
    len(duplicates) -
    len(
        df[df["ticket_text"].isin(conflicting_texts.index)]
    )
)

print(
    "\nRows involved in consistent duplicate messages:",
    consistent_duplicate_count
)

# 4. Category distribution
print("\nCategory distribution:")
print(df["ticket_category"].value_counts())

# 5. Check label consistency
print(
    "\nMissing category labels:",
    df["ticket_category"].isna().sum()
)

# 6. Summary
print("\n========== VALIDATION DECISION ==========")

if len(conflicting_texts) > 0:
    print("WARNING: Conflicting duplicate labels found.")
else:
    print("PASS: No conflicting duplicate labels found.")

print("\nValidation completed.")
