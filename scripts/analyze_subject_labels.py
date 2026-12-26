
from pathlib import Path

import pandas as pd


# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "customer_support_tickets.csv"
)


# --------------------------------------------------
# 2. LOAD ORIGINAL DATA
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

print("\n========== ORIGINAL DATASET ==========")

print("Total records:", len(df))

print("\nAvailable columns:")
print(df.columns.tolist())


# --------------------------------------------------
# 3. SUBJECT AND CATEGORY DISTRIBUTION
# --------------------------------------------------

print("\n========== TICKET TYPE DISTRIBUTION ==========")

print(df["Ticket Type"].value_counts())


print("\n========== TICKET SUBJECT DISTRIBUTION ==========")

print("Unique subjects:", df["Ticket Subject"].nunique())

print("\nMost common subjects:")
print(df["Ticket Subject"].value_counts().head(30))


# --------------------------------------------------
# 4. SUBJECT VS TICKET TYPE
# --------------------------------------------------

print("\n========== SUBJECT VS TICKET TYPE ==========")

subject_category = pd.crosstab(
    df["Ticket Subject"],
    df["Ticket Type"]
)

print(subject_category.head(40))


# --------------------------------------------------
# 5. SUBJECT LABEL CONSISTENCY
# --------------------------------------------------

print("\n========== SUBJECT LABEL CONSISTENCY ==========")

subject_label_counts = (
    df.groupby("Ticket Subject")["Ticket Type"]
    .nunique()
)

consistent_subjects = (
    subject_label_counts[subject_label_counts == 1]
)

conflicting_subjects = (
    subject_label_counts[subject_label_counts > 1]
)

print("Subjects with one consistent category:",
      len(consistent_subjects))

print("Subjects with multiple categories:",
      len(conflicting_subjects))


# --------------------------------------------------
# 6. DISPLAY EXAMPLES
# --------------------------------------------------

print("\n========== SUBJECT AND DESCRIPTION EXAMPLES ==========")

for category in sorted(df["Ticket Type"].dropna().unique()):

    print(f"\nCATEGORY: {category}")

    samples = df.loc[
        df["Ticket Type"] == category,
        ["Ticket Subject", "Ticket Description"]
    ].head(5)

    for _, row in samples.iterrows():

        print("\nSubject:", row["Ticket Subject"])

        print(
            "Description:",
            str(row["Ticket Description"])[:350]
        )


print("\nAnalysis completed.")
