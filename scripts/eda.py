
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "customer_support_tickets.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "reports" / "eda"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATASET_PATH}"
    )

df = pd.read_csv(DATASET_PATH, encoding="utf-8")

print("\n========== DATASET SUMMARY ==========")
print("Rows:", len(df))
print("Columns:", len(df.columns))


# --------------------------------------------------
# 3. FIND COLUMNS SAFELY
# --------------------------------------------------

# Ignore capitalization and surrounding spaces
column_lookup = {
    str(column).strip().lower(): column
    for column in df.columns
}

def find_column(name):
    return column_lookup.get(name.strip().lower())


category_col = find_column("Ticket Type")
priority_col = find_column("Ticket Priority")
subject_col = find_column("Ticket Subject")
description_col = find_column("Ticket Description")


# --------------------------------------------------
# 4. MISSING VALUES
# --------------------------------------------------

missing_values = df.isnull().sum()

print("\n========== MISSING VALUES ==========")
print(missing_values)

missing_values = missing_values[missing_values > 0]

if not missing_values.empty:
    plt.figure(figsize=(10, 5))
    missing_values.sort_values().plot(kind="barh")
    plt.title("Missing Values by Column")
    plt.xlabel("Number of Missing Values")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "missing_values.png")
    plt.close()


# --------------------------------------------------
# 5. DUPLICATE RECORDS
# --------------------------------------------------

print("\n========== DUPLICATES ==========")
print("Complete duplicate rows:", df.duplicated().sum())

if "Ticket ID" in df.columns:
    print(
        "Duplicate Ticket IDs:",
        df["Ticket ID"].duplicated().sum()
    )


# --------------------------------------------------
# 6. CATEGORY DISTRIBUTION
# --------------------------------------------------

if category_col:
    print("\n========== TICKET CATEGORY ==========")
    print(df[category_col].value_counts(dropna=False))

    plt.figure(figsize=(9, 5))
    df[category_col].value_counts().plot(
        kind="bar",
        rot=30
    )
    plt.title("Ticket Category Distribution")
    plt.xlabel("Category")
    plt.ylabel("Number of Tickets")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "category_distribution.png")
    plt.close()
else:
    print("\nTicket Type column not found.")


# --------------------------------------------------
# 7. PRIORITY DISTRIBUTION
# --------------------------------------------------

if priority_col:
    print("\n========== TICKET PRIORITY ==========")
    print(df[priority_col].value_counts(dropna=False))

    plt.figure(figsize=(8, 5))
    df[priority_col].value_counts().plot(kind="bar")
    plt.title("Ticket Priority Distribution")
    plt.xlabel("Priority")
    plt.ylabel("Number of Tickets")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "priority_distribution.png")
    plt.close()
else:
    print("\nTicket Priority column not found.")


# --------------------------------------------------
# 8. TEXT LENGTH ANALYSIS
# --------------------------------------------------

if subject_col or description_col:

    subject = (
        df[subject_col].fillna("").astype(str)
        if subject_col
        else pd.Series("", index=df.index)
    )

    description = (
        df[description_col].fillna("").astype(str)
        if description_col
        else pd.Series("", index=df.index)
    )

    combined_text = (
        subject.str.strip() + " " + description.str.strip()
    ).str.strip()

    df["ticket_text_length"] = combined_text.str.len()

    print("\n========== TEXT LENGTH ==========")
    print(df["ticket_text_length"].describe())

    plt.figure(figsize=(9, 5))
    plt.hist(
        df["ticket_text_length"],
        bins=30,
        edgecolor="black"
    )
    plt.title("Customer Ticket Text Length")
    plt.xlabel("Characters")
    plt.ylabel("Number of Tickets")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "text_length_distribution.png")
    plt.close()

else:
    print("\nTicket Subject and Description columns not found.")


# --------------------------------------------------
# 9. CATEGORY VS PRIORITY
# --------------------------------------------------

if category_col and priority_col:
    print("\n========== CATEGORY VS PRIORITY ==========")

    cross_table = pd.crosstab(
        df[category_col],
        df[priority_col]
    )

    print(cross_table)

    cross_table.plot(
        kind="bar",
        stacked=True,
        figsize=(10, 6)
    )

    plt.title("Ticket Category vs Priority")
    plt.xlabel("Ticket Category")
    plt.ylabel("Number of Tickets")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "category_vs_priority.png")
    plt.close()


print("\nEDA completed.")
print("Charts saved inside:", OUTPUT_DIR)
