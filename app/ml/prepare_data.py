
from pathlib import Path
import pandas as pd


# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "bitext_customer_support.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "bitext_cleaned.csv"
)

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

df = pd.read_csv(INPUT_PATH)

print("\n========== DATA PREPARATION ==========")

original_count = len(df)

print("Original records:", original_count)


# --------------------------------------------------
# 3. SELECT REQUIRED COLUMNS
# --------------------------------------------------

df = df[
    ["instruction", "category", "intent", "response"]
].copy()


# --------------------------------------------------
# 4. NORMALIZE TEXT
# --------------------------------------------------

df["instruction"] = (
    df["instruction"]
    .astype(str)
    .str.lower()
    .str.strip()
    .str.replace(r"\s+", " ", regex=True)
)

df["category"] = df["category"].str.strip().str.upper()

df["intent"] = df["intent"].str.strip().str.lower()

df["response"] = df["response"].astype(str).str.strip()


# --------------------------------------------------
# 5. REMOVE EMPTY RECORDS
# --------------------------------------------------

df = df.dropna(
    subset=["instruction", "category", "intent"]
)

df = df[
    (df["instruction"] != "")
    & (df["category"] != "")
    & (df["intent"] != "")
].copy()


# --------------------------------------------------
# 6. REMOVE DUPLICATE INSTRUCTIONS
# --------------------------------------------------

before_deduplication = len(df)

df = df.drop_duplicates(
    subset=["instruction"],
    keep="first"
).copy()

removed_duplicates = before_deduplication - len(df)


# --------------------------------------------------
# 7. RESET INDEX
# --------------------------------------------------

df = df.reset_index(drop=True)


# --------------------------------------------------
# 8. SAVE CLEANED DATASET
# --------------------------------------------------

df.to_csv(
    OUTPUT_PATH,
    index=False,
    encoding="utf-8"
)


# --------------------------------------------------
# 9. FINAL REPORT
# --------------------------------------------------

print("\n========== CLEANING SUMMARY ==========")

print("Original records:", original_count)

print("Final records:", len(df))

print("Removed duplicates:", removed_duplicates)

print(
    "Remaining duplicate instructions:",
    df["instruction"].duplicated().sum()
)

print("\nCategory distribution:")
print(df["category"].value_counts())

print("\nIntent distribution:")
print(df["intent"].value_counts())

print("\nUnique categories:", df["category"].nunique())

print("Unique intents:", df["intent"].nunique())

print("\nSaved dataset:")
print(OUTPUT_PATH)
