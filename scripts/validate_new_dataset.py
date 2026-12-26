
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
    / "bitext_customer_support.csv"
)


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

print("\n========== DATASET VALIDATION ==========")

print("Total records:", len(df))


# --------------------------------------------------
# 3. EXACT DUPLICATE CHECK
# --------------------------------------------------

print("\n========== DUPLICATE CHECK ==========")

print(
    "Complete duplicate rows:",
    df.duplicated().sum()
)

print(
    "Duplicate instructions:",
    df["instruction"].duplicated().sum()
)

# Normalize text for duplicate analysis.
df["normalized_instruction"] = (
    df["instruction"]
    .astype(str)
    .str.lower()
    .str.strip()
    .str.replace(r"\s+", " ", regex=True)
)

print(
    "Duplicate normalized instructions:",
    df["normalized_instruction"].duplicated().sum()
)


# --------------------------------------------------
# 4. CONFLICTING LABEL CHECK
# --------------------------------------------------

print("\n========== LABEL CONSISTENCY ==========")

instruction_labels = (
    df.groupby("normalized_instruction")
    .agg(
        unique_categories=("category", "nunique"),
        unique_intents=("intent", "nunique"),
        occurrences=("instruction", "size")
    )
)

category_conflicts = instruction_labels[
    instruction_labels["unique_categories"] > 1
]

intent_conflicts = instruction_labels[
    instruction_labels["unique_intents"] > 1
]

print(
    "Unique messages with conflicting categories:",
    len(category_conflicts)
)

print(
    "Unique messages with conflicting intents:",
    len(intent_conflicts)
)

print(
    "Repeated messages with consistent labels:",
    len(
        instruction_labels[
            (instruction_labels["occurrences"] > 1)
            & (instruction_labels["unique_categories"] == 1)
            & (instruction_labels["unique_intents"] == 1)
        ]
    )
)


# --------------------------------------------------
# 5. INTENT TO CATEGORY MAPPING
# --------------------------------------------------

print("\n========== INTENT-CATEGORY MAPPING ==========")

intent_mapping = (
    df.groupby("intent")["category"]
    .nunique()
)

inconsistent_intents = intent_mapping[
    intent_mapping > 1
]

print(
    "Intents mapped to multiple categories:",
    len(inconsistent_intents)
)

if len(inconsistent_intents) > 0:

    print("\nInconsistent intent names:")
    print(inconsistent_intents)

    print("\nDetailed mapping:")
    print(
        df[
            df["intent"].isin(inconsistent_intents.index)
        ][["intent", "category"]]
        .drop_duplicates()
        .sort_values("intent")
        .to_string(index=False)
    )


# --------------------------------------------------
# 6. PLACEHOLDER CHECK
# --------------------------------------------------

print("\n========== PLACEHOLDER CHECK ==========")

placeholder_mask = df["instruction"].str.contains(
    r"\{\{.*?\}\}",
    regex=True,
    na=False
)

print(
    "Messages containing placeholders:",
    placeholder_mask.sum()
)

print(
    "Placeholder percentage:",
    round(placeholder_mask.mean() * 100, 2),
    "%"
)

print("\nSample placeholder messages:")

print(
    df.loc[
        placeholder_mask,
        "instruction"
    ].head(10).to_string(index=False)
)


# --------------------------------------------------
# 7. TEXT LENGTH CHECK
# --------------------------------------------------

print("\n========== TEXT LENGTH ==========")

df["text_length"] = df["instruction"].str.len()

print(df["text_length"].describe())


# --------------------------------------------------
# 8. CATEGORY DISTRIBUTION
# --------------------------------------------------

print("\n========== CATEGORY DISTRIBUTION ==========")

print(df["category"].value_counts())


# --------------------------------------------------
# 9. INTENT DISTRIBUTION
# --------------------------------------------------

print("\n========== INTENT DISTRIBUTION ==========")

print(df["intent"].value_counts())


print("\nDataset quality analysis completed.")
