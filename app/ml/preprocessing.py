
from pathlib import Path
import re
import html

import pandas as pd


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "customer_support_tickets.csv"
)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

OUTPUT_PATH = (
    PROCESSED_DIR
    / "tickets_cleaned.csv"
)


# --------------------------------------------------
# 2. TEXT CLEANING FUNCTION
# --------------------------------------------------

def clean_text(text):
    """
    Normalize customer support text.

    Operations:
    - Handle missing values
    - Decode HTML entities
    - Remove HTML tags
    - Convert text to lowercase
    - Normalize whitespace

    Important words such as 'not' and 'never'
    are preserved.
    """

    if pd.isna(text):
        return ""

    text = str(text)

    # Decode HTML entities
    text = html.unescape(text)

    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)

    # Convert to lowercase
    text = text.lower()

    # Replace repeated whitespace with one space
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# --------------------------------------------------
# 3. LOAD RAW DATASET
# --------------------------------------------------

def load_dataset():

    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {RAW_DATA_PATH}"
        )

    try:
        df = pd.read_csv(RAW_DATA_PATH, encoding="utf-8")
    except UnicodeDecodeError:
        df = pd.read_csv(RAW_DATA_PATH, encoding="latin-1")

    return df


# --------------------------------------------------
# 4. PREPARE MODEL DATA
# --------------------------------------------------

def prepare_dataset(df):

    required_columns = [
        "Ticket Subject",
        "Ticket Description",
        "Ticket Type"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Keep only columns needed for category classification.
    # This excludes personal information and unrelated fields.
    data = df[required_columns].copy()

    # Handle missing text
    data["Ticket Subject"] = (
        data["Ticket Subject"].fillna("")
    )

    data["Ticket Description"] = (
        data["Ticket Description"].fillna("")
    )

    # Combine subject and description
    data["ticket_text"] = (
        data["Ticket Subject"].astype(str)
        + " "
        + data["Ticket Description"].astype(str)
    )

    # Clean combined text
    data["ticket_text"] = data["ticket_text"].apply(
        clean_text
    )

    # Remove records with empty text
    data = data[data["ticket_text"].str.strip() != ""]

    # Remove records without a target label
    data["Ticket Type"] = data["Ticket Type"].astype("string").str.strip()

    data = data.dropna(subset=["Ticket Type"])

    data = data[data["Ticket Type"] != ""]

    # Keep only the final columns
    processed_data = data[
        ["ticket_text", "Ticket Type"]
    ].copy()

    processed_data = processed_data.rename(
        columns={"Ticket Type": "ticket_category"}
    )

    return processed_data


# --------------------------------------------------
# 5. MAIN EXECUTION
# --------------------------------------------------

def main():

    print("Loading raw dataset...")

    df = load_dataset()

    print("Preparing customer support tickets...")

    processed_data = prepare_dataset(df)

    # Create output directory
    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save processed data
    processed_data.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8"
    )

    print("\n========== PREPROCESSING SUMMARY ==========")

    print("Original records:", len(df))
    print("Processed records:", len(processed_data))

    print(
        "Removed records:",
        len(df) - len(processed_data)
    )

    print("\nCategory distribution:")

    print(
        processed_data["ticket_category"].value_counts()
    )

    print("\nSample processed records:")

    # Show text samples locally for inspection
    print(
        processed_data.head(3).to_string(index=False)
    )

    print("\nProcessed dataset saved at:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
