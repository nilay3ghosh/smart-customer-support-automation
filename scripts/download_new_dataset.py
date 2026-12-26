
from pathlib import Path
from datasets import load_dataset
import pandas as pd


# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

OUTPUT_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_PATH = OUTPUT_DIR / "bitext_customer_support.csv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Project root:", PROJECT_ROOT)
print("Output path:", OUTPUT_PATH)


# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

DATASET_ID = (
    "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
)

print("\nDownloading/loading dataset...")

dataset = load_dataset(DATASET_ID, split="train")

print("Dataset loaded successfully.")


# --------------------------------------------------
# 3. CONVERT TO PANDAS
# --------------------------------------------------

df = dataset.to_pandas()

print("\n========== DATASET INFORMATION ==========")

print("Rows:", len(df))
print("Columns:", df.columns.tolist())


# --------------------------------------------------
# 4. SAVE CSV
# --------------------------------------------------

print("\nSaving CSV...")

df.to_csv(
    OUTPUT_PATH,
    index=False,
    encoding="utf-8"
)

print("CSV export completed.")


# --------------------------------------------------
# 5. VERIFY FILE
# --------------------------------------------------

if OUTPUT_PATH.exists():

    print("\n========== EXPORT SUCCESS ==========")
    print("File exists:", OUTPUT_PATH.exists())
    print("File size:", round(OUTPUT_PATH.stat().st_size / (1024 * 1024), 2), "MB")

else:

    raise FileNotFoundError(
        f"CSV was not created at: {OUTPUT_PATH}"
    )
