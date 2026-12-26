
from pathlib import Path
import pandas as pd

# 1. Locate the project and dataset
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "customer_support_tickets.csv"
)

# 2. Check whether the dataset exists
if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATASET_PATH}"
    )

# 3. Load the CSV
try:
    df = pd.read_csv(DATASET_PATH, encoding="utf-8")
except UnicodeDecodeError:
    df = pd.read_csv(DATASET_PATH, encoding="latin-1")

# 4. Basic dataset information
print("\n========== DATASET OVERVIEW ==========")
print("Shape:", df.shape)
print("Number of rows:", df.shape[0])
print("Number of columns:", df.shape[1])

# 5. Display column names and data types
print("\n========== COLUMN INFORMATION ==========")
print(df.dtypes)

# 6. Check missing values
print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# 7. Check duplicate records
print("\n========== DUPLICATE RECORDS ==========")
print("Duplicate rows:", df.duplicated().sum())

# 8. Display sample records
print("\n========== FIRST FIVE RECORDS ==========")
print(df.head())

# 9. Inspect candidate target columns
candidate_columns = [
    "Ticket Type",
    "Ticket Priority"
]

for column in candidate_columns:
    if column in df.columns:
        print(f"\n========== {column.upper()} DISTRIBUTION ==========")
        print(df[column].value_counts(dropna=False))
    else:
        print(f"\nColumn not found: {column}")

print("\nDataset inspection completed.")
