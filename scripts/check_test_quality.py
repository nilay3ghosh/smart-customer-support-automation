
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

text = df["ticket_text"].fillna("").astype(str)

print("\n========== TEXT QUALITY REPORT ==========")

# 1. Check placeholder frequency
placeholder_mask = text.str.contains(
    r"\{[^}]+\}",
    regex=True
)

print(
    "\nRecords containing placeholders:",
    placeholder_mask.sum()
)

# 2. Show common placeholders
import re
from collections import Counter

placeholders = []

for message in text:
    placeholders.extend(
        re.findall(r"\{([^}]+)\}", message)
    )

print("\nCommon placeholders:")
print(Counter(placeholders).most_common(15))

# 3. Check exact duplicate messages
print(
    "\nDuplicate ticket messages:",
    text.duplicated().sum()
)

# 4. Check unique message count
print(
    "Unique ticket messages:",
    text.nunique()
)

# 5. Check empty messages
print(
    "Empty messages:",
    (text.str.strip() == "").sum()
)

# 6. Check message length
print("\nMessage length statistics:")
print(text.str.len().describe())

# 7. Check category-wise message duplication
print("\nDuplicate messages within categories:")

print(
    df.groupby("ticket_category")["ticket_text"]
    .apply(lambda x: x.duplicated().sum())
)

print("\nText quality inspection completed.")
