
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "training_data.csv"
)


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

print("\n========== DATASET INFORMATION ==========")
print("Total records:", len(df))
print("Unique categories:", df["ticket_category"].nunique())


# --------------------------------------------------
# 3. CONVERT TEXT INTO TF-IDF FEATURES
# --------------------------------------------------

vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
    sublinear_tf=True
)

X = vectorizer.fit_transform(df["ticket_text"])

feature_names = vectorizer.get_feature_names_out()


# --------------------------------------------------
# 4. FIND IMPORTANT WORDS PER CATEGORY
# --------------------------------------------------

print("\n========== IMPORTANT WORDS BY CATEGORY ==========")

for category in sorted(df["ticket_category"].unique()):

    category_indices = (
        df["ticket_category"] == category
    ).values

    category_matrix = X[category_indices]

    mean_scores = category_matrix.mean(axis=0).A1

    top_indices = mean_scores.argsort()[-15:][::-1]

    top_words = [
        feature_names[index]
        for index in top_indices
    ]

    print(f"\nCATEGORY: {category}")
    print("Important terms:", top_words)


# --------------------------------------------------
# 5. DISPLAY ACTUAL TICKET EXAMPLES
# --------------------------------------------------

print("\n========== SAMPLE TICKETS BY CATEGORY ==========")

for category in sorted(df["ticket_category"].unique()):

    print(f"\nCATEGORY: {category}")

    samples = df.loc[
        df["ticket_category"] == category,
        "ticket_text"
    ].head(3)

    for number, text in enumerate(samples, start=1):
        print(f"\nExample {number}:")
        print(text)


# --------------------------------------------------
# 6. CHECK CATEGORY TEXT SIMILARITY
# --------------------------------------------------

print("\n========== CATEGORY TEXT SIMILARITY ==========")

category_vectors = {}

for category in sorted(df["ticket_category"].unique()):

    indices = (
        df["ticket_category"] == category
    ).values

    category_vectors[category] = X[indices].mean(axis=0)

for category_a in category_vectors:

    similarities = []

    for category_b in category_vectors:

        score = (
            category_vectors[category_a]
            @ category_vectors[category_b].T
        ).A1[0]

        similarities.append(
            (category_b, round(float(score), 4))
        )

    print(f"\n{category_a}:")
    print(similarities)


print("\nText analysis completed.")
