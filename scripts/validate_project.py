
from pathlib import Path
import os
import sys

from dotenv import load_dotenv

# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Add project root to Python module search path.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")


# --------------------------------------------------
# 2. REQUIRED FILE CHECK
# --------------------------------------------------

required_files = [
    "models/category_classifier.joblib",
    "models/intent_classifier.joblib",
    "vectorstore/support.index",
    "vectorstore/metadata.json",
    "data/knowledge_base/shipping_policy.md",
    "data/knowledge_base/refund_policy.md",
    "data/knowledge_base/payment_policy.md",
]

print("\n========== PROJECT FILE CHECK ==========")

all_files_exist = True

for relative_path in required_files:
    file_path = PROJECT_ROOT / relative_path
    exists = file_path.exists()

    print(f"{'OK' if exists else 'MISSING'}: {relative_path}")

    if not exists:
        all_files_exist = False


# --------------------------------------------------
# 3. ENVIRONMENT CHECK
# --------------------------------------------------

print("\n========== ENVIRONMENT CHECK ==========")

groq_key_exists = bool(os.getenv("GROQ_API_KEY"))

print(
    "GROQ_API_KEY:",
    "Found" if groq_key_exists else "Missing"
)


# --------------------------------------------------
# 4. MODEL PREDICTION CHECK
# --------------------------------------------------

print("\n========== MODEL PREDICTION CHECK ==========")

classifier_passed = False

try:
    from app.ml.predict import predict_ticket

    result = predict_ticket(
        "I want to know where my order is."
    )

    print("Predicted category:", result["predicted_category"])
    print("Predicted intent:", result["predicted_intent"])

    classifier_passed = True
    print("Classifier test: PASSED")

except Exception as error:
    print("Classifier test: FAILED")
    print(type(error).__name__, error)


# --------------------------------------------------
# 5. RAG RETRIEVAL CHECK
# --------------------------------------------------

print("\n========== RAG RETRIEVAL CHECK ==========")

rag_passed = False

try:
    from app.rag.retriever import retrieve_documents

    results = retrieve_documents(
        "How long does standard delivery take?",
        top_k=3
    )

    if results:
        print("Retrieved documents:", len(results))
        print("Top source:", results[0]["source"])

        rag_passed = True
        print("RAG retrieval test: PASSED")

    else:
        print("RAG retrieval test: FAILED - no documents returned")

except Exception as error:
    print("RAG retrieval test: FAILED")
    print(type(error).__name__, error)


# --------------------------------------------------
# 6. FINAL VALIDATION SUMMARY
# --------------------------------------------------

print("\n========== VALIDATION SUMMARY ==========")

print("Files:", "PASSED" if all_files_exist else "FAILED")
print("Groq configuration:", "PASSED" if groq_key_exists else "FAILED")
print("Classifier:", "PASSED" if classifier_passed else "FAILED")
print("RAG retrieval:", "PASSED" if rag_passed else "FAILED")

if all([
    all_files_exist,
    groq_key_exists,
    classifier_passed,
    rag_passed
]):
    print("\nPROJECT VALIDATION: PASSED")
else:
    print("\nPROJECT VALIDATION: INCOMPLETE")

print("\nNote: This is prototype validation, not production certification.")
