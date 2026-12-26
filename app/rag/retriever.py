
from pathlib import Path
import json

import faiss
from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# 1. PATHS AND CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

VECTORSTORE_DIR = PROJECT_ROOT / "vectorstore"

INDEX_PATH = VECTORSTORE_DIR / "support.index"
METADATA_PATH = VECTORSTORE_DIR / "metadata.json"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


# --------------------------------------------------
# 2. LOAD INDEX, METADATA AND EMBEDDING MODEL
# --------------------------------------------------

if not INDEX_PATH.exists() or not METADATA_PATH.exists():
    raise FileNotFoundError(
        "FAISS index not found. Run app/rag/indexer.py first."
    )

index = faiss.read_index(str(INDEX_PATH))

with open(METADATA_PATH, "r", encoding="utf-8") as file:
    metadata = json.load(file)

embedding_model = SentenceTransformer(MODEL_NAME)


# --------------------------------------------------
# 3. RETRIEVE RELEVANT DOCUMENT CHUNKS
# --------------------------------------------------

def retrieve_documents(query, top_k=3):

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Please provide a valid search query.")

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    query_embedding = embedding_model.encode(
        [query.strip()],
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype("float32")

    search_k = min(top_k, index.ntotal)

    scores, indices = index.search(query_embedding, search_k)

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        chunk = metadata[int(idx)]

        results.append({
            "chunk_id": chunk["chunk_id"],
            "source": chunk["source"],
            "text": chunk["text"],
            "similarity_score": round(float(score), 4)
        })

    return results


# --------------------------------------------------
# 4. TEST RETRIEVAL
# --------------------------------------------------

if __name__ == "__main__":

    print("\n========== CUSTOMER SUPPORT RAG ==========")

    while True:

        query = input("\nEnter customer question (or type 'exit'): ")

        if query.strip().lower() == "exit":
            break

        try:
            results = retrieve_documents(query)

            print("\n========== RETRIEVED DOCUMENTS ==========")

            for number, result in enumerate(results, start=1):

                print(f"\n[S{number}]")
                print("Source:", result["source"])
                print("Similarity:", result["similarity_score"])
                print("Content:")
                print(result["text"])

        except ValueError as error:
            print("Error:", error)
