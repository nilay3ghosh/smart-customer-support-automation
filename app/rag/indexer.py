
from pathlib import Path
import json

import faiss
from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# 1. PATHS AND CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

KNOWLEDGE_BASE_DIR = PROJECT_ROOT / "data" / "knowledge_base"
VECTORSTORE_DIR = PROJECT_ROOT / "vectorstore"

INDEX_PATH = VECTORSTORE_DIR / "support.index"
METADATA_PATH = VECTORSTORE_DIR / "metadata.json"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 700
CHUNK_OVERLAP = 100


# --------------------------------------------------
# 2. LOAD DOCUMENTS
# --------------------------------------------------

def load_documents():

    documents = []

    for file_path in KNOWLEDGE_BASE_DIR.glob("*.md"):

        text = file_path.read_text(encoding="utf-8").strip()

        if text:
            documents.append({
                "source": file_path.name,
                "text": text
            })

    if not documents:
        raise FileNotFoundError(
            f"No Markdown documents found in {KNOWLEDGE_BASE_DIR}"
        )

    return documents


# --------------------------------------------------
# 3. SPLIT DOCUMENTS INTO CHUNKS
# --------------------------------------------------

def split_into_chunks(documents):

    chunks = []

    for document in documents:

        text = document["text"]
        start = 0
        chunk_number = 0

        while start < len(text):

            end = start + CHUNK_SIZE

            # Avoid cutting a word in half.
            if end < len(text):
                boundary = text.rfind(" ", start, end)

                if boundary > start:
                    end = boundary

            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append({
                    "chunk_id": f"{document['source']}_{chunk_number}",
                    "source": document["source"],
                    "text": chunk_text
                })

                chunk_number += 1

            if end >= len(text):
                break

            start = max(end - CHUNK_OVERLAP, start + 1)

    return chunks


# --------------------------------------------------
# 4. GENERATE EMBEDDINGS
# --------------------------------------------------

def create_embeddings(chunks):

    model = SentenceTransformer(MODEL_NAME)

    texts = [chunk["text"] for chunk in chunks]

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    return embeddings


# --------------------------------------------------
# 5. BUILD AND SAVE FAISS INDEX
# --------------------------------------------------

def build_index():

    VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)

    documents = load_documents()
    chunks = split_into_chunks(documents)

    if not chunks:
        raise ValueError("No text chunks were generated.")

    print("\n========== KNOWLEDGE BASE ==========")
    print("Documents loaded:", len(documents))
    print("Chunks generated:", len(chunks))

    embeddings = create_embeddings(chunks)

    embeddings = embeddings.astype("float32")

    dimension = embeddings.shape[1]

    # Inner product on normalized vectors = cosine similarity.
    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    faiss.write_index(index, str(INDEX_PATH))

    with open(METADATA_PATH, "w", encoding="utf-8") as file:
        json.dump(chunks, file, indent=4, ensure_ascii=False)

    print("\n========== INDEX BUILD COMPLETE ==========")
    print("Embedding dimension:", dimension)
    print("FAISS vectors:", index.ntotal)
    print("Index saved:", INDEX_PATH)
    print("Metadata saved:", METADATA_PATH)


if __name__ == "__main__":
    build_index()
