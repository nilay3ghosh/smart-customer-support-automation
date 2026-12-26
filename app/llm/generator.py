
from pathlib import Path
import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

from app.rag.retriever import retrieve_documents
from app.llm.prompts import SYSTEM_PROMPT, HUMAN_PROMPT


# --------------------------------------------------
# 1. ENVIRONMENT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(PROJECT_ROOT / ".env")


def get_config_value(key, default=None):
    value = os.getenv(key)

    if value:
        return value

    try:
        import streamlit as st
        return st.secrets.get(key, default)
    except Exception:
        return default


GROQ_API_KEY = get_config_value("GROQ_API_KEY")
GROQ_MODEL = get_config_value(
    "GROQ_MODEL",
    "openai/gpt-oss-20b"
)

if not GROQ_API_KEY:
    raise EnvironmentError(
        "GROQ_API_KEY is missing. Configure it in .env "
        "or Streamlit Cloud Secrets."
    )


# --------------------------------------------------
# 2. LLM CONFIGURATION
# --------------------------------------------------

llm = ChatGroq(
    model=GROQ_MODEL,
    temperature=0.1,
    api_key=GROQ_API_KEY
)

prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", HUMAN_PROMPT)
])

response_chain = prompt | llm


# --------------------------------------------------
# 3. GENERATE SUPPORT RESPONSE
# --------------------------------------------------

MIN_SIMILARITY_SCORE = 0.35


def generate_response(question):

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Please provide a valid customer question.")

    question = question.strip()

    # Retrieve relevant knowledge-base chunks.
    retrieved_documents = retrieve_documents(
        question,
        top_k=3
    )

    if not retrieved_documents:
        return {
            "question": question,
            "status": "insufficient_context",
            "response": (
                "I’m unable to find sufficient information in the "
                "available support documents to answer this question. "
                "Please contact the support team for further assistance."
            ),
            "sources": [],
            "retrieval_scores": []
        }

    # Check the strongest retrieval result.
    best_score = retrieved_documents[0]["similarity_score"]

    if best_score < MIN_SIMILARITY_SCORE:
        return {
            "question": question,
            "status": "insufficient_context",
            "response": (
                "I’m unable to find sufficient information in the "
                "available support documents to answer this question. "
                "Please contact the support team for further assistance."
            ),
            "sources": [],
            "retrieval_scores": [
                {
                    "source": doc["source"],
                    "score": doc["similarity_score"]
                }
                for doc in retrieved_documents
            ]
        }

    # Prepare context with source labels.
    context_parts = []
    sources = []

    for number, document in enumerate(retrieved_documents, start=1):

        source_label = f"S{number}"

        context_parts.append(
            f"[{source_label}]\n"
            f"Source: {document['source']}\n"
            f"Content: {document['text']}"
        )

        sources.append({
            "label": source_label,
            "source": document["source"],
            "similarity_score": document["similarity_score"]
        })

    context = "\n\n".join(context_parts)

    # Generate grounded answer.
    result = response_chain.invoke({
        "question": question,
        "context": context
    })

    answer = result.content

    if isinstance(answer, list):
        answer = "\n".join(
            item.get("text", str(item))
            if isinstance(item, dict)
            else str(item)
            for item in answer
        )

    answer = str(answer).strip()

    return {
        "question": question,
        "status": "generated",
        "response": answer,
        "sources": sources,
        "retrieval_scores": [
            {
                "source": doc["source"],
                "score": doc["similarity_score"]
            }
            for doc in retrieved_documents
        ]
    }


# --------------------------------------------------
# 4. TEST GENERATION
# --------------------------------------------------

if __name__ == "__main__":

    print("\n========== AI CUSTOMER SUPPORT GENERATOR ==========")

    while True:

        user_question = input(
            "\nEnter customer question (or type 'exit'): "
        )

        if user_question.strip().lower() == "exit":
            print("Exiting generator.")
            break

        try:
            output = generate_response(user_question)

            print("\n========== GENERATED RESPONSE ==========")
            print("Status:", output["status"])
            print("\n", output["response"])

            print("\n========== SOURCES ==========")

            for source in output["sources"]:
                print(
                    f"[{source['label']}] {source['source']} "
                    f"(score: {source['similarity_score']})"
                )

        except Exception as error:
            print("\nGeneration error:", error)
