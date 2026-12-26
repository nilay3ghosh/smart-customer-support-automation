# AI-Powered Smart Customer Support Automation System

An end-to-end customer support automation prototype combining Machine Learning, Retrieval-Augmented Generation (RAG), Large Language Models, FastAPI, Streamlit, and SQLite.

The system classifies customer tickets, retrieves relevant knowledge-base policies, generates grounded response drafts, and provides a human review workflow.

## Key Features

- **Ticket Classification:** Predicts customer ticket category and intent using TF-IDF and LinearSVC.
- **Knowledge Retrieval:** Uses Sentence Transformers and FAISS to retrieve relevant policy documents.
- **LLM Response Generation:** Uses Groq-hosted LLMs through LangChain to generate context-grounded response drafts.
- **Source References:** Includes retrieved knowledge-base sources with generated responses.
- **Human-in-the-Loop Review:** Allows reviewers to edit, approve, or reject generated responses.
- **REST API:** FastAPI endpoints for ticket submission, retrieval, and review.
- **Interactive Interface:** Streamlit frontend for ticket management.
- **Data Persistence:** SQLite stores ticket information and review decisions.
- **Analytics Export:** CSV exports for Power BI dashboard development.

## Architecture

Customer Message → ML Classification → RAG Retrieval → LLM Response Draft → Human Review → SQLite Database → Analytics

## Technology Stack

| Component | Technology |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Classification | TF-IDF, LinearSVC, Scikit-learn |
| Embeddings | Sentence Transformers |
| Vector Search | FAISS |
| LLM | Groq |
| LLM Framework | LangChain |
| Backend | FastAPI |
| Frontend | Streamlit |
| Database | SQLite |
| Analytics | Power BI |

## Project Structure

```text
Project_2_Smart_Customer_Support/
├── app/
│   ├── ml/
│   ├── rag/
│   ├── llm/
│   ├── services/
│   ├── database/
│   └── api/
├── data/
│   ├── raw/
│   ├── processed/
│   ├── knowledge_base/
│   └── database/
├── models/
├── vectorstore/
├── scripts/
├── tests/
├── frontend/
├── dashboard/
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/nilay3ghosh/smart-customer-support-automation.git
cd PROJECT_REPOSITORY_NAME
```

Replace `PROJECT_REPOSITORY_NAME` with the actual GitHub repository name.

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Copy `.env.example` to `.env` and add your own Groq API key.

```text
GROQ_API_KEY=your_actual_key
GROQ_MODEL=openai/gpt-oss-20b
```

Never commit `.env`.

### 5. Prepare models and vector index

If the repository does not contain the trained model artifacts, train them:

```bash
python app/ml/train.py
python app/ml/train_intent.py
```

Build the knowledge-base index:

```bash
python app/rag/indexer.py
```

### 6. Initialize the database

```bash
python -m app.database.connection
```

## Run the Application

Start the FastAPI backend:

```bash
python -m uvicorn app.api.main:app --reload
```

API documentation:

http://127.0.0.1:8000/docs

Open a second terminal and start Streamlit:

```bash
streamlit run frontend/app.py
```

Frontend:

http://localhost:8501

## Analytics

After submitting tickets, export the database records:

```bash
python scripts/export_dashboard_data.py
```

CSV files are generated in:

```text
dashboard/exports/
```

Import `tickets.csv` and `ticket_sources.csv` into Power BI to build ticket-volume, category, intent, review-status, and source-usage reports.

## Validation

Run:

```bash
python scripts/validate_project.py
```

This checks required files, model prediction, and knowledge-base retrieval.

## Important Limitations

- The knowledge-base policies are fictional demonstration policies, not real company policies.
- The dataset contains template-generated examples; high random-split scores should not be interpreted as proof of real-world performance.
- Classifier predictions can be incorrect, particularly on unfamiliar or ambiguous customer messages.
- Similarity scores are retrieval signals, not calibrated probabilities.
- LLM-generated responses require human review before use.
- The prototype does not automatically send responses or execute refunds, cancellations, or other customer transactions.
- The API review endpoints do not currently implement authentication and should not be exposed publicly.

## Project Objective

Demonstrate a practical AI-assisted customer support workflow integrating classical machine learning, semantic retrieval, grounded LLM generation, API development, and human oversight.

**Status:** Portfolio prototype.
