
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import router
from app.database.connection import initialize_database


@asynccontextmanager
async def lifespan(app: FastAPI):
    initialize_database()
    yield


app = FastAPI(
    title="AI Smart Customer Support API",
    description=(
        "ML-based ticket classification, "
        "RAG-powered response generation, and human review."
    ),
    version="1.0.0",
    lifespan=lifespan
)

app.include_router(router)


@app.get("/")
def home():
    return {
        "message": "AI Smart Customer Support API is running.",
        "status": "healthy",
        "documentation": "/docs"
    }


@app.get("/health")
def health():
    return {"status": "healthy"}
