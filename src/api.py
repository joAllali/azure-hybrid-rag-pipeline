"""FastAPI REST service exposing Hybrid RAG search and grounded question answering."""

from __future__ import annotations

from functools import lru_cache

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import get_settings
from src.generator import RAGGenerator
from src.retriever import HybridRetriever

app = FastAPI(
    title="Azure Hybrid RAG API",
    description="Production RAG service combining Azure AI Search Hybrid Retrieval and grounded LLM answers.",
    version="1.0.0",
)


class AskRequest(BaseModel):
    """Input payload for the /ask endpoint."""

    question: str = Field(..., min_length=3, max_length=1000, description="User question.")
    top_k: int = Field(default=3, ge=1, le=10, description="Number of chunks to retrieve.")


class SourceCitation(BaseModel):
    """Metadata and snippet for a retrieved source chunk."""

    source_id: str
    source_file: str
    page_number: int
    chunk_index: int
    rrf_score: float
    excerpt: str


class AskResponse(BaseModel):
    """Structured RAG response with inline citations and source metadata."""

    question: str
    answer: str
    sources: list[SourceCitation]
    model_used: str


@lru_cache
def get_retriever() -> HybridRetriever:
    """Provide a cached HybridRetriever instance across requests."""
    return HybridRetriever()


@lru_cache
def get_generator() -> RAGGenerator:
    """Provide a cached RAGGenerator instance across requests."""
    return RAGGenerator()


@app.get("/health")
def health_check() -> dict[str, str]:
    """Liveness probe returning active service and model configuration."""
    settings = get_settings()
    return {
        "status": "healthy",
        "index_name": settings.azure_search_index_name,
        "embedding_model": settings.embedding_model_name,
        "llm_model": settings.llm_model_name,
    }


@app.post("/ask", response_model=AskResponse)
def ask_question(
    payload: AskRequest,
    retriever: HybridRetriever = Depends(get_retriever),
    generator: RAGGenerator = Depends(get_generator),
) -> AskResponse:
    """Retrieve relevant chunks via Hybrid Search and generate a cited answer."""
    try:
        chunks = retriever.search(query=payload.question, top_k=payload.top_k)
        result = generator.generate_answer(
            question=payload.question,
            retrieved_chunks=chunks,
        )
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502, detail=f"RAG pipeline execution failed: {exc}"
        ) from exc

    return AskResponse(
        question=payload.question,
        answer=result.answer,
        sources=[SourceCitation(**src) for src in result.sources],
        model_used=result.model_used,
    )
