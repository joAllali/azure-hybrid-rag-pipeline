"""Offline unit and integration tests for FastAPI endpoints and RAG evaluation metrics."""

from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient

from eval.evaluate_rag import check_citation_compliance, compute_retrieval_metrics
from src.api import app, get_generator, get_retriever
from src.generator import GenerationResult


class DummyRetriever:
    """Mock HybridRetriever returning deterministic search hits for CI testing."""

    def search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        return [
            {
                "rank": 1,
                "id": "doc_chunk_0",
                "content": "Azure AI Search merges BM25 and vector results using RRF (k=60).",
                "source_file": "rag_architecture_guidelines.md",
                "page_number": 1,
                "chunk_index": 0,
                "rrf_score": 0.0333,
            }
        ][:top_k]


class DummyGenerator:
    """Mock RAGGenerator returning a grounded answer with inline citations."""

    def generate_answer(
        self,
        question: str,
        retrieved_chunks: list[dict[str, Any]],
    ) -> GenerationResult:
        return GenerationResult(
            answer="Azure AI Search combines results via Reciprocal Rank Fusion [Source 1].",
            sources=[
                {
                    "source_id": "Source 1",
                    "source_file": chunk["source_file"],
                    "page_number": chunk["page_number"],
                    "chunk_index": chunk["chunk_index"],
                    "rrf_score": chunk["rrf_score"],
                    "excerpt": chunk["content"],
                }
                for chunk in retrieved_chunks
            ],
            model_used="mock-llm-model",
        )


def test_health_endpoint() -> None:
    """Verify /health returns status 200 and active configuration metadata."""
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "healthy"
    assert "index_name" in payload
    assert "embedding_model" in payload


def test_ask_endpoint_with_mocked_dependencies() -> None:
    """Verify /ask orchestrates retrieval and generation with structured citations."""
    app.dependency_overrides[get_retriever] = lambda: DummyRetriever()
    app.dependency_overrides[get_generator] = lambda: DummyGenerator()

    try:
        client = TestClient(app)
        response = client.post(
            "/ask",
            json={"question": "How does Azure AI Search merge search results?", "top_k": 2},
        )
        assert response.status_code == 200
        data = response.json()
        assert "[Source 1]" in data["answer"]
        assert len(data["sources"]) == 1
        assert data["sources"][0]["source_file"] == "rag_architecture_guidelines.md"
        assert data["model_used"] == "mock-llm-model"
    finally:
        app.dependency_overrides.clear()


def test_ask_endpoint_rejects_short_question() -> None:
    """Verify Pydantic validation rejects queries shorter than 3 characters."""
    app.dependency_overrides[get_retriever] = lambda: DummyRetriever()
    app.dependency_overrides[get_generator] = lambda: DummyGenerator()

    try:
        client = TestClient(app)
        response = client.post("/ask", json={"question": "Hi", "top_k": 3})
        assert response.status_code == 422
    finally:
        app.dependency_overrides.clear()


def test_evaluation_metric_helpers() -> None:
    """Verify Hit@k, MRR, and citation compliance calculation logic."""
    sample_hits = [
        {"source_file": "other_doc.md"},
        {"source_file": "rag_architecture_guidelines.md"},
    ]
    hit, mrr = compute_retrieval_metrics(sample_hits, "rag_architecture_guidelines.md")
    assert hit == 1.0
    assert mrr == 0.5

    assert check_citation_compliance("Supported fact [Source 1].", is_answerable=True) == 1.0
    assert (
        check_citation_compliance("Unsupported claim without citation.", is_answerable=True) == 0.0
    )
    assert (
        check_citation_compliance(
            "I cannot answer this question based on the available documents.",
            is_answerable=False,
        )
        == 1.0
    )
