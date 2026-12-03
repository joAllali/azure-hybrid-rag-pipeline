"""Grounded RAG answer generation using an OpenAI-compatible LLM endpoint."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any

from openai import OpenAI

from src.config import Settings, get_settings

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a precise technical assistant for an enterprise knowledge base.
Answer the user's question strictly and exclusively using the provided context passages.

Rules:
1. Cite your sources inline using bracketed numbers like [Source 1] or [Source 2].
2. Do NOT use external knowledge or extrapolate beyond the provided context.
3. If the context does not contain enough information to answer the question, reply exactly with:
   "I cannot answer this question based on the available documents."
4. Keep the answer concise, structured, and factual.
"""


@dataclass
class GenerationResult:
    """Structured output returned by the RAG generator."""

    answer: str
    sources: list[dict[str, Any]]
    model_used: str


class RAGGenerator:
    """Formats retrieved chunks into a grounded prompt and queries the LLM."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        if not self.settings.llm_api_key:
            raise ValueError("LLM_API_KEY is not configured in the environment.")

        self.client = OpenAI(
            api_key=self.settings.llm_api_key,
            base_url=self.settings.llm_base_url,
        )

    @staticmethod
    def build_context_block(chunks: list[dict[str, Any]]) -> str:
        """Format retrieved search hits into numbered context blocks for citation."""
        formatted_blocks: list[str] = []
        for idx, chunk in enumerate(chunks, start=1):
            header = (
                f"[Source {idx}] File: {chunk['source_file']} | "
                f"Page: {chunk['page_number']} | Chunk: {chunk['chunk_index']}"
            )
            formatted_blocks.append(f"{header}\n{chunk['content']}")
        return "\n\n---\n\n".join(formatted_blocks)

    @staticmethod
    def _extract_answer_text(response: Any) -> str:
        """Extract assistant content from either a ChatCompletion object or raw JSON string."""
        if isinstance(response, str):
            try:
                parsed = json.loads(response)
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"LLM endpoint returned non-JSON text: {response[:300]}"
                ) from exc

            if isinstance(parsed, dict) and "choices" in parsed:
                content = parsed["choices"][0]["message"]["content"]
                return (content or "").strip()
            raise RuntimeError(f"Unexpected JSON payload from LLM endpoint: {response[:300]}")

        return (response.choices[0].message.content or "").strip()

    def generate_answer(
        self,
        question: str,
        retrieved_chunks: list[dict[str, Any]],
    ) -> GenerationResult:
        """Generate a cited answer grounded in the retrieved chunks."""
        if not retrieved_chunks:
            return GenerationResult(
                answer="I cannot answer this question based on the available documents.",
                sources=[],
                model_used=self.settings.llm_model_name,
            )

        context_block = self.build_context_block(retrieved_chunks)
        user_message = (
            f"Context passages:\n\n{context_block}\n\n"
            f"Question: {question}\n\n"
            "Answer with inline citations:"
        )

        logger.info(
            "Querying LLM '%s' with %d context chunks...",
            self.settings.llm_model_name,
            len(retrieved_chunks),
        )
        response = self.client.chat.completions.create(
            model=self.settings.llm_model_name,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            temperature=0.1,
            max_tokens=500,
        )

        answer_text = self._extract_answer_text(response)
        formatted_sources = [
            {
                "source_id": f"Source {idx}",
                "source_file": chunk["source_file"],
                "page_number": chunk["page_number"],
                "chunk_index": chunk["chunk_index"],
                "rrf_score": chunk.get("rrf_score", 0.0),
                "excerpt": chunk["content"][:200] + ("..." if len(chunk["content"]) > 200 else ""),
            }
            for idx, chunk in enumerate(retrieved_chunks, start=1)
        ]

        return GenerationResult(
            answer=answer_text,
            sources=formatted_sources,
            model_used=self.settings.llm_model_name,
        )