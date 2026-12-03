"""ETL pipeline: Extract documents from Azure Blob Storage, chunk text, and compute embeddings."""

from __future__ import annotations

import argparse
import hashlib
import io
import logging
import re
from dataclasses import asdict, dataclass

from azure.storage.blob import BlobServiceClient
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

from src.config import Settings, get_settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


@dataclass
class DocumentChunk:
    """Represents a single indexed text chunk with metadata and embedding vector."""

    id: str
    content: str
    source_file: str
    page_number: int
    chunk_index: int
    content_vector: list[float]


def clean_text(raw_text: str) -> str:
    """Normalize whitespace and remove null bytes from extracted document text."""
    text = raw_text.replace("\x00", " ")
    text = re.sub(r"\r\n|\r", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def build_deterministic_id(source_file: str, page_number: int, chunk_index: int) -> str:
    """Generate an Azure AI Search-safe alphanumeric document key."""
    raw_key = f"{source_file}::p{page_number}::c{chunk_index}"
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:32]


def chunk_text(
    text: str,
    source_file: str,
    page_number: int = 1,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> list[dict[str, str | int]]:
    """Split text into overlapping chunks while respecting word boundaries."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    cleaned = clean_text(text)
    if not cleaned:
        return []

    chunks: list[dict[str, str | int]] = []
    start = 0
    text_length = len(cleaned)
    chunk_index = 0

    while start < text_length:
        end = min(start + chunk_size, text_length)

        # Avoid cutting words in half if we are not at the end of the text
        if end < text_length:
            last_space = cleaned.rfind(" ", start, end)
            if last_space > start + (chunk_size // 2):
                end = last_space

        segment = cleaned[start:end].strip()
        if segment:
            chunks.append(
                {
                    "id": build_deterministic_id(source_file, page_number, chunk_index),
                    "content": segment,
                    "source_file": source_file,
                    "page_number": page_number,
                    "chunk_index": chunk_index,
                }
            )
            chunk_index += 1

        if end >= text_length:
            break
        start = max(end - chunk_overlap, start + 1)

    return chunks


def extract_pages_from_blob(blob_name: str, data: bytes) -> list[tuple[int, str]]:
    """Extract (page_number, text) pairs from PDF, Markdown, or plain text bytes."""
    lower_name = blob_name.lower()
    if lower_name.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(data))
        pages: list[tuple[int, str]] = []
        for page_num, page in enumerate(reader.pages, start=1):
            extracted = page.extract_text() or ""
            if extracted.strip():
                pages.append((page_num, extracted))
        return pages

    if lower_name.endswith((".md", ".txt")):
        decoded = data.decode("utf-8", errors="replace")
        return [(1, decoded)] if decoded.strip() else []

    logger.warning("Skipping unsupported file format: %s", blob_name)
    return []


def extract_and_chunk_from_blob_storage(settings: Settings) -> list[dict[str, str | int]]:
    """Download supported blobs from Azure Storage and split them into text chunks."""
    if not settings.azure_storage_connection_string:
        raise ValueError("AZURE_STORAGE_CONNECTION_STRING is not configured.")

    blob_service = BlobServiceClient.from_connection_string(
        settings.azure_storage_connection_string
    )
    container_client = blob_service.get_container_client(settings.azure_blob_container_name)

    all_chunks: list[dict[str, str | int]] = []
    blobs = list(container_client.list_blobs())
    logger.info(
        "Found %d blob(s) in container '%s'.",
        len(blobs),
        settings.azure_blob_container_name,
    )

    for blob in blobs:
        blob_client = container_client.get_blob_client(blob.name)
        raw_bytes = blob_client.download_blob().readall()
        pages = extract_pages_from_blob(blob.name, raw_bytes)

        doc_chunk_count = 0
        for page_number, page_text in pages:
            page_chunks = chunk_text(
                text=page_text,
                source_file=blob.name,
                page_number=page_number,
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
            )
            all_chunks.extend(page_chunks)
            doc_chunk_count += len(page_chunks)

        logger.info("Processed '%s' -> %d chunk(s).", blob.name, doc_chunk_count)

    return all_chunks


def embed_chunks(
    raw_chunks: list[dict[str, str | int]],
    model_name: str,
    batch_size: int = 16,
) -> list[DocumentChunk]:
    """Compute normalized CPU embeddings for all text chunks in memory-safe batches."""
    if not raw_chunks:
        return []

    logger.info("Loading embedding model '%s' on CPU...", model_name)
    model = SentenceTransformer(model_name, device="cpu")

    texts = [str(item["content"]) for item in raw_chunks]
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=False,
        normalize_embeddings=True,
    )

    embedded_docs: list[DocumentChunk] = []
    for item, vector in zip(raw_chunks, vectors, strict=True):
        embedded_docs.append(
            DocumentChunk(
                id=str(item["id"]),
                content=str(item["content"]),
                source_file=str(item["source_file"]),
                page_number=int(item["page_number"]),
                chunk_index=int(item["chunk_index"]),
                content_vector=vector.tolist(),
            )
        )

    logger.info("Generated %d embeddings (dim=%d).", len(embedded_docs), len(vectors[0]))
    return embedded_docs


def run_ingestion_pipeline(dry_run: bool = False) -> list[dict]:
    """Execute the full Extract -> Chunk -> Embed pipeline."""
    settings = get_settings()
    raw_chunks = extract_and_chunk_from_blob_storage(settings)
    embedded_chunks = embed_chunks(raw_chunks, model_name=settings.embedding_model_name)

    payload = [asdict(chunk) for chunk in embedded_chunks]
    if dry_run:
        logger.info("Dry run complete. %d chunks ready for Azure AI Search.", len(payload))
        if payload:
            sample = {k: v for k, v in payload[0].items() if k != "content_vector"}
            sample["vector_dim"] = len(payload[0]["content_vector"])
            logger.info("Sample chunk payload: %s", sample)
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run RAG document ingestion pipeline.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Extract, chunk, and embed documents without uploading to Azure AI Search.",
    )
    args = parser.parse_args()
    run_ingestion_pipeline(dry_run=args.dry_run)