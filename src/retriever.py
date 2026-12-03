"""Azure AI Search index management, vector upload, and Hybrid Search (BM25 + HNSW)."""

from __future__ import annotations

import argparse
import logging
from typing import Any

from azure.core.credentials import AzureKeyCredential
from azure.search.documents import SearchClient
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.indexes.models import (
    HnswAlgorithmConfiguration,
    HnswParameters,
    SearchableField,
    SearchField,
    SearchFieldDataType,
    SearchIndex,
    SimpleField,
    VectorSearch,
    VectorSearchAlgorithmMetric,
    VectorSearchProfile,
)
from azure.search.documents.models import VectorizedQuery
from sentence_transformers import SentenceTransformer

from src.config import Settings, get_settings
from src.ingest import run_ingestion_pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


class HybridRetriever:
    """Manages Azure AI Search index lifecycle and executes hybrid vector + keyword queries."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        if not self.settings.azure_search_endpoint or not self.settings.azure_search_key:
            raise ValueError("AZURE_SEARCH_ENDPOINT and AZURE_SEARCH_KEY must be configured.")

        self.credential = AzureKeyCredential(self.settings.azure_search_key)
        self.index_client = SearchIndexClient(
            endpoint=self.settings.azure_search_endpoint,
            credential=self.credential,
        )
        self.search_client = SearchClient(
            endpoint=self.settings.azure_search_endpoint,
            index_name=self.settings.azure_search_index_name,
            credential=self.credential,
        )
        self._embedder: SentenceTransformer | None = None

    @property
    def embedder(self) -> SentenceTransformer:
        """Lazy-load the CPU embedding model to keep memory footprint minimal."""
        if self._embedder is None:
            logger.info(
                "Loading query embedding model '%s' on CPU...",
                self.settings.embedding_model_name,
            )
            self._embedder = SentenceTransformer(self.settings.embedding_model_name, device="cpu")
        return self._embedder

    def ensure_index_exists(self) -> None:
        """Create or update the Azure AI Search index with BM25 text and HNSW vector fields."""
        fields = [
            SimpleField(name="id", type=SearchFieldDataType.String, key=True),
            SearchableField(name="content", type=SearchFieldDataType.String),
            SimpleField(name="source_file", type=SearchFieldDataType.String, filterable=True),
            SimpleField(name="page_number", type=SearchFieldDataType.Int32, filterable=True),
            SimpleField(name="chunk_index", type=SearchFieldDataType.Int32),
            SearchField(
                name="content_vector",
                type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
                searchable=True,
                vector_search_dimensions=self.settings.embedding_dimensions,
                vector_search_profile_name="hnsw-cosine-profile",
            ),
        ]

        vector_search = VectorSearch(
            algorithms=[
                HnswAlgorithmConfiguration(
                    name="hnsw-cosine-config",
                    parameters=HnswParameters(metric=VectorSearchAlgorithmMetric.COSINE),
                )
            ],
            profiles=[
                VectorSearchProfile(
                    name="hnsw-cosine-profile",
                    algorithm_configuration_name="hnsw-cosine-config",
                )
            ],
        )

        index = SearchIndex(
            name=self.settings.azure_search_index_name,
            fields=fields,
            vector_search=vector_search,
        )
        self.index_client.create_or_update_index(index)
        logger.info("Azure AI Search index '%s' is ready.", self.settings.azure_search_index_name)

    def upload_documents(self, documents: list[dict[str, Any]]) -> int:
        """Upsert embedded document chunks into Azure AI Search."""
        if not documents:
            logger.warning("No documents provided for upload.")
            return 0

        results = self.search_client.merge_or_upload_documents(documents=documents)
        succeeded = sum(1 for res in results if res.succeeded)
        logger.info(
            "Uploaded %d/%d chunks to index '%s'.",
            succeeded,
            len(documents),
            self.settings.azure_search_index_name,
        )
        return succeeded

    def embed_query(self, query: str) -> list[float]:
        """Compute normalized 384-dim query vector on CPU."""
        vector = self.embedder.encode(
            query,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        return vector.tolist()

    def search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Run Hybrid Search combining BM25 lexical matching and HNSW vector similarity via RRF."""
        query_vector = self.embed_query(query)
        vector_query = VectorizedQuery(
            vector=query_vector,
            k_nearest_neighbors=top_k,
            fields="content_vector",
        )

        raw_results = self.search_client.search(
            search_text=query,
            vector_queries=[vector_query],
            select=["id", "content", "source_file", "page_number", "chunk_index"],
            top=top_k,
        )

        hits: list[dict[str, Any]] = []
        for rank, item in enumerate(raw_results, start=1):
            hits.append(
                {
                    "rank": rank,
                    "id": item["id"],
                    "content": item["content"],
                    "source_file": item["source_file"],
                    "page_number": item["page_number"],
                    "chunk_index": item["chunk_index"],
                    "rrf_score": round(float(item["@search.score"]), 4),
                }
            )
        return hits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Index chunks into Azure AI Search or test Hybrid Search."
    )
    parser.add_argument(
        "--index",
        action="store_true",
        help="Run full ETL pipeline, create/update index, and upload vectors to Azure AI Search.",
    )
    parser.add_argument(
        "--query",
        type=str,
        default="",
        help="Execute a test Hybrid Search query against the index.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of top ranked chunks to return.",
    )
    args = parser.parse_args()

    retriever = HybridRetriever()

    if args.index:
        retriever.ensure_index_exists()
        chunks_payload = run_ingestion_pipeline(dry_run=False)
        retriever.upload_documents(chunks_payload)

    if args.query:
        logger.info("Running Hybrid Search for query: '%s'", args.query)
        results = retriever.search(query=args.query, top_k=args.top_k)
        for hit in results:
            print(
                f"\n[Rank {hit['rank']} | RRF Score: {hit['rrf_score']} | "
                f"Source: {hit['source_file']} (p.{hit['page_number']}, chunk {hit['chunk_index']})]\n"
                f"{hit['content']}"
            )
