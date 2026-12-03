"""Offline RAG evaluation measuring retrieval quality, faithfulness, and MLflow metrics."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import mlflow
from azure.ai.ml import MLClient
from azure.identity import DefaultAzureCredential

from src.config import Settings, get_settings
from src.generator import RAGGenerator
from src.retriever import HybridRetriever

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

JUDGE_SYSTEM_PROMPT = """You are an impartial RAG evaluation judge.
Evaluate the generated answer against the retrieved context and the user question.

Return ONLY a valid JSON object with exactly two float keys between 0.0 and 1.0:
{
  "faithfulness": <float>,
  "answer_relevance": <float>
}

Scoring rules:
- faithfulness: 1.0 if every claim in the answer is directly supported by the retrieved context
  (or if the answer properly refuses when context is insufficient); 0.0 if it invents external facts.
- answer_relevance: 1.0 if the answer directly and completely addresses the question; 0.0 if off-topic.
"""


def configure_mlflow_tracking(settings: Settings, use_local: bool = False) -> str:
    """Resolve and set the Azure ML MLflow tracking URI (with local fallback)."""
    if use_local:
        tracking_uri = "file:./mlruns"
        mlflow.set_tracking_uri(tracking_uri)
        logger.info("Configured local MLflow tracking URI: %s", tracking_uri)
        return tracking_uri

    if not settings.azure_subscription_id:
        raise ValueError("AZURE_SUBSCRIPTION_ID must be set for Azure ML MLflow tracking.")

    credential = DefaultAzureCredential()
    ml_client = MLClient(
        credential=credential,
        subscription_id=settings.azure_subscription_id,
        resource_group_name=settings.azure_resource_group,
        workspace_name=settings.azure_ml_workspace,
    )
    workspace = ml_client.workspaces.get(name=settings.azure_ml_workspace)
    tracking_uri = workspace.mlflow_tracking_uri
    mlflow.set_tracking_uri(tracking_uri)
    logger.info(
        "Connected MLflow to Azure ML workspace '%s'.",
        settings.azure_ml_workspace,
    )
    return tracking_uri


def compute_retrieval_metrics(
    retrieved_chunks: list[dict[str, Any]],
    expected_source: str | None,
) -> tuple[float, float]:
    """Compute Hit@k (1.0 or 0.0) and Reciprocal Rank (1/rank) for a single query."""
    if expected_source is None:
        return 1.0, 1.0

    for rank, chunk in enumerate(retrieved_chunks, start=1):
        if chunk.get("source_file") == expected_source:
            return 1.0, round(1.0 / rank, 4)
    return 0.0, 0.0


def judge_generation(
    generator: RAGGenerator,
    question: str,
    answer: str,
    retrieved_chunks: list[dict[str, Any]],
) -> dict[str, float]:
    """Use LLM-as-a-Judge to score faithfulness and answer relevance."""
    context_text = generator.build_context_block(retrieved_chunks)
    judge_prompt = (
        f"Question: {question}\n\n"
        f"Retrieved Context:\n{context_text}\n\n"
        f"Generated Answer:\n{answer}\n\n"
        "Respond with JSON only:"
    )

    response = generator.client.chat.completions.create(
        model=generator.settings.llm_model_name,
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": judge_prompt},
        ],
        temperature=0.0,
        max_tokens=120,
    )
    raw_content = generator._extract_answer_text(response)

    # Strip optional markdown code fences if returned by the judge model
    cleaned = raw_content.strip().removeprefix("```json").removeprefix("```").removesuffix("```")
    try:
        scores = json.loads(cleaned.strip())
        faithfulness = max(0.0, min(1.0, float(scores.get("faithfulness", 0.0))))
        relevance = max(0.0, min(1.0, float(scores.get("answer_relevance", 0.0))))
        return {"faithfulness": faithfulness, "answer_relevance": relevance}
    except (json.JSONDecodeError, TypeError, ValueError):
        logger.warning("Failed to parse judge JSON output: %s", raw_content)
        return {"faithfulness": 0.0, "answer_relevance": 0.0}


def check_citation_compliance(answer: str, is_answerable: bool) -> float:
    """Verify inline [Source X] citations on answerable queries or refusal on unanswerable ones."""
    if is_answerable:
        return 1.0 if "[Source " in answer else 0.0
    fallback_phrase = "cannot answer this question based on the available documents"
    return 1.0 if fallback_phrase in answer.lower() else 0.0


def run_evaluation(
    dataset_path: Path,
    top_k: int = 3,
    use_local_mlflow: bool = False,
) -> dict[str, Any]:
    """Execute end-to-end RAG evaluation and log parameters and metrics to MLflow."""
    settings = get_settings()
    configure_mlflow_tracking(settings, use_local=use_local_mlflow)

    dataset: list[dict[str, Any]] = json.loads(dataset_path.read_text(encoding="utf-8"))
    retriever = HybridRetriever(settings=settings)
    generator = RAGGenerator(settings=settings)

    mlflow.set_experiment("rag-hybrid-evaluation")

    results_per_item: list[dict[str, Any]] = []
    hit_scores: list[float] = []
    mrr_scores: list[float] = []
    faithfulness_scores: list[float] = []
    relevance_scores: list[float] = []
    compliance_scores: list[float] = []

    with mlflow.start_run(run_name=f"hybrid-rag-top{top_k}"):
        mlflow.log_params(
            {
                "embedding_model": settings.embedding_model_name,
                "llm_model": settings.llm_model_name,
                "chunk_size": settings.chunk_size,
                "chunk_overlap": settings.chunk_overlap,
                "top_k": top_k,
                "eval_samples": len(dataset),
                "search_mode": "hybrid_bm25_hnsw_rrf",
            }
        )

        for item in dataset:
            q_id = item["id"]
            question = item["question"]
            expected_source = item["expected_source"]
            is_answerable = bool(item["is_answerable"])

            chunks = retriever.search(query=question, top_k=top_k)
            gen_result = generator.generate_answer(question=question, retrieved_chunks=chunks)

            hit_at_k, mrr_at_k = compute_retrieval_metrics(chunks, expected_source)
            compliance = check_citation_compliance(gen_result.answer, is_answerable)
            judge_scores = judge_generation(
                generator=generator,
                question=question,
                answer=gen_result.answer,
                retrieved_chunks=chunks,
            )

            hit_scores.append(hit_at_k)
            mrr_scores.append(mrr_at_k)
            compliance_scores.append(compliance)
            faithfulness_scores.append(judge_scores["faithfulness"])
            relevance_scores.append(judge_scores["answer_relevance"])

            logger.info(
                "[%s] Hit@%d=%.2f | MRR=%.2f | Faithfulness=%.2f | Relevance=%.2f | Compliance=%.2f",
                q_id,
                top_k,
                hit_at_k,
                mrr_at_k,
                judge_scores["faithfulness"],
                judge_scores["answer_relevance"],
                compliance,
            )

            results_per_item.append(
                {
                    "id": q_id,
                    "question": question,
                    "expected_source": expected_source,
                    "retrieved_sources": [c["source_file"] for c in chunks],
                    "generated_answer": gen_result.answer,
                    "hit_at_k": hit_at_k,
                    "mrr_at_k": mrr_at_k,
                    "faithfulness": judge_scores["faithfulness"],
                    "answer_relevance": judge_scores["answer_relevance"],
                    "citation_compliance": compliance,
                }
            )

        summary_metrics = {
            f"hit_rate_at_{top_k}": round(sum(hit_scores) / len(hit_scores), 4),
            f"mrr_at_{top_k}": round(sum(mrr_scores) / len(mrr_scores), 4),
            "avg_faithfulness": round(sum(faithfulness_scores) / len(faithfulness_scores), 4),
            "avg_answer_relevance": round(sum(relevance_scores) / len(relevance_scores), 4),
            "citation_compliance_rate": round(sum(compliance_scores) / len(compliance_scores), 4),
        }

        mlflow.log_metrics(summary_metrics)

        report_path = Path("eval/eval_report.json")
        report_payload = {"summary_metrics": summary_metrics, "details": results_per_item}
        report_path.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")

        try:
            mlflow.log_artifact(str(report_path))
        except Exception as exc:
            logger.warning("Skipped artifact upload to Azure ML blob store: %s", exc)

        logger.info("Evaluation complete. Summary metrics: %s", summary_metrics)
        return report_payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run offline RAG evaluation with MLflow tracking.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("eval/eval_dataset.json"),
        help="Path to the JSON evaluation dataset.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of chunks to retrieve per evaluation question.",
    )
    parser.add_argument(
        "--local",
        action="store_true",
        help="Log MLflow run locally (./mlruns) instead of Azure ML Workspace.",
    )
    args = parser.parse_args()
    run_evaluation(dataset_path=args.dataset, top_k=args.top_k, use_local_mlflow=args.local)