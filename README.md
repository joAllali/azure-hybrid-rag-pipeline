# Production Hybrid RAG Pipeline with Azure AI Search & MLflow Evaluation

An end-to-end, modular Retrieval-Augmented Generation (RAG) system combining **Hybrid Search** (BM25 lexical matching + HNSW dense vector similarity fused via Reciprocal Rank Fusion), **grounded LLM answer generation with inline citations**, **automated RAG evaluation tracked in Azure Machine Learning (MLflow)**, and a **CI/CD-verified multi-stage Docker service**.

---

## System Architecture

The pipeline decouples offline document indexing and offline quality evaluation from the low-latency FastAPI inference service:

| Pipeline Stage | Module | Core Technology | Responsibility |
| :--- | :--- | :--- | :--- |
| **1. Ingestion & Chunking** | `src/ingest.py` | Azure Blob Storage, `sentence-transformers` | Downloads Markdown/text documents, normalizes whitespace, applies sliding-window chunking (`500` chars, `75` overlap), and computes 384-dim `all-MiniLM-L6-v2` embeddings on CPU. |
| **2. Hybrid Indexing & Retrieval** | `src/retriever.py` | Azure AI Search (`HNSW` + `BM25`) | Manages the search index schema, upserts deterministic chunk IDs, and fuses lexical and semantic search scores via **Reciprocal Rank Fusion (RRF)**. |
| **3. Grounded Generation** | `src/generator.py` | OpenAI-compatible Chat API | Formats top-k chunks into numbered context blocks, enforces strict context-only answering (`temperature=0.1`), and attaches verifiable `[Source X]` citations. |
| **4. REST Inference API** | `src/api.py` | FastAPI, Pydantic v2, Uvicorn | Exposes `/health` liveness probes and `/ask` RAG endpoints with dependency injection and cached model instances. |
| **5. Offline Evaluation** | `eval/evaluate_rag.py` | MLflow (`<3.0.0`), Azure ML SDK v2 | Evaluates retrieval (`Hit@k`, `MRR@k`), citation/refusal compliance, and LLM-as-a-Judge scores (`Faithfulness`, `Answer Relevance`) logged to Azure ML. |
| **6. CI/CD & Packaging** | `Dockerfile`, `.github/workflows/ci.yml` | Docker Multi-Stage, GitHub Actions, Ruff, Pytest | Enforces code quality gates, builds a non-root CPU container image in CI, and smoke-tests `/health`. |

---

## Key Engineering Decisions

* **Hybrid Retrieval over Pure Vector Search:** Combining sparse `BM25` keyword scoring with dense `HNSW` cosine similarity (`all-MiniLM-L6-v2`) via RRF ensures exact technical identifiers (e.g., `mlw-text-classification`, `RRF`, `mlflow<3.0.0`) are retrieved reliably alongside paraphrased semantic queries.
* **Hallucination Guardrails & Verifiable Citations:** The generator prompt enforces explicit refusal (`"I cannot answer this question based on the available documents."`) when context is insufficient and requires inline `[Source X]` references mapped to exact file names, page numbers, and chunk indices.
* **CPU-First Memory Efficiency:** Uses `all-MiniLM-L6-v2` (384 dimensions) on CPU and installs CPU-only PyTorch wheels in Docker builds, keeping container size and runtime RAM footprint minimal without GPU dependencies.
* **Azure ML MLflow Compatibility:** Pins `mlflow>=2.14.0,<3.0.0` alongside `azureml-mlflow` for full compatibility with Azure Machine Learning REST tracking endpoints.

---

## Evaluation Results

Evaluated against `eval/eval_dataset.json` (`top_k = 3`, covering technical terminology, multi-fact queries, and an unanswerable negative-control query):

| Metric | Score | Description |
| :--- | :---: | :--- |
| **Hit Rate @ 3** | `1.0000` | Share of queries where the expected source document appears in the top 3 retrieved chunks. |
| **MRR @ 3** | `1.0000` | Mean Reciprocal Rank of the first relevant source chunk. |
| **Avg Faithfulness** | `1.0000` | LLM-as-a-Judge score verifying every claim is grounded in retrieved context (or properly refused). |
| **Avg Answer Relevance** | `1.0000` | LLM-as-a-Judge score measuring completeness and directness relative to the user question. |
| **Citation Compliance** | `1.0000` | Rate of valid `[Source X]` citations on answerable queries and exact fallback refusal on unanswerable ones. |

> **Engineering Note on Baseline Scores:** The `1.0000` scores reflect a clean baseline on a compact initial document corpus with well-defined domain queries. For scaling to larger enterprise corpora, planned next steps include expanding the benchmark with adversarial multi-hop questions, adding a cross-encoder reranker, and decoupling the judge model family.

---

## Repository Structure

```text
azure-hybrid-rag-pipeline/
├── .github/
│   └── workflows/
│       └── ci.yml                  # Ruff linting, Pytest suite, Docker build & smoke test
├── data/
│   └── sample_docs/                # Source technical guidelines indexed into Azure AI Search
├── eval/
│   ├── eval_dataset.json           # Gold-standard Q&A + negative control evaluation set
│   └── evaluate_rag.py             # Automated retrieval & LLM-as-a-Judge MLflow runner
├── src/
│   ├── api.py                      # FastAPI application (/health, /ask)
│   ├── config.py                   # Pydantic environment settings management
│   ├── generator.py                # Grounded prompt builder & cited answer generator
│   ├── ingest.py                   # Blob Storage loader, chunker & CPU embedder
│   └── retriever.py                # Azure AI Search index manager & Hybrid RRF retriever
├── tests/
│   ├── test_api.py                 # Offline FastAPI & evaluation metric unit tests
│   └── test_chunking.py            # Deterministic ID & sliding-window chunking tests
├── .dockerignore
├── .env.example
├── Dockerfile                      # Multi-stage CPU-optimized non-root production image
├── pyproject.toml                  # Pytest & Ruff configuration
└── requirements.txt
```

---

## Quickstart & Local Execution

### 1. Environment Setup

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1

pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
cp .env.example .env
```

Configure your credentials in `.env` (`AZURE_STORAGE_CONNECTION_STRING`, `AZURE_SEARCH_ENDPOINT`, `AZURE_SEARCH_KEY`, `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL_NAME`).

### 2. Ingest Documents & Build Hybrid Index

```bash
python -m src.retriever --index
```

### 3. Run the FastAPI Service

```bash
uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Query the `/ask` endpoint:

```bash
curl -X POST "http://127.0.0.1:8000/ask" \
  -H "Content-Type: application/json" \
  -d '{"question": "How does Azure AI Search merge vector and keyword search results?", "top_k": 3}'
```

### 4. Run Offline Evaluation & MLflow Tracking

```bash
# Log to Azure ML Workspace (requires active Azure CLI login):
python -m eval.evaluate_rag --top-k 3

# Or log locally without cloud dependencies:
python -m eval.evaluate_rag --top-k 3 --local
```