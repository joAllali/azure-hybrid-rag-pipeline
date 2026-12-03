# Azure MLOps Deployment & Governance Standard

## 1. Compute and Resource Tiering
Development and staging environments on Microsoft Azure should minimize fixed infrastructure costs. Azure AI Search Free Tier provides 50 MB of storage and supports up to 3 indexes with full HNSW vector search capabilities at zero monthly cost. Storage accounts in germanywestcentral must isolate raw ingestion artifacts inside dedicated blob containers.

## 2. Experiment Tracking with MLflow
All offline evaluation runs—including retrieval precision, recall, and LLM-as-a-Judge faithfulness scores—must be logged to the central Azure Machine Learning workspace (mlw-text-classification). Client environments must pin mlflow below version 3.0.0 to ensure full compatibility with Azure ML's REST tracking endpoints.

## 3. CI/CD Quality Gates
Every pull request to the main branch must pass automated Ruff linting, Pytest unit tests for chunking and retrieval logic, and a multi-stage Docker build check via GitHub Actions before deployment.
