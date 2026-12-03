# Enterprise RAG Architecture Guidelines

## 1. Hybrid Retrieval Strategy
Production Retrieval-Augmented Generation (RAG) systems must combine dense vector search with sparse keyword search (BM25). Pure vector search often misses exact product codes, error identifiers, or acronym matches, whereas pure keyword search fails on paraphrased user queries. Azure AI Search merges both result sets using Reciprocal Rank Fusion (RRF) with a default ranking constant of k=60.

## 2. Chunking and Overlap Policy
Documents should be segmented into chunks of 400 to 600 characters with a 15% to 20% sliding-window overlap. Overlap prevents semantic boundary loss when key facts span across paragraph transitions. Every chunk must retain source document metadata, including file name and page number, to enable verifiable citations.

## 3. Hallucination Mitigation and Grounding
The generation prompt must strictly instruct the LLM to answer exclusively from the retrieved context passages. If the retrieved chunks do not contain sufficient evidence, the system must return an explicit fallback statement rather than extrapolating from parametric model weights.
