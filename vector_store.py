"""
Vector store module: embeddings + FAISS index management.
"""

import logging
from typing import Optional

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from providers import Provider, create_embeddings

logger = logging.getLogger(__name__)

DEFAULT_TOP_K = 4
# Minimum similarity score (0–1) to consider a chunk relevant.
DEFAULT_RELEVANCE_THRESHOLD = 0.35


def create_vector_store(
    documents: list[Document],
    api_key: Optional[str] = None,
    provider: Provider = "gemini",
    embedding_model: Optional[str] = None,
) -> FAISS:
    """
    Build a FAISS index from document chunks.

    Processes embeddings in batches to handle large document sets efficiently.
    """
    if not documents:
        raise ValueError("Cannot create vector store from empty document list.")

    embeddings = create_embeddings(provider, api_key, embedding_model)
    logger.info("Building FAISS index for %d chunks...", len(documents))

    vector_store = FAISS.from_documents(documents, embeddings)
    logger.info("FAISS index created successfully.")
    return vector_store


def search_top_k(
    vector_store: FAISS,
    query: str,
    k: int = DEFAULT_TOP_K,
) -> list[tuple[Document, float]]:
    """Retrieve top-k chunks with similarity scores (unfiltered)."""
    return vector_store.similarity_search_with_relevance_scores(query, k=k)


def search_with_scores(
    vector_store: FAISS,
    query: str,
    k: int = DEFAULT_TOP_K,
    relevance_threshold: float = DEFAULT_RELEVANCE_THRESHOLD,
) -> list[tuple[Document, float]]:
    """
    Retrieve top-k chunks with similarity scores, filtered by relevance threshold.

    FAISS returns L2 distance; LangChain converts to a 0–1 relevance score where
    higher values indicate stronger matches.
    """
    results = search_top_k(vector_store, query, k=k)
    filtered = [(doc, score) for doc, score in results if score >= relevance_threshold]
    logger.debug(
        "Query '%s...' → %d/%d chunks above threshold %.2f.",
        query[:50],
        len(filtered),
        len(results),
        relevance_threshold,
    )
    return filtered


def merge_vector_stores(
    existing: FAISS,
    new_documents: list[Document],
    api_key: Optional[str] = None,
    provider: Provider = "gemini",
    embedding_model: Optional[str] = None,
) -> FAISS:
    """Append new documents to an existing FAISS index."""
    embeddings = create_embeddings(provider, api_key, embedding_model)
    new_store = FAISS.from_documents(new_documents, embeddings)
    existing.merge_from(new_store)
    logger.info("Merged %d new chunks into existing index.", len(new_documents))
    return existing