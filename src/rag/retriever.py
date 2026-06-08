"""RAG retriever — semantic search over the ChromaDB knowledge base."""
from __future__ import annotations

from functools import lru_cache
from typing import Optional

import chromadb
from langchain_huggingface import HuggingFaceEmbeddings

from src.core.config import get_settings
from src.rag.ingest import get_or_build_collection
from src.utils.helpers import get_logger

logger = get_logger(__name__)
settings = get_settings()


@lru_cache(maxsize=1)
def _get_embedder() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


@lru_cache(maxsize=1)
def _get_collection() -> chromadb.Collection:
    return get_or_build_collection()


def retrieve(
    query: str,
    top_k: Optional[int] = None,
    category: Optional[str] = None,
) -> list[dict]:
    """
    Perform semantic search over the knowledge base.

    Args:
        query:    Natural-language search query.
        top_k:    Number of results (defaults to config value).
        category: Optional agent-domain filter (e.g. "tax", "planning").
                  When provided only chunks tagged with that category are searched.

    Returns:
        List of dicts with keys 'text', 'source', 'score', 'category'.
    """
    if not query.strip():
        return []

    k = top_k or settings.rag_top_k

    try:
        embedder = _get_embedder()
        collection = _get_collection()

        if collection.count() == 0:
            logger.warning("ChromaDB collection is empty. Run ingest first.")
            return []

        query_embedding = embedder.embed_query(query)

        # Build optional ChromaDB where-filter for category
        where_filter = {"category": category} if category else None

        query_kwargs: dict = dict(
            query_embeddings=[query_embedding],
            n_results=min(k, collection.count()),
            include=["documents", "metadatas", "distances"],
        )
        if where_filter:
            query_kwargs["where"] = where_filter

        results = collection.query(**query_kwargs)

        docs      = results.get("documents", [[]])[0]
        metas     = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        retrieved = []
        for doc, meta, dist in zip(docs, metas, distances):
            similarity = 1 - dist          # cosine distance → similarity (0–1)
            retrieved.append(
                {
                    "text":     doc,
                    "source":   meta.get("source", "unknown"),
                    "score":    round(similarity, 4),
                    "category": meta.get("category", "education"),
                }
            )

        logger.debug(
            "Retrieved %d chunks (category=%s) for query: '%s'",
            len(retrieved), category or "all", query[:50],
        )
        return retrieved

    except Exception as exc:
        logger.error("RAG retrieval failed: %s", exc)
        return []


def format_context(results: list[dict], include_sources: bool = True) -> str:
    """Format retrieved chunks into a context string for the LLM prompt."""
    if not results:
        return ""

    parts = []
    for i, item in enumerate(results, 1):
        source = item.get("source", "unknown")
        text   = item.get("text", "")
        score  = item.get("score", 0)

        if include_sources:
            source_name = source.replace(".md", "").replace("_", " ").title()
            parts.append(f"[Source {i}: {source_name} (relevance: {score:.2f})]\n{text}")
        else:
            parts.append(text)

    return "\n\n---\n\n".join(parts)


def retrieve_and_format(
    query: str,
    top_k: Optional[int] = None,
    category: Optional[str] = None,
) -> str:
    """Retrieve and format into a context string (for LLM injection)."""
    results = retrieve(query, top_k=top_k, category=category)
    return format_context(results)


def retrieve_with_sources(
    query: str,
    top_k: Optional[int] = None,
    category: Optional[str] = None,
) -> tuple[str, list[str]]:
    """
    Retrieve, format context, and return the list of unique source names.

    Returns:
        (context_string, [readable_source_name, ...])
        e.g. ("...", ["Capital Gains Taxes", "Tax Advantaged Strategies"])
    """
    results = retrieve(query, top_k=top_k, category=category)
    context = format_context(results)
    sources = list(
        dict.fromkeys(  # deduplicate while preserving order
            r["source"].replace(".md", "").replace("_", " ").title()
            for r in results
            if r.get("source")
        )
    )
    return context, sources
