"""Retriever for FinCEN document context.

Wraps ChromaDB similarity search with result formatting suitable
for LLM consumption. Returns structured context with source citations.
"""

import logging
from pathlib import Path

from src.rag.vectorstore import get_vectorstore, DEFAULT_PERSIST_DIR

logger = logging.getLogger(__name__)

DEFAULT_TOP_K = 5


def retrieve_fincen_context(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    persist_directory: str | Path | None = None,
    embeddings=None,
) -> dict:
    """Retrieve relevant FinCEN document chunks for a query.

    Parameters
    ----------
    query : str
        The search query (natural language).
    top_k : int
        Maximum number of chunks to return.
    persist_directory : str or Path, optional
        Chroma persistence directory.
    embeddings : Embeddings, optional
        Embeddings instance for the vector store.

    Returns
    -------
    dict
        Keys:
        - 'query': the original query
        - 'results': list of dicts with 'text', 'score', 'metadata'
        - 'sources': deduplicated list of source documents cited
    """
    store = get_vectorstore(persist_directory, embeddings)

    docs_and_scores = store.similarity_search_with_relevance_scores(
        query, k=top_k,
    )

    results = []
    sources_seen: dict[str, dict] = {}

    for doc, score in docs_and_scores:
        meta = doc.metadata or {}
        url = meta.get("url", "")

        results.append({
            "text": doc.page_content,
            "score": round(float(score), 4),
            "metadata": {
                "title": meta.get("title", ""),
                "topic": meta.get("topic", ""),
                "date": meta.get("date", ""),
                "url": url,
                "chunk_index": meta.get("chunk_index", 0),
                "total_chunks": meta.get("total_chunks", 0),
            },
        })

        # Deduplicate sources
        if url and url not in sources_seen:
            sources_seen[url] = {
                "title": meta.get("title", ""),
                "topic": meta.get("topic", ""),
                "date": meta.get("date", ""),
                "url": url,
            }

    logger.info("Retrieved %d chunks for query: %s...", len(results), query[:60])

    return {
        "query": query,
        "results": results,
        "sources": list(sources_seen.values()),
    }
