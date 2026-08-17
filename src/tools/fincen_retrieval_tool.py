"""LLM-facing tool for retrieving FinCEN document context.

The FinCEN RAG Agent calls query_fincen_knowledge(query) to search
the indexed FinCEN Financial Trend Analysis reports and receive
relevant passages with source citations.
"""

import json
import logging

from langchain_core.tools import tool

from src.rag.retriever import retrieve_fincen_context

logger = logging.getLogger(__name__)


def _build_fincen_retrieval(query: str, top_k: int = 5) -> dict:
    """Internal implementation for the FinCEN retrieval tool.

    Parameters
    ----------
    query : str
        Natural language search query.
    top_k : int
        Maximum number of chunks to retrieve.

    Returns
    -------
    dict
        Retrieval results with text chunks, scores, and source metadata.
    """
    return retrieve_fincen_context(query=query, top_k=top_k)


@tool
def query_fincen_knowledge(query: str, top_k: int = 5) -> str:
    """Search the FinCEN Financial Trend Analysis knowledge base.

    Use this tool to find relevant information from official FinCEN
    publications about AML typologies, red flags, SAR filing trends,
    and financial crime patterns.

    Call this tool with a natural language query describing what you
    want to learn. You can call it multiple times with different queries
    to gather broader context.

    Args:
        query: Natural language search query. Be specific — e.g.
            "ransomware payment patterns" rather than just "ransomware".
        top_k: Maximum number of text chunks to return (default 5).

    Returns:
        JSON string with retrieved passages, relevance scores, and
        source document metadata (title, topic, date, URL).
    """
    try:
        result = _build_fincen_retrieval(query, top_k)
        return json.dumps(result, default=str)
    except Exception as exc:
        logger.exception("FinCEN retrieval failed for query: %s", query)
        return json.dumps({
            "error": f"FinCEN knowledge retrieval failed: {exc}",
            "query": query,
        })
