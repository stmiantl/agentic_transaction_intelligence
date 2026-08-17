"""Embeddings wrapper for the FinCEN RAG pipeline.

Uses OpenAI's text-embedding-3-small by default. The model is
configurable via the EMBEDDING_MODEL environment variable.
"""

import logging
import os

from langchain_openai import OpenAIEmbeddings

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"

_embeddings = None


def get_embeddings(model: str | None = None) -> OpenAIEmbeddings:
    """Return a cached OpenAI embeddings instance.

    Parameters
    ----------
    model : str, optional
        Embedding model name. If None, reads from EMBEDDING_MODEL
        env var, falling back to 'text-embedding-3-small'.

    Returns
    -------
    OpenAIEmbeddings
        Configured embeddings instance.

    Raises
    ------
    ValueError
        If OPENAI_API_KEY is not set.
    """
    global _embeddings

    if _embeddings is not None:
        return _embeddings

    if not os.environ.get("OPENAI_API_KEY"):
        raise ValueError(
            "OPENAI_API_KEY environment variable is not set. "
            "OpenAI embeddings require an API key."
        )

    if model is None:
        model = os.environ.get("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)

    logger.info("Initializing embeddings with model=%s", model)
    _embeddings = OpenAIEmbeddings(model=model)
    return _embeddings


def reset_embeddings():
    """Clear the cached embeddings instance (for testing)."""
    global _embeddings
    _embeddings = None
