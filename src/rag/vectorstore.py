"""ChromaDB vector store wrapper for FinCEN document embeddings.

Provides a persistent local Chroma collection that survives across
process restarts. Supports incremental updates via content hashing —
only new or changed documents are re-embedded.
"""

import json
import logging
from pathlib import Path

from langchain_chroma import Chroma

from src.rag.embeddings import get_embeddings

logger = logging.getLogger(__name__)

_BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_PERSIST_DIR = _BASE_DIR / "data" / "vectorstore" / "fincen"
COLLECTION_NAME = "fincen_reports"
HASH_REGISTRY_FILE = "ingested_hashes.json"

_vectorstore = None


def get_vectorstore(
    persist_directory: str | Path | None = None,
    embeddings=None,
) -> Chroma:
    """Return a cached Chroma vector store instance.

    Parameters
    ----------
    persist_directory : str or Path, optional
        Directory for persistent storage. Defaults to
        data/vectorstore/fincen/ under the project root.
    embeddings : Embeddings, optional
        Embeddings instance. If None, uses get_embeddings().

    Returns
    -------
    Chroma
        Persistent Chroma vector store.
    """
    global _vectorstore

    if _vectorstore is not None:
        return _vectorstore

    if persist_directory is None:
        persist_directory = DEFAULT_PERSIST_DIR

    persist_directory = Path(persist_directory)
    persist_directory.mkdir(parents=True, exist_ok=True)

    if embeddings is None:
        embeddings = get_embeddings()

    logger.info("Initializing Chroma at %s", persist_directory)
    _vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(persist_directory),
    )
    return _vectorstore


def reset_vectorstore():
    """Clear the cached vector store instance (for testing)."""
    global _vectorstore
    _vectorstore = None


def load_hash_registry(persist_directory: str | Path | None = None) -> dict:
    """Load the registry of ingested content hashes.

    Returns a dict mapping URL → content_hash for all previously
    ingested documents. Used to skip re-embedding unchanged docs.
    """
    if persist_directory is None:
        persist_directory = DEFAULT_PERSIST_DIR

    registry_path = Path(persist_directory) / HASH_REGISTRY_FILE
    if registry_path.exists():
        with open(registry_path, "r") as f:
            return json.load(f)
    return {}


def save_hash_registry(
    registry: dict,
    persist_directory: str | Path | None = None,
) -> None:
    """Persist the hash registry to disk."""
    if persist_directory is None:
        persist_directory = DEFAULT_PERSIST_DIR

    persist_directory = Path(persist_directory)
    persist_directory.mkdir(parents=True, exist_ok=True)
    registry_path = persist_directory / HASH_REGISTRY_FILE
    with open(registry_path, "w") as f:
        json.dump(registry, f, indent=2)
    logger.info("Saved hash registry with %d entries", len(registry))


SYNC_METADATA_FILE = "sync_metadata.json"


def load_sync_metadata(persist_directory: str | Path | None = None) -> dict:
    """Load sync metadata (last sync timestamp, etc.).

    Returns
    -------
    dict
        Keys: 'last_sync_timestamp' (ISO string or None).
    """
    if persist_directory is None:
        persist_directory = DEFAULT_PERSIST_DIR

    meta_path = Path(persist_directory) / SYNC_METADATA_FILE
    if meta_path.exists():
        with open(meta_path, "r") as f:
            return json.load(f)
    return {}


def save_sync_metadata(
    metadata: dict,
    persist_directory: str | Path | None = None,
) -> None:
    """Persist sync metadata to disk."""
    if persist_directory is None:
        persist_directory = DEFAULT_PERSIST_DIR

    persist_directory = Path(persist_directory)
    persist_directory.mkdir(parents=True, exist_ok=True)
    meta_path = persist_directory / SYNC_METADATA_FILE
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
