"""Orchestrator for the FinCEN document ingestion pipeline.

Pipeline: scrape listing page → download PDFs → extract text →
chunk → embed → store in Chroma. Supports incremental updates
using content hashing — unchanged documents are skipped.
"""

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import requests

from src.rag.scraper import scrape_fincen_reports, FINCEN_LISTING_URL, ReportMetadata
from src.rag.loader import load_pdf_from_url, LoadedDocument
from src.rag.chunker import chunk_documents
from src.rag.vectorstore import (
    get_vectorstore,
    load_hash_registry,
    save_hash_registry,
    load_sync_metadata,
    save_sync_metadata,
    DEFAULT_PERSIST_DIR,
)

logger = logging.getLogger(__name__)

# Timeout for fetching the listing page
_LISTING_TIMEOUT = 30


@dataclass
class IngestResult:
    """Summary of an ingestion run."""

    total_discovered: int = 0
    skipped_unchanged: int = 0
    newly_ingested: int = 0
    failed: int = 0
    total_chunks: int = 0
    errors: list[str] | None = None

    def to_dict(self) -> dict:
        return {
            "total_discovered": self.total_discovered,
            "skipped_unchanged": self.skipped_unchanged,
            "newly_ingested": self.newly_ingested,
            "failed": self.failed,
            "total_chunks": self.total_chunks,
            "errors": self.errors or [],
        }


def _fetch_listing_html(url: str = FINCEN_LISTING_URL) -> str:
    """Download the FinCEN listing page HTML."""
    logger.info("Fetching FinCEN listing page: %s", url)
    response = requests.get(url, timeout=_LISTING_TIMEOUT, headers={
        "User-Agent": "Mozilla/5.0 (AML Research Bot)",
    })
    response.raise_for_status()
    return response.text


def ingest_fincen_reports(
    html: str | None = None,
    persist_directory: str | Path | None = None,
    embeddings=None,
    force: bool = False,
) -> IngestResult:
    """Run the full ingestion pipeline.

    Parameters
    ----------
    html : str, optional
        Pre-fetched HTML of the listing page. If None, fetches live.
    persist_directory : str or Path, optional
        Chroma persistence directory. Defaults to data/vectorstore/fincen/.
    embeddings : Embeddings, optional
        Embeddings instance. If None, uses get_embeddings().
    force : bool
        If True, re-ingest all documents even if hashes match.

    Returns
    -------
    IngestResult
        Summary of what was ingested, skipped, or failed.
    """
    if persist_directory is None:
        persist_directory = DEFAULT_PERSIST_DIR

    result = IngestResult(errors=[])

    # Step 1: Get listing page
    if html is None:
        html = _fetch_listing_html()

    # Step 2: Scrape report metadata
    reports = scrape_fincen_reports(html)
    result.total_discovered = len(reports)
    logger.info("Discovered %d reports", len(reports))

    if not reports:
        logger.warning("No reports found on the listing page")
        return result

    # Step 3: Check content hashes for incremental updates
    hash_registry = load_hash_registry(persist_directory)

    # Step 4: Download, parse, and chunk new/changed documents
    documents_to_ingest: list[LoadedDocument] = []

    for report in reports:
        try:
            doc = load_pdf_from_url(
                url=report.url,
                title=report.title,
                topic=report.topic,
                date=report.date,
            )
        except Exception as exc:
            logger.error("Failed to load %s: %s", report.url, exc)
            result.failed += 1
            result.errors.append(f"Failed to load {report.url}: {exc}")
            continue

        # Check if content has changed
        old_hash = hash_registry.get(report.url)
        if not force and old_hash == doc.content_hash:
            logger.info("Skipping unchanged: %s", report.title)
            result.skipped_unchanged += 1
            continue

        documents_to_ingest.append(doc)
        # Update registry with new hash
        hash_registry[report.url] = doc.content_hash

    if not documents_to_ingest:
        logger.info("No new or changed documents to ingest")
        # Save registry even if nothing new (to persist any hash updates)
        save_hash_registry(hash_registry, persist_directory)
        save_sync_metadata(
            {"last_sync_timestamp": datetime.now(timezone.utc).isoformat()},
            persist_directory,
        )
        return result

    # Step 5: Chunk documents
    chunks = chunk_documents(documents_to_ingest)
    result.total_chunks = len(chunks)

    # Step 6: Add to vector store
    store = get_vectorstore(persist_directory, embeddings)

    texts = [c["text"] for c in chunks]
    metadatas = [c["metadata"] for c in chunks]

    # Remove old chunks for documents being re-ingested
    urls_to_reingest = {doc.url for doc in documents_to_ingest}
    _remove_old_chunks(store, urls_to_reingest)

    store.add_texts(texts=texts, metadatas=metadatas)
    result.newly_ingested = len(documents_to_ingest)

    # Step 7: Persist hash registry and sync timestamp
    save_hash_registry(hash_registry, persist_directory)
    save_sync_metadata(
        {"last_sync_timestamp": datetime.now(timezone.utc).isoformat()},
        persist_directory,
    )

    logger.info(
        "Ingestion complete: %d new, %d skipped, %d failed, %d chunks",
        result.newly_ingested, result.skipped_unchanged,
        result.failed, result.total_chunks,
    )
    return result


def _remove_old_chunks(store, urls: set[str]) -> None:
    """Remove existing chunks for URLs about to be re-ingested."""
    if not urls:
        return
    try:
        collection = store._collection
        for url in urls:
            existing = collection.get(where={"url": url})
            if existing and existing["ids"]:
                collection.delete(ids=existing["ids"])
                logger.info("Removed %d old chunks for %s", len(existing["ids"]), url)
    except Exception as exc:
        logger.warning("Could not remove old chunks: %s", exc)


def get_sync_status(persist_directory: str | Path | None = None) -> dict:
    """Return the current sync status of the knowledge base.

    Returns
    -------
    dict
        Keys: 'indexed_documents' (count), 'document_urls' (list),
        'has_index' (bool), 'last_sync_timestamp' (ISO string or None).
    """
    if persist_directory is None:
        persist_directory = DEFAULT_PERSIST_DIR

    registry = load_hash_registry(persist_directory)
    sync_meta = load_sync_metadata(persist_directory)

    return {
        "has_index": len(registry) > 0,
        "indexed_documents": len(registry),
        "document_urls": list(registry.keys()),
        "last_sync_timestamp": sync_meta.get("last_sync_timestamp"),
    }
