"""Split loaded documents into chunks for embedding.

Uses LangChain's RecursiveCharacterTextSplitter with metadata
propagation so each chunk retains its source document information.
"""

import logging

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.rag.loader import LoadedDocument

logger = logging.getLogger(__name__)

# Defaults tuned for FinCEN reports — dense regulatory prose
DEFAULT_CHUNK_SIZE = 1200
DEFAULT_CHUNK_OVERLAP = 200


def chunk_documents(
    documents: list[LoadedDocument],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[dict]:
    """Split documents into overlapping text chunks with metadata.

    Parameters
    ----------
    documents : list[LoadedDocument]
        Documents to split.
    chunk_size : int
        Target chunk size in characters.
    chunk_overlap : int
        Overlap between consecutive chunks.

    Returns
    -------
    list[dict]
        Each dict has keys: 'text', 'metadata'.
        Metadata includes: url, title, topic, date, content_hash,
        chunk_index, total_chunks.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    all_chunks: list[dict] = []

    for doc in documents:
        if not doc.text.strip():
            logger.warning("Skipping empty document: %s", doc.url)
            continue

        texts = splitter.split_text(doc.text)

        for i, text in enumerate(texts):
            all_chunks.append({
                "text": text,
                "metadata": {
                    "url": doc.url,
                    "title": doc.title,
                    "topic": doc.topic,
                    "date": doc.date,
                    "content_hash": doc.content_hash,
                    "chunk_index": i,
                    "total_chunks": len(texts),
                    "page_count": doc.page_count,
                },
            })

    logger.info(
        "Chunked %d documents into %d chunks (size=%d, overlap=%d)",
        len(documents), len(all_chunks), chunk_size, chunk_overlap,
    )
    return all_chunks
