"""Download and extract text from FinCEN PDF reports.

Uses pypdf to extract text from PDF files downloaded from FinCEN.
Handles network errors gracefully and returns structured page-level text.
"""

import hashlib
import io
import logging
from dataclasses import dataclass

import requests
from pypdf import PdfReader

logger = logging.getLogger(__name__)

# Timeout for HTTP requests (connect, read) in seconds
_REQUEST_TIMEOUT = (15, 60)


@dataclass
class LoadedDocument:
    """A PDF document downloaded and converted to text."""

    url: str
    title: str
    topic: str
    date: str
    text: str
    page_count: int
    content_hash: str


def _compute_hash(content: bytes) -> str:
    """SHA-256 hash of raw PDF bytes for change detection."""
    return hashlib.sha256(content).hexdigest()


def load_pdf_from_url(
    url: str,
    title: str = "",
    topic: str = "",
    date: str = "",
) -> LoadedDocument:
    """Download a PDF from a URL and extract its text content.

    Parameters
    ----------
    url : str
        Full URL to the PDF file.
    title : str
        Human-readable title of the report.
    topic : str
        FinCEN topic category (e.g. 'Ransomware').
    date : str
        Publication date string.

    Returns
    -------
    LoadedDocument
        The extracted text, metadata, and content hash.

    Raises
    ------
    requests.RequestException
        If the download fails.
    ValueError
        If the PDF cannot be parsed.
    """
    logger.info("Downloading PDF: %s", url)

    response = requests.get(url, timeout=_REQUEST_TIMEOUT, headers={
        "User-Agent": "Mozilla/5.0 (AML Research Bot)",
    })
    response.raise_for_status()

    raw_bytes = response.content
    content_hash = _compute_hash(raw_bytes)

    try:
        reader = PdfReader(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise ValueError(f"Failed to parse PDF from {url}: {exc}") from exc

    pages_text = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            pages_text.append(text.strip())

    full_text = "\n\n".join(pages_text)
    if not full_text.strip():
        logger.warning("PDF at %s yielded no extractable text", url)

    return LoadedDocument(
        url=url,
        title=title,
        topic=topic,
        date=date,
        text=full_text,
        page_count=len(reader.pages),
        content_hash=content_hash,
    )


def load_pdf_from_bytes(
    content: bytes,
    url: str = "",
    title: str = "",
    topic: str = "",
    date: str = "",
) -> LoadedDocument:
    """Extract text from PDF bytes already in memory.

    Useful for testing and for cases where the PDF is already downloaded.
    """
    content_hash = _compute_hash(content)

    try:
        reader = PdfReader(io.BytesIO(content))
    except Exception as exc:
        raise ValueError(f"Failed to parse PDF bytes: {exc}") from exc

    pages_text = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            pages_text.append(text.strip())

    full_text = "\n\n".join(pages_text)

    return LoadedDocument(
        url=url,
        title=title,
        topic=topic,
        date=date,
        text=full_text,
        page_count=len(reader.pages),
        content_hash=content_hash,
    )
