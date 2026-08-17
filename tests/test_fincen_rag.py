"""Tests for the FinCEN Document RAG pipeline.

All tests are deterministic — no live API calls, no LLM invocations.
Uses mocks and fixtures throughout.
"""

import hashlib
import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch, PropertyMock

import pytest

# ─── Test data paths ─────────────────────────────────────────────

TESTS_DIR = Path(__file__).resolve().parent
SAMPLE_HTML_PATH = TESTS_DIR / "data" / "fincen_sample_page.html"
RAG_QUESTIONS_PATH = TESTS_DIR / "data" / "fincen_rag_questions.json"


@pytest.fixture
def sample_html():
    """Load the sample FinCEN listing page HTML."""
    return SAMPLE_HTML_PATH.read_text(encoding="utf-8")


@pytest.fixture
def rag_questions():
    """Load the RAG evaluation question set."""
    with open(RAG_QUESTIONS_PATH, "r") as f:
        return json.load(f)


# ═══════════════════════════════════════════════════════════════════
# SCRAPER TESTS
# ═══════════════════════════════════════════════════════════════════

class TestScraper:
    """Tests for src.rag.scraper."""

    def test_scrape_finds_all_english_reports(self, sample_html):
        from src.rag.scraper import scrape_fincen_reports

        reports = scrape_fincen_reports(sample_html)
        # Sample page has 7 English PDFs (1 Spanish is excluded)
        assert len(reports) == 7

    def test_scrape_excludes_spanish_translations(self, sample_html):
        from src.rag.scraper import scrape_fincen_reports

        reports = scrape_fincen_reports(sample_html)
        urls = [r.url for r in reports]
        assert not any("_esp" in u for u in urls)
        titles = [r.title for r in reports]
        assert not any("Spanish" in t for t in titles)

    def test_scrape_extracts_topics(self, sample_html):
        from src.rag.scraper import scrape_fincen_reports

        reports = scrape_fincen_reports(sample_html)
        topics = {r.topic for r in reports}
        assert "Ransomware" in topics
        assert "Business Email Compromise" in topics
        assert "Elder Financial Exploitation" in topics

    def test_scrape_extracts_dates(self, sample_html):
        from src.rag.scraper import scrape_fincen_reports

        reports = scrape_fincen_reports(sample_html)
        bec = [r for r in reports if "Business Email" in r.title][0]
        assert bec.date == "June 15, 2024"

    def test_scrape_resolves_relative_urls(self, sample_html):
        from src.rag.scraper import scrape_fincen_reports

        reports = scrape_fincen_reports(sample_html)
        for r in reports:
            assert r.url.startswith("https://www.fincen.gov/")

    def test_scrape_no_duplicate_urls(self, sample_html):
        from src.rag.scraper import scrape_fincen_reports

        reports = scrape_fincen_reports(sample_html)
        urls = [r.url for r in reports]
        assert len(urls) == len(set(urls))

    def test_scrape_ignores_non_pdf_links(self, sample_html):
        from src.rag.scraper import scrape_fincen_reports

        reports = scrape_fincen_reports(sample_html)
        for r in reports:
            assert r.url.lower().endswith(".pdf")

    def test_scrape_empty_html(self):
        from src.rag.scraper import scrape_fincen_reports

        reports = scrape_fincen_reports("<html><body></body></html>")
        assert reports == []

    def test_scrape_no_body_field(self):
        """Scraper falls back to full page when body field div is absent."""
        from src.rag.scraper import scrape_fincen_reports

        html = '<html><body><a href="/test.pdf">Report</a></body></html>'
        reports = scrape_fincen_reports(html)
        assert len(reports) == 1

    def test_report_metadata_to_dict(self, sample_html):
        from src.rag.scraper import scrape_fincen_reports

        reports = scrape_fincen_reports(sample_html)
        d = reports[0].to_dict()
        assert "title" in d
        assert "url" in d
        assert "topic" in d
        assert "date" in d

    def test_extract_date_helper(self):
        from src.rag.scraper import _extract_date

        assert _extract_date("Some text (March 30, 2023) more text") == "March 30, 2023"
        assert _extract_date("No date here") == ""
        assert _extract_date("(June 15, 2024)") == "June 15, 2024"

    def test_is_spanish_helper(self):
        from src.rag.scraper import _is_spanish

        assert _is_spanish("Análisis (Spanish)", "/test.pdf")
        assert _is_spanish("Report", "/test_esp.pdf")
        assert not _is_spanish("Financial Trend Analysis", "/test.pdf")


# ═══════════════════════════════════════════════════════════════════
# LOADER TESTS
# ═══════════════════════════════════════════════════════════════════

class TestLoader:
    """Tests for src.rag.loader."""

    def _make_minimal_pdf(self) -> bytes:
        """Create a minimal valid PDF with text content."""
        from pypdf import PdfWriter
        import io

        writer = PdfWriter()
        writer.add_blank_page(width=612, height=792)
        # Add metadata as a proxy for content
        writer.add_metadata({"/Title": "Test PDF"})
        buf = io.BytesIO()
        writer.write(buf)
        return buf.getvalue()

    def test_load_pdf_from_bytes(self):
        from src.rag.loader import load_pdf_from_bytes

        pdf_bytes = self._make_minimal_pdf()
        doc = load_pdf_from_bytes(
            pdf_bytes,
            url="https://example.com/test.pdf",
            title="Test Report",
            topic="Testing",
            date="January 1, 2024",
        )
        assert doc.url == "https://example.com/test.pdf"
        assert doc.title == "Test Report"
        assert doc.topic == "Testing"
        assert doc.page_count == 1
        assert len(doc.content_hash) == 64  # SHA-256 hex

    def test_content_hash_deterministic(self):
        from src.rag.loader import load_pdf_from_bytes

        pdf_bytes = self._make_minimal_pdf()
        doc1 = load_pdf_from_bytes(pdf_bytes)
        doc2 = load_pdf_from_bytes(pdf_bytes)
        assert doc1.content_hash == doc2.content_hash

    def test_different_content_different_hash(self):
        from src.rag.loader import load_pdf_from_bytes, _compute_hash

        hash1 = _compute_hash(b"content1")
        hash2 = _compute_hash(b"content2")
        assert hash1 != hash2

    def test_load_pdf_from_bytes_invalid_pdf(self):
        from src.rag.loader import load_pdf_from_bytes

        with pytest.raises(ValueError, match="Failed to parse PDF"):
            load_pdf_from_bytes(b"not a pdf")

    def test_load_pdf_from_url_network_error(self):
        from src.rag.loader import load_pdf_from_url

        with patch("src.rag.loader.requests.get") as mock_get:
            mock_get.side_effect = Exception("Connection failed")
            with pytest.raises(Exception, match="Connection failed"):
                load_pdf_from_url("https://example.com/fail.pdf")

    def test_load_pdf_from_url_success(self):
        from src.rag.loader import load_pdf_from_url

        pdf_bytes = self._make_minimal_pdf()
        mock_response = MagicMock()
        mock_response.content = pdf_bytes
        mock_response.raise_for_status = MagicMock()

        with patch("src.rag.loader.requests.get", return_value=mock_response):
            doc = load_pdf_from_url(
                "https://example.com/test.pdf",
                title="Test",
                topic="Testing",
            )
            assert doc.page_count == 1
            assert doc.url == "https://example.com/test.pdf"


# ═══════════════════════════════════════════════════════════════════
# CHUNKER TESTS
# ═══════════════════════════════════════════════════════════════════

class TestChunker:
    """Tests for src.rag.chunker."""

    def _make_doc(self, text="", url="https://example.com/test.pdf"):
        from src.rag.loader import LoadedDocument
        return LoadedDocument(
            url=url, title="Test", topic="Testing",
            date="2024", text=text, page_count=1,
            content_hash="abc123",
        )

    def test_chunk_single_document(self):
        from src.rag.chunker import chunk_documents

        doc = self._make_doc("Hello world. " * 200)
        chunks = chunk_documents([doc], chunk_size=100, chunk_overlap=20)
        assert len(chunks) > 1

    def test_chunk_preserves_metadata(self):
        from src.rag.chunker import chunk_documents

        doc = self._make_doc("Hello world. " * 200)
        chunks = chunk_documents([doc], chunk_size=100, chunk_overlap=20)
        for chunk in chunks:
            assert "text" in chunk
            assert "metadata" in chunk
            meta = chunk["metadata"]
            assert meta["url"] == "https://example.com/test.pdf"
            assert meta["title"] == "Test"
            assert meta["topic"] == "Testing"
            assert meta["content_hash"] == "abc123"
            assert "chunk_index" in meta
            assert "total_chunks" in meta

    def test_chunk_index_sequential(self):
        from src.rag.chunker import chunk_documents

        doc = self._make_doc("Hello world. " * 200)
        chunks = chunk_documents([doc], chunk_size=100, chunk_overlap=20)
        indices = [c["metadata"]["chunk_index"] for c in chunks]
        assert indices == list(range(len(chunks)))

    def test_chunk_total_chunks_consistent(self):
        from src.rag.chunker import chunk_documents

        doc = self._make_doc("Hello world. " * 200)
        chunks = chunk_documents([doc], chunk_size=100, chunk_overlap=20)
        for chunk in chunks:
            assert chunk["metadata"]["total_chunks"] == len(chunks)

    def test_chunk_empty_document_skipped(self):
        from src.rag.chunker import chunk_documents

        doc = self._make_doc("")
        chunks = chunk_documents([doc])
        assert chunks == []

    def test_chunk_whitespace_only_skipped(self):
        from src.rag.chunker import chunk_documents

        doc = self._make_doc("   \n\n  ")
        chunks = chunk_documents([doc])
        assert chunks == []

    def test_chunk_multiple_documents(self):
        from src.rag.chunker import chunk_documents

        doc1 = self._make_doc("First document. " * 100, url="https://example.com/1.pdf")
        doc2 = self._make_doc("Second document. " * 100, url="https://example.com/2.pdf")
        chunks = chunk_documents([doc1, doc2], chunk_size=100, chunk_overlap=20)
        urls = {c["metadata"]["url"] for c in chunks}
        assert urls == {"https://example.com/1.pdf", "https://example.com/2.pdf"}

    def test_chunk_default_params(self):
        from src.rag.chunker import DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP

        assert DEFAULT_CHUNK_SIZE == 1200
        assert DEFAULT_CHUNK_OVERLAP == 200

    def test_chunk_respects_size(self):
        from src.rag.chunker import chunk_documents

        doc = self._make_doc("Word " * 1000)
        chunks = chunk_documents([doc], chunk_size=200, chunk_overlap=20)
        for chunk in chunks:
            # Allow some tolerance for the splitter
            assert len(chunk["text"]) <= 250


# ═══════════════════════════════════════════════════════════════════
# EMBEDDINGS TESTS
# ═══════════════════════════════════════════════════════════════════

class TestEmbeddings:
    """Tests for src.rag.embeddings."""

    def test_get_embeddings_requires_api_key(self):
        from src.rag.embeddings import get_embeddings, reset_embeddings

        reset_embeddings()
        with patch.dict("os.environ", {"OPENAI_API_KEY": ""}, clear=False):
            with pytest.raises(ValueError, match="OPENAI_API_KEY"):
                get_embeddings()

    def test_get_embeddings_default_model(self):
        from src.rag.embeddings import get_embeddings, reset_embeddings, DEFAULT_EMBEDDING_MODEL

        reset_embeddings()
        with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}, clear=False):
            with patch("src.rag.embeddings.OpenAIEmbeddings") as MockEmb:
                mock_instance = MagicMock()
                MockEmb.return_value = mock_instance
                result = get_embeddings()
                MockEmb.assert_called_once_with(model=DEFAULT_EMBEDDING_MODEL)
                assert result is mock_instance
        reset_embeddings()

    def test_get_embeddings_custom_model(self):
        from src.rag.embeddings import get_embeddings, reset_embeddings

        reset_embeddings()
        with patch.dict("os.environ", {
            "OPENAI_API_KEY": "test-key",
            "EMBEDDING_MODEL": "text-embedding-3-large",
        }, clear=False):
            with patch("src.rag.embeddings.OpenAIEmbeddings") as MockEmb:
                MockEmb.return_value = MagicMock()
                get_embeddings()
                MockEmb.assert_called_once_with(model="text-embedding-3-large")
        reset_embeddings()

    def test_get_embeddings_cached(self):
        from src.rag.embeddings import get_embeddings, reset_embeddings

        reset_embeddings()
        with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}, clear=False):
            with patch("src.rag.embeddings.OpenAIEmbeddings") as MockEmb:
                mock_instance = MagicMock()
                MockEmb.return_value = mock_instance
                result1 = get_embeddings()
                result2 = get_embeddings()
                assert result1 is result2
                MockEmb.assert_called_once()
        reset_embeddings()

    def test_reset_clears_cache(self):
        from src.rag.embeddings import get_embeddings, reset_embeddings

        reset_embeddings()
        with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}, clear=False):
            with patch("src.rag.embeddings.OpenAIEmbeddings") as MockEmb:
                MockEmb.return_value = MagicMock()
                get_embeddings()
                reset_embeddings()
                get_embeddings()
                assert MockEmb.call_count == 2
        reset_embeddings()


# ═══════════════════════════════════════════════════════════════════
# VECTORSTORE TESTS
# ═══════════════════════════════════════════════════════════════════

class TestVectorStore:
    """Tests for src.rag.vectorstore."""

    def test_hash_registry_roundtrip(self):
        from src.rag.vectorstore import load_hash_registry, save_hash_registry

        with tempfile.TemporaryDirectory() as tmpdir:
            registry = {"https://example.com/1.pdf": "hash1", "https://example.com/2.pdf": "hash2"}
            save_hash_registry(registry, tmpdir)
            loaded = load_hash_registry(tmpdir)
            assert loaded == registry

    def test_hash_registry_empty_when_missing(self):
        from src.rag.vectorstore import load_hash_registry

        with tempfile.TemporaryDirectory() as tmpdir:
            loaded = load_hash_registry(tmpdir)
            assert loaded == {}

    def test_reset_vectorstore(self):
        from src.rag.vectorstore import reset_vectorstore
        import src.rag.vectorstore as vs_mod

        vs_mod._vectorstore = "something"
        reset_vectorstore()
        assert vs_mod._vectorstore is None

    def test_get_vectorstore_creates_directory(self):
        from src.rag.vectorstore import get_vectorstore, reset_vectorstore

        reset_vectorstore()
        with tempfile.TemporaryDirectory() as tmpdir:
            persist_dir = Path(tmpdir) / "new_subdir" / "chroma"
            mock_embeddings = MagicMock()
            with patch("src.rag.vectorstore.Chroma") as MockChroma:
                MockChroma.return_value = MagicMock()
                get_vectorstore(persist_dir, mock_embeddings)
                assert persist_dir.exists()
                MockChroma.assert_called_once()
        reset_vectorstore()

    def test_get_vectorstore_cached(self):
        from src.rag.vectorstore import get_vectorstore, reset_vectorstore

        reset_vectorstore()
        with tempfile.TemporaryDirectory() as tmpdir:
            mock_embeddings = MagicMock()
            with patch("src.rag.vectorstore.Chroma") as MockChroma:
                mock_store = MagicMock()
                MockChroma.return_value = mock_store
                result1 = get_vectorstore(tmpdir, mock_embeddings)
                result2 = get_vectorstore(tmpdir, mock_embeddings)
                assert result1 is result2
                MockChroma.assert_called_once()
        reset_vectorstore()


# ═══════════════════════════════════════════════════════════════════
# INGEST TESTS
# ═══════════════════════════════════════════════════════════════════

class TestIngest:
    """Tests for src.rag.ingest."""

    def test_ingest_result_to_dict(self):
        from src.rag.ingest import IngestResult

        result = IngestResult(
            total_discovered=5, skipped_unchanged=2,
            newly_ingested=3, failed=0, total_chunks=30,
        )
        d = result.to_dict()
        assert d["total_discovered"] == 5
        assert d["newly_ingested"] == 3
        assert d["errors"] == []

    def test_ingest_empty_page(self):
        from src.rag.ingest import ingest_fincen_reports

        with tempfile.TemporaryDirectory() as tmpdir:
            result = ingest_fincen_reports(
                html="<html><body></body></html>",
                persist_directory=tmpdir,
            )
            assert result.total_discovered == 0
            assert result.newly_ingested == 0

    def test_ingest_skips_unchanged(self, sample_html):
        """Documents with matching hashes are skipped."""
        from src.rag.ingest import ingest_fincen_reports
        from src.rag.scraper import scrape_fincen_reports
        from src.rag.vectorstore import save_hash_registry

        reports = scrape_fincen_reports(sample_html)
        fake_hash = "fakehash123"

        with tempfile.TemporaryDirectory() as tmpdir:
            # Pre-populate registry with matching hashes
            registry = {}
            for r in reports:
                registry[r.url] = fake_hash

            save_hash_registry(registry, tmpdir)

            # Mock the PDF loader to return documents with the same hash
            with patch("src.rag.ingest.load_pdf_from_url") as mock_load:
                mock_doc = MagicMock()
                mock_doc.content_hash = fake_hash
                mock_doc.url = reports[0].url
                mock_doc.text = "some text"
                mock_load.return_value = mock_doc

                result = ingest_fincen_reports(
                    html=sample_html,
                    persist_directory=tmpdir,
                )
                assert result.skipped_unchanged == len(reports)
                assert result.newly_ingested == 0

    def test_ingest_processes_new_documents(self, sample_html):
        """New documents are downloaded, chunked, and stored."""
        from src.rag.ingest import ingest_fincen_reports
        from src.rag.loader import LoadedDocument

        with tempfile.TemporaryDirectory() as tmpdir:
            mock_doc = LoadedDocument(
                url="https://www.fincen.gov/system/files/shared/FTA_BEC_2024.pdf",
                title="Test", topic="Testing", date="2024",
                text="Important finding about money laundering. " * 50,
                page_count=3, content_hash="newhash123",
            )

            with patch("src.rag.ingest.load_pdf_from_url", return_value=mock_doc):
                mock_store = MagicMock()
                with patch("src.rag.ingest.get_vectorstore", return_value=mock_store):
                    result = ingest_fincen_reports(
                        html=sample_html,
                        persist_directory=tmpdir,
                    )
                    assert result.total_discovered == 7
                    assert result.newly_ingested == 7
                    assert result.total_chunks > 0
                    mock_store.add_texts.assert_called_once()

    def test_ingest_handles_download_failures(self, sample_html):
        from src.rag.ingest import ingest_fincen_reports

        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("src.rag.ingest.load_pdf_from_url") as mock_load:
                mock_load.side_effect = Exception("Download failed")

                result = ingest_fincen_reports(
                    html=sample_html,
                    persist_directory=tmpdir,
                )
                assert result.failed == 7
                assert result.newly_ingested == 0
                assert len(result.errors) == 7

    def test_ingest_force_reingests(self, sample_html):
        """force=True re-ingests even when hashes match."""
        from src.rag.ingest import ingest_fincen_reports
        from src.rag.loader import LoadedDocument
        from src.rag.vectorstore import save_hash_registry

        with tempfile.TemporaryDirectory() as tmpdir:
            # Pre-populate with matching hashes
            save_hash_registry(
                {"https://www.fincen.gov/system/files/shared/FTA_BEC_2024.pdf": "samehash"},
                tmpdir,
            )

            mock_doc = LoadedDocument(
                url="https://www.fincen.gov/system/files/shared/FTA_BEC_2024.pdf",
                title="Test", topic="Testing", date="2024",
                text="Content here. " * 50,
                page_count=1, content_hash="samehash",
            )

            with patch("src.rag.ingest.load_pdf_from_url", return_value=mock_doc):
                mock_store = MagicMock()
                # Mock _collection for _remove_old_chunks
                mock_collection = MagicMock()
                mock_collection.get.return_value = {"ids": []}
                mock_store._collection = mock_collection

                with patch("src.rag.ingest.get_vectorstore", return_value=mock_store):
                    result = ingest_fincen_reports(
                        html=sample_html,
                        persist_directory=tmpdir,
                        force=True,
                    )
                    assert result.newly_ingested == 7
                    assert result.skipped_unchanged == 0

    def test_get_sync_status_empty(self):
        from src.rag.ingest import get_sync_status

        with tempfile.TemporaryDirectory() as tmpdir:
            status = get_sync_status(tmpdir)
            assert status["has_index"] is False
            assert status["indexed_documents"] == 0
            assert status["document_urls"] == []

    def test_get_sync_status_populated(self):
        from src.rag.ingest import get_sync_status
        from src.rag.vectorstore import save_hash_registry

        with tempfile.TemporaryDirectory() as tmpdir:
            save_hash_registry({"url1": "hash1", "url2": "hash2"}, tmpdir)
            status = get_sync_status(tmpdir)
            assert status["has_index"] is True
            assert status["indexed_documents"] == 2
            assert len(status["document_urls"]) == 2


# ═══════════════════════════════════════════════════════════════════
# RETRIEVER TESTS
# ═══════════════════════════════════════════════════════════════════

class TestRetriever:
    """Tests for src.rag.retriever."""

    def _make_mock_doc(self, text, meta):
        doc = MagicMock()
        doc.page_content = text
        doc.metadata = meta
        return doc

    def test_retrieve_returns_structured_result(self):
        from src.rag.retriever import retrieve_fincen_context
        from src.rag.vectorstore import reset_vectorstore

        reset_vectorstore()
        mock_doc = self._make_mock_doc(
            "Ransomware payments typically use cryptocurrency.",
            {"url": "https://example.com/test.pdf", "title": "Test Report",
             "topic": "Ransomware", "date": "2023", "chunk_index": 0, "total_chunks": 5},
        )

        mock_store = MagicMock()
        mock_store.similarity_search_with_relevance_scores.return_value = [
            (mock_doc, 0.85),
        ]

        with patch("src.rag.retriever.get_vectorstore", return_value=mock_store):
            result = retrieve_fincen_context("ransomware payments")

        assert result["query"] == "ransomware payments"
        assert len(result["results"]) == 1
        assert result["results"][0]["text"] == "Ransomware payments typically use cryptocurrency."
        assert result["results"][0]["score"] == 0.85
        assert len(result["sources"]) == 1
        assert result["sources"][0]["title"] == "Test Report"

    def test_retrieve_deduplicates_sources(self):
        from src.rag.retriever import retrieve_fincen_context
        from src.rag.vectorstore import reset_vectorstore

        reset_vectorstore()
        meta = {"url": "https://example.com/test.pdf", "title": "Test",
                "topic": "Ransomware", "date": "2023", "chunk_index": 0, "total_chunks": 5}
        doc1 = self._make_mock_doc("Chunk 1", {**meta, "chunk_index": 0})
        doc2 = self._make_mock_doc("Chunk 2", {**meta, "chunk_index": 1})

        mock_store = MagicMock()
        mock_store.similarity_search_with_relevance_scores.return_value = [
            (doc1, 0.9), (doc2, 0.8),
        ]

        with patch("src.rag.retriever.get_vectorstore", return_value=mock_store):
            result = retrieve_fincen_context("test query")

        assert len(result["results"]) == 2
        assert len(result["sources"]) == 1  # Deduplicated

    def test_retrieve_empty_results(self):
        from src.rag.retriever import retrieve_fincen_context
        from src.rag.vectorstore import reset_vectorstore

        reset_vectorstore()
        mock_store = MagicMock()
        mock_store.similarity_search_with_relevance_scores.return_value = []

        with patch("src.rag.retriever.get_vectorstore", return_value=mock_store):
            result = retrieve_fincen_context("obscure query")

        assert result["results"] == []
        assert result["sources"] == []

    def test_retrieve_multiple_sources(self):
        from src.rag.retriever import retrieve_fincen_context
        from src.rag.vectorstore import reset_vectorstore

        reset_vectorstore()
        doc1 = self._make_mock_doc("Text from report 1", {
            "url": "https://example.com/1.pdf", "title": "Report 1",
            "topic": "Ransomware", "date": "2023", "chunk_index": 0, "total_chunks": 3,
        })
        doc2 = self._make_mock_doc("Text from report 2", {
            "url": "https://example.com/2.pdf", "title": "Report 2",
            "topic": "BEC", "date": "2024", "chunk_index": 0, "total_chunks": 5,
        })

        mock_store = MagicMock()
        mock_store.similarity_search_with_relevance_scores.return_value = [
            (doc1, 0.9), (doc2, 0.7),
        ]

        with patch("src.rag.retriever.get_vectorstore", return_value=mock_store):
            result = retrieve_fincen_context("mixed query")

        assert len(result["sources"]) == 2

    def test_retrieve_respects_top_k(self):
        from src.rag.retriever import retrieve_fincen_context
        from src.rag.vectorstore import reset_vectorstore

        reset_vectorstore()
        mock_store = MagicMock()
        mock_store.similarity_search_with_relevance_scores.return_value = []

        with patch("src.rag.retriever.get_vectorstore", return_value=mock_store):
            retrieve_fincen_context("test", top_k=3)
            mock_store.similarity_search_with_relevance_scores.assert_called_once_with(
                "test", k=3,
            )


# ═══════════════════════════════════════════════════════════════════
# TOOL TESTS
# ═══════════════════════════════════════════════════════════════════

class TestFinCENRetrievalTool:
    """Tests for src.tools.fincen_retrieval_tool."""

    def test_tool_returns_json(self):
        from src.tools.fincen_retrieval_tool import query_fincen_knowledge

        mock_result = {
            "query": "test",
            "results": [{"text": "chunk", "score": 0.9, "metadata": {}}],
            "sources": [],
        }

        with patch("src.tools.fincen_retrieval_tool.retrieve_fincen_context", return_value=mock_result):
            output = query_fincen_knowledge.invoke({"query": "test"})

        parsed = json.loads(output)
        assert parsed["query"] == "test"
        assert len(parsed["results"]) == 1

    def test_tool_handles_errors(self):
        from src.tools.fincen_retrieval_tool import query_fincen_knowledge

        with patch("src.tools.fincen_retrieval_tool.retrieve_fincen_context") as mock_ret:
            mock_ret.side_effect = Exception("Vector store error")
            output = query_fincen_knowledge.invoke({"query": "test"})

        parsed = json.loads(output)
        assert "error" in parsed
        assert "Vector store error" in parsed["error"]

    def test_tool_passes_top_k(self):
        from src.tools.fincen_retrieval_tool import query_fincen_knowledge

        with patch("src.tools.fincen_retrieval_tool.retrieve_fincen_context") as mock_ret:
            mock_ret.return_value = {"query": "test", "results": [], "sources": []}
            query_fincen_knowledge.invoke({"query": "test", "top_k": 10})
            mock_ret.assert_called_once_with(query="test", top_k=10)

    def test_build_fincen_retrieval(self):
        from src.tools.fincen_retrieval_tool import _build_fincen_retrieval

        with patch("src.tools.fincen_retrieval_tool.retrieve_fincen_context") as mock_ret:
            mock_ret.return_value = {"query": "q", "results": [], "sources": []}
            result = _build_fincen_retrieval("q", top_k=3)
            mock_ret.assert_called_once_with(query="q", top_k=3)
            assert result["query"] == "q"


# ═══════════════════════════════════════════════════════════════════
# SCHEMA TESTS
# ═══════════════════════════════════════════════════════════════════

class TestFinCENRAGSchemas:
    """Tests for src.schemas.fincen_rag."""

    def test_fincen_source_valid(self):
        from src.schemas.fincen_rag import FinCENSource

        source = FinCENSource(
            title="Test Report",
            topic="Ransomware",
            date="2023",
            url="https://example.com/test.pdf",
            relevance="Describes ransomware payment patterns",
        )
        assert source.title == "Test Report"

    def test_fincen_insight_valid(self):
        from src.schemas.fincen_rag import FinCENInsight, FinCENSource

        insight = FinCENInsight(
            heading="Ransomware uses crypto",
            content="FinCEN reports that 80% of ransomware payments use Bitcoin.",
            sources=[FinCENSource(
                title="Report", topic="Ransomware", date="2023",
                url="https://example.com/test.pdf",
                relevance="Primary source",
            )],
        )
        assert len(insight.sources) == 1

    def test_fincen_rag_result_valid(self):
        from src.schemas.fincen_rag import FinCENRAGResult, FinCENInsight, FinCENSource

        source = FinCENSource(
            title="Report", topic="Ransomware", date="2023",
            url="https://example.com/test.pdf", relevance="Main source",
        )
        result = FinCENRAGResult(
            query_summary="Ransomware payment patterns",
            insights=[FinCENInsight(
                heading="Crypto dominates",
                content="Bitcoin is the primary payment method.",
                sources=[source],
            )],
            typologies=["ransomware", "cryptocurrency laundering"],
            red_flags=["Unusual BTC transactions"],
            sources=[source],
            limitations="Only covers reports through 2023.",
        )
        assert result.query_summary == "Ransomware payment patterns"
        assert len(result.typologies) == 2

    def test_fincen_rag_result_defaults(self):
        from src.schemas.fincen_rag import FinCENRAGResult, FinCENSource

        result = FinCENRAGResult(
            query_summary="Test",
            insights=[],
            sources=[FinCENSource(
                title="R", topic="T", date="D", url="U", relevance="R",
            )],
            limitations="None",
        )
        assert result.typologies == []
        assert result.red_flags == []

    def test_fincen_rag_result_serializable(self):
        from src.schemas.fincen_rag import FinCENRAGResult, FinCENInsight, FinCENSource

        source = FinCENSource(
            title="R", topic="T", date="D", url="U", relevance="R",
        )
        result = FinCENRAGResult(
            query_summary="Test",
            insights=[FinCENInsight(
                heading="H", content="C", sources=[source],
            )],
            sources=[source],
            limitations="L",
        )
        d = result.model_dump()
        # Should be JSON serializable
        json_str = json.dumps(d)
        assert json.loads(json_str) == d

    def test_fincen_source_missing_required_field(self):
        from src.schemas.fincen_rag import FinCENSource

        with pytest.raises(Exception):
            FinCENSource(title="Report")  # Missing required fields

    def test_fincen_rag_result_missing_required(self):
        from src.schemas.fincen_rag import FinCENRAGResult

        with pytest.raises(Exception):
            FinCENRAGResult(query_summary="Test")  # Missing insights, sources, limitations


# ═══════════════════════════════════════════════════════════════════
# AGENT TESTS
# ═══════════════════════════════════════════════════════════════════

class TestFinCENRAGAgent:
    """Tests for src.agents.fincen_rag_agent."""

    def test_create_agent_requires_model(self):
        from src.agents.fincen_rag_agent import create_fincen_rag_agent

        with patch.dict("os.environ", {"LLM_MODEL": ""}, clear=False):
            with pytest.raises(ValueError, match="No model provided"):
                create_fincen_rag_agent()

    def test_create_agent_uses_env_var(self):
        from src.agents.fincen_rag_agent import create_fincen_rag_agent

        with patch.dict("os.environ", {"LLM_MODEL": "anthropic:claude-sonnet-4-5-20250929"}, clear=False):
            with patch("src.agents.fincen_rag_agent.create_agent") as mock_create:
                mock_create.return_value = MagicMock()
                create_fincen_rag_agent()
                mock_create.assert_called_once()
                call_kwargs = mock_create.call_args
                assert call_kwargs[1]["name"] == "fincen_rag_agent"

    def test_create_agent_accepts_model_string(self):
        from src.agents.fincen_rag_agent import create_fincen_rag_agent

        with patch("src.agents.fincen_rag_agent.create_agent") as mock_create:
            mock_create.return_value = MagicMock()
            create_fincen_rag_agent(model="openai:gpt-4o")
            call_kwargs = mock_create.call_args
            assert call_kwargs[1]["model"] == "openai:gpt-4o"

    def test_create_agent_has_retrieval_tool(self):
        from src.agents.fincen_rag_agent import create_fincen_rag_agent, _FINCEN_RAG_TOOLS

        assert len(_FINCEN_RAG_TOOLS) == 1
        assert _FINCEN_RAG_TOOLS[0].name == "query_fincen_knowledge"

    def test_create_agent_uses_correct_schema(self):
        from src.agents.fincen_rag_agent import create_fincen_rag_agent
        from src.schemas.fincen_rag import FinCENRAGResult

        with patch("src.agents.fincen_rag_agent.create_agent") as mock_create:
            mock_create.return_value = MagicMock()
            create_fincen_rag_agent(model="test:model")
            call_kwargs = mock_create.call_args
            assert call_kwargs[1]["response_format"] is FinCENRAGResult


# ═══════════════════════════════════════════════════════════════════
# PROMPT TESTS
# ═══════════════════════════════════════════════════════════════════

class TestFinCENRAGPrompt:
    """Tests for src.prompts.fincen_rag_prompt."""

    def test_prompt_exists(self):
        from src.prompts.fincen_rag_prompt import FINCEN_RAG_SYSTEM_PROMPT

        assert isinstance(FINCEN_RAG_SYSTEM_PROMPT, str)
        assert len(FINCEN_RAG_SYSTEM_PROMPT) > 100

    def test_prompt_mentions_retrieval(self):
        from src.prompts.fincen_rag_prompt import FINCEN_RAG_SYSTEM_PROMPT

        assert "retrieval" in FINCEN_RAG_SYSTEM_PROMPT.lower()

    def test_prompt_mentions_citations(self):
        from src.prompts.fincen_rag_prompt import FINCEN_RAG_SYSTEM_PROMPT

        assert "cite" in FINCEN_RAG_SYSTEM_PROMPT.lower() or "citation" in FINCEN_RAG_SYSTEM_PROMPT.lower()

    def test_prompt_forbids_case_analysis(self):
        from src.prompts.fincen_rag_prompt import FINCEN_RAG_SYSTEM_PROMPT

        lower = FINCEN_RAG_SYSTEM_PROMPT.lower()
        assert "do not analyze case data" in lower or "not analyze case" in lower

    def test_prompt_mentions_no_enforcement(self):
        from src.prompts.fincen_rag_prompt import FINCEN_RAG_SYSTEM_PROMPT

        lower = FINCEN_RAG_SYSTEM_PROMPT.lower()
        assert "enforcement" in lower


# ═══════════════════════════════════════════════════════════════════
# RAG EVALUATION QUESTIONS
# ═══════════════════════════════════════════════════════════════════

class TestRAGEvaluationSet:
    """Tests for the RAG evaluation question set fixture."""

    def test_questions_file_exists(self):
        assert RAG_QUESTIONS_PATH.exists()

    def test_questions_valid_json(self, rag_questions):
        assert "questions" in rag_questions
        assert len(rag_questions["questions"]) >= 10

    def test_questions_have_required_fields(self, rag_questions):
        for q in rag_questions["questions"]:
            assert "id" in q
            assert "question" in q
            assert "expected_topics" in q
            assert "difficulty" in q

    def test_questions_have_unique_ids(self, rag_questions):
        ids = [q["id"] for q in rag_questions["questions"]]
        assert len(ids) == len(set(ids))

    def test_questions_cover_difficulty_levels(self, rag_questions):
        difficulties = {q["difficulty"] for q in rag_questions["questions"]}
        assert "easy" in difficulties
        assert "medium" in difficulties
        assert "hard" in difficulties


# ═══════════════════════════════════════════════════════════════════
# WORKFLOW STATE INTEGRATION
# ═══════════════════════════════════════════════════════════════════

class TestWorkflowStateIntegration:
    """Tests that the workflow state includes RAG fields."""

    def test_state_has_fincen_context_field(self):
        from src.workflow.state import InvestigationState

        # TypedDict allows checking annotations
        annotations = InvestigationState.__annotations__
        assert "fincen_context" in annotations

    def test_state_has_fincen_sources_field(self):
        from src.workflow.state import InvestigationState

        annotations = InvestigationState.__annotations__
        assert "fincen_sources" in annotations

    def test_state_has_rag_used_field(self):
        from src.workflow.state import InvestigationState

        annotations = InvestigationState.__annotations__
        assert "rag_used" in annotations

    def test_state_fields_optional(self):
        """RAG fields should not break existing state creation."""
        from src.workflow.state import InvestigationState

        state: InvestigationState = {
            "account_id": "TEST",
            "status": "investigating",
        }
        assert state["account_id"] == "TEST"


# ═══════════════════════════════════════════════════════════════════
# MODULE INIT INTEGRATION
# ═══════════════════════════════════════════════════════════════════

class TestModuleExports:
    """Tests that __init__.py files export RAG components."""

    def test_schema_init_exports_fincen_rag_result(self):
        from src.schemas import FinCENRAGResult
        assert FinCENRAGResult is not None

    def test_agents_init_exports_fincen_rag_agent(self):
        from src.agents import create_fincen_rag_agent
        assert callable(create_fincen_rag_agent)

    def test_prompts_init_exports_fincen_rag_prompt(self):
        from src.prompts import FINCEN_RAG_SYSTEM_PROMPT
        assert isinstance(FINCEN_RAG_SYSTEM_PROMPT, str)
