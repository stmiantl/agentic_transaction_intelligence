# FinCEN RAG Pipeline

**Retrieval-Augmented Generation for Regulatory Intelligence**

The FinCEN RAG pipeline scrapes, processes, and indexes [FinCEN Financial Trend Analysis](https://www.fincen.gov/resources/financial-trend-analyses) reports, then serves them as regulatory context during AML investigations. It is consumed by the FinCEN RAG Agent, the investigation workflow, and the chat interface.

---

## Pipeline Architecture

```mermaid
flowchart LR
    A["FinCEN Website<br/>(Listing Page)"] -->|HTTP GET| B["Scraper<br/>(BeautifulSoup)"]
    B -->|Report URLs| C["PDF Loader<br/>(pypdf)"]
    C -->|Extracted Text<br/>+ SHA-256 Hash| D["Chunker<br/>(RecursiveCharacterTextSplitter)"]
    D -->|Chunks + Metadata| E["Embeddings<br/>(OpenAI text-embedding-3-small)"]
    E -->|Vectors| F["ChromaDB<br/>(Persistent Local Store)"]
    F -->|Similarity Search| G["Retriever<br/>(Top-K with Source Dedup)"]
```

---

## Ingestion Process

The ingestion pipeline runs as a single orchestrated sequence through `ingest_fincen_reports()`.

### 1. Scraper (`src/rag/scraper.py`)

Parses the FinCEN Financial Trend Analyses listing page and extracts report metadata.

- Discovers PDF URLs linked directly from the listing page (depth-1 only -- no recursive site crawl)
- Extracts structured metadata per report: **title**, **URL**, **topic** (from section headings), and **date** (from parenthesized date strings)
- Skips Spanish-language translations via heuristic detection (title keywords, URL patterns)
- Deduplicates URLs within a single scrape pass
- Returns a list of `ReportMetadata` dataclass instances

### 2. PDF Loader (`src/rag/loader.py`)

Downloads each PDF and extracts its text content.

- Fetches PDFs via HTTP with a configurable timeout (15s connect, 60s read)
- Computes a **SHA-256 hash** of the raw PDF bytes for change detection
- Extracts text page-by-page using `pypdf.PdfReader`
- Concatenates page texts with double-newline separators
- Logs a warning for PDFs that yield no extractable text
- Also provides `load_pdf_from_bytes()` for testing or pre-downloaded content

### 3. Chunker (`src/rag/chunker.py`)

Splits extracted text into overlapping chunks suitable for embedding.

- Uses LangChain's `RecursiveCharacterTextSplitter` with separators tuned for regulatory prose: `["\n\n", "\n", ". ", " ", ""]`
- Default chunk size: **1,200 characters** with **200-character overlap**
- Preserves full metadata on every chunk: `url`, `title`, `topic`, `date`, `content_hash`, `chunk_index`, `total_chunks`, `page_count`
- Skips documents with empty text

### 4. Embeddings (`src/rag/embeddings.py`)

Wraps OpenAI embeddings as a cached singleton.

- Default model: `text-embedding-3-small`
- Configurable via the `EMBEDDING_MODEL` environment variable
- Requires `OPENAI_API_KEY` to be set (raises `ValueError` if missing)
- Instance is cached globally -- initialized once per process

### 5. Vector Store (`src/rag/vectorstore.py`)

Manages persistent ChromaDB storage and the content hash registry.

- Collection name: `fincen_reports`
- Default persist directory: `data/vectorstore/fincen/` (relative to project root)
- Cached singleton -- one Chroma instance per process
- Stores and loads the **hash registry** (`ingested_hashes.json`) mapping URL to SHA-256 hash
- Stores and loads **sync metadata** (`sync_metadata.json`) with the last successful sync timestamp
- When re-ingesting a changed document, old chunks for that URL are deleted before new chunks are added

---

## Incremental Updates

The pipeline avoids redundant work by tracking content hashes.

1. On each ingestion run, the hash registry (`ingested_hashes.json`) is loaded from the vector store directory
2. Each downloaded PDF's SHA-256 hash is compared against the registry entry for its URL
3. If the hash matches, the document is **skipped** (no chunking, no embedding, no API calls)
4. If the hash differs (or the URL is new), old chunks are removed and the document is re-processed
5. The `--force` flag bypasses hash comparison and re-ingests everything
6. The registry is saved after every run, even if no new documents were ingested

The `IngestResult` dataclass reports: `total_discovered`, `skipped_unchanged`, `newly_ingested`, `failed`, `total_chunks`, and any `errors`.

---

## Freshness and Caching

```mermaid
flowchart TD
    A["App Startup"] --> B{"sync_metadata.json<br/>exists?"}
    B -->|No| D["Run Ingestion Pipeline"]
    B -->|Yes| C{"Last sync<br/>< 7 days ago?"}
    C -->|Yes| E["Load Existing Vectorstore<br/>(Zero API Calls)"]
    C -->|No| D
    D --> F{"Ingestion<br/>Succeeded?"}
    F -->|Yes| G["Update sync_metadata.json<br/>with UTC Timestamp"]
    F -->|No| H["Fall Back to<br/>Existing Data"]
    G --> E
    H --> E
```

- `sync_metadata.json` persists the ISO-format UTC timestamp of the last successful sync
- The frontend's `ensure_fincen_fresh()` checks this timestamp against a **7-day threshold**
- If the knowledge base is fresh, the existing ChromaDB collection is loaded with zero network or API calls
- If stale or missing, the ingestion pipeline runs automatically
- On ingestion failure (network error, API error), the system falls back to whatever data already exists

---

## Retrieval

The retriever (`src/rag/retriever.py`) wraps ChromaDB similarity search with result formatting for LLM consumption.

- Accepts a **natural-language query** and a configurable `top_k` parameter (default: 5)
- Calls `similarity_search_with_relevance_scores()` on the Chroma collection
- Each result includes the chunk text, a relevance score (float, rounded to 4 decimal places), and metadata (title, topic, date, URL, chunk position)
- **Source deduplication**: multiple chunks from the same PDF are consolidated into a single source entry
- Returns a structured dict with three keys:
  - `query` -- the original search query
  - `results` -- ranked list of chunk dicts with `text`, `score`, and `metadata`
  - `sources` -- deduplicated list of source documents cited (title, topic, date, URL)

---

## How It Is Consumed

| Consumer | Entry Point | Purpose |
|---|---|---|
| **Investigation Workflow** | `gather_evidence` node calls the FinCEN retrieval tool | Provides regulatory context for account-level AML investigations |
| **FinCEN Intelligence Tab** | Frontend action button triggers `AMLApplicationService` | Delivers trend analysis briefings and typology summaries |
| **Chat Interface** | LLM-based router selects the FinCEN RAG agent | Answers free-form questions about AML regulations and FinCEN guidance |

All three paths ultimately call `retrieve_fincen_context()` through the `@tool query_fincen_knowledge` wrapper.

---

## Configuration

| Setting | Source | Default |
|---|---|---|
| `OPENAI_API_KEY` | Environment variable | *(required)* |
| `EMBEDDING_MODEL` | Environment variable | `text-embedding-3-small` |
| Vector store directory | `data/vectorstore/fincen/` | Relative to project root (gitignored) |
| Chunk size | `chunker.py` constant | 1,200 characters |
| Chunk overlap | `chunker.py` constant | 200 characters |
| Retrieval top-K | `retriever.py` constant | 5 |
| Freshness threshold | Frontend service | 7 days |
| PDF download timeout | `loader.py` constant | 15s connect / 60s read |
| Listing page timeout | `ingest.py` constant | 30s |

---

## CLI Usage

```bash
# Sync the knowledge base (requires OPENAI_API_KEY)
python scripts/sync_fincen_knowledge.py

# Force re-ingest all documents
python scripts/sync_fincen_knowledge.py --force

# Check sync status without making any API calls
python scripts/sync_fincen_knowledge.py --status

# Query the knowledge base
python scripts/run_fincen_rag.py --query "ransomware payment patterns"
python scripts/run_fincen_rag.py --query "BEC red flags" --save-json report.json
```

---

## Source Mapping

| Module | File | Responsibility |
|---|---|---|
| Scraper | `src/rag/scraper.py` | Discover PDF report URLs from the FinCEN listing page |
| Loader | `src/rag/loader.py` | Download PDFs, extract text, compute content hashes |
| Chunker | `src/rag/chunker.py` | Split documents into overlapping chunks with metadata |
| Embeddings | `src/rag/embeddings.py` | Cached OpenAI embeddings singleton |
| Vector Store | `src/rag/vectorstore.py` | ChromaDB persistence, hash registry, sync metadata |
| Ingest | `src/rag/ingest.py` | Orchestrate the full scrape-to-store pipeline |
| Retriever | `src/rag/retriever.py` | Similarity search with source deduplication |
