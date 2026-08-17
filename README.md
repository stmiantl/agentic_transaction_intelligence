# Agentic Transaction Intelligence

### Agentic AML Transaction Monitoring & Investigation Platform

An end-to-end platform that combines machine learning risk scoring, model explainability (SHAP), multi-agent investigation workflows (LangGraph/LangChain), retrieval-augmented regulatory intelligence (FinCEN RAG), and conversational AI within a Streamlit dashboard.

> **Portfolio project** built on the [IBM Synthetic AML Dataset](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml). This is a demonstration of ML + agentic AI architecture, not a production AML system.

<!-- ![Application Screenshot](docs/images/dashboard.png) -->

---

## Overview

AML Transaction Intelligence demonstrates how traditional machine-learning transaction-monitoring models can be combined with agentic AI workflows to support risk prioritization, explainability, investigation, regulatory intelligence, and analyst interaction.

The platform intentionally separates **deterministic analytical operations** (ML scoring, SHAP, transaction lookups, dataset analytics) from **LLM-powered reasoning** (investigation narratives, regulatory synthesis, conversational Q&A), showing that not everything in an AI-powered system needs an LLM.

---

## Key Features

### Risk Intelligence
- Account-level AML risk scoring via HistGradientBoosting model
- Decision threshold calibrated at 95% recall (0.0723)
- SHAP-based feature attribution showing risk-increasing and risk-decreasing drivers
- Fully deterministic — no LLM calls required

<!-- ![Risk Intelligence](docs/images/risk-intelligence.png) -->

### Investigation Agent
- LangGraph-orchestrated multi-agent workflow
- Gathers model evidence and transaction context
- Investigation Agent drafts a structured report citing exact scores, amounts, and SHAP attributions
- Case Review Agent validates every claim against raw tool outputs
- At most one revision cycle before finalization

<!-- ![Investigation](docs/images/investigation.png) -->

### Data Insights
- Standardized AML transaction analytics dashboard
- Laundering rate analysis, transaction distributions, payment format breakdowns
- Currency patterns, bank-level risk, network corridor analysis
- All computations are deterministic Pandas operations — no LLM dependency

<!-- ![Data Insights](docs/images/data-insights.png) -->

### FinCEN Intelligence
- Automated scraping of FinCEN Financial Trend Analysis PDF reports
- Document processing, chunking, and embedding via OpenAI
- Persistent ChromaDB vector store with 7-day freshness rule
- RAG-powered trend analysis and typology briefings with source citations

<!-- ![FinCEN Intelligence](docs/images/fincen-intelligence.png) -->

### AML Chat
- Domain-restricted conversational assistant
- Three-stage routing: domain guard, keyword router, LLM router
- Routes queries to specialist agents (investigation, data analysis, FinCEN RAG)
- Multi-agent synthesis for complex questions spanning multiple domains

### Observability
- LangSmith integration for trace logging, tool-call inspection, and latency analysis
- Account IDs are hashed (SHA-256) in trace metadata for privacy
- Optional — the application works without LangSmith

---

## Architecture

```mermaid
flowchart TB
    subgraph UI["Streamlit Application"]
        direction LR
        U1["Risk<br/>Intelligence"]
        U2["Investigation"]
        U3["Data<br/>Insights"]
        U4["View Data"]
        U5["FinCEN<br/>Intelligence"]
        U6["Chat"]
    end

    SVC["Application Service"]
    UI --> SVC

    U6 --> ROUTER["Chat Router<br/><i>Guard - Keyword - LLM</i>"]

    SVC --> RISK["Risk Scorer<br/>+ SHAP"]
    SVC --> LG
    SVC --> ANALYTICS["Analytics<br/>Pipeline"]
    U4 --> DS
    SVC --> FINAG["FinCEN RAG<br/>Agent"]
    ROUTER --> AGENTS & LG & RISK

    subgraph LG["Investigation — LangGraph"]
        G["Gather<br/>Evidence"] --> IA["Investigation<br/>Agent"]
        IA --> RA["Review<br/>Agent"]
        RA -->|"approved"| F["Finalize"]
        RA -->|"revision"| RV["Revise"] --> RA
    end

    subgraph AGENTS["Specialist Agents"]
        DA["Data Analysis"]
        FA["FinCEN RAG"]
    end

    RISK --> ML
    LG --> ML & DS
    ANALYTICS --> DS
    FINAG --> CHROMA

    subgraph ML["ML Core"]
        MODEL["AML Model"]
        SHAP["SHAP Explainer"]
        SCORES[("Scores")]
    end

    AGENTS --> DS & CHROMA

    subgraph RAG["FinCEN RAG"]
        INGEST["Scrape - Chunk - Embed"]
        CHROMA[("ChromaDB")]
    end

    INGEST --> CHROMA
    ML --> DS[("IBM AML Dataset")]

    LG & AGENTS & ROUTER --> LLM["LLM Provider"]
    INGEST --> OAI["OpenAI Embeddings"]
    FINCEN_WEB["FinCEN Website"] --> INGEST

    SVC -.->|"traces"| LS["LangSmith<br/><i>optional</i>"]

    classDef uiS fill:#DBEAFE,stroke:#2563EB,color:#1E3A5F
    classDef svcS fill:#E0F2FE,stroke:#0284C7,color:#0C4A6E
    classDef agS fill:#CCFBF1,stroke:#0D9488,color:#134E4A
    classDef mlS fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
    classDef dtS fill:#F3F4F6,stroke:#6B7280,color:#1F2937
    classDef exS fill:#FEF3C7,stroke:#D97706,color:#78350F
    classDef detS fill:#F0FDF4,stroke:#16A34A,color:#14532D

    class U1,U2,U3,U4,U5,U6 uiS
    class SVC svcS
    class G,IA,RA,RV,F,DA,FA,FINAG agS
    class RISK,ANALYTICS detS
    class ROUTER exS
    class MODEL,SHAP,SCORES mlS
    class INGEST agS
    class DS,CHROMA dtS
    class LLM,OAI,FINCEN_WEB,LS exS
```

| Color | Component Type |
|-------|---------------|
| Blue | Streamlit UI |
| Teal | Agents / Orchestration |
| Green | Deterministic Pipelines (no LLM) |
| Purple | ML Core |
| Gray | Data Stores |
| Amber | External Services |

### Investigation Workflow

```mermaid
graph TD
    START([Start]) --> GE[Gather Evidence<br/><i>concurrent, no LLM</i>]
    GE -->|evidence collected| INV[Investigation Agent<br/><i>drafts structured report</i>]
    GE -->|tools failed| FW[Finalize with Warnings]
    INV --> REV[Case Review Agent<br/><i>validates against raw data</i>]
    REV -->|approved| FIN[Finalize Report]
    REV -->|revision needed<br/>budget remains| REVISE[Revise<br/><i>reuses cached evidence</i>]
    REV -->|max revisions reached| FW
    REVISE --> REV
    FIN --> END([End])
    FW --> END

    classDef default fill:#f2f0ff,line-height:1.2
    classDef first fill-opacity:0
    classDef last fill:#bfb6fc
```

The revise-review loop runs at most **1 time** (configurable). Evidence gathered in the first step is cached and reused during revision — no redundant tool calls.

### FinCEN RAG Pipeline

```mermaid
flowchart LR
    subgraph Ingestion["Offline Ingestion"]
        S["FinCEN<br/>Website"] --> SC["Scraper"]
        SC --> LD["PDF Loader"]
        LD --> CH["Chunker"]
        CH --> EM["Embeddings"]
        EM --> VS[("ChromaDB")]
    end

    subgraph Retrieval["Online Retrieval"]
        Q["User Query"] --> AG["RAG Agent"]
        AG --> RT["Retriever"]
        RT --> VS
        RT --> RES["Cited Results"]
    end
```

```mermaid
flowchart TD
    A["App Startup"] --> B{"Existing<br/>vector store?"}
    B -->|No| D["Run full ingestion"]
    B -->|Yes| C{"Fresh<br/>< 7 days?"}
    C -->|Yes| E["Load cached store<br/><i>zero API calls</i>"]
    C -->|No| D
    D -->|Success| E
    D -->|Failure| F["Fall back to<br/>existing data"]
```

---

## How It Works

A typical investigation follows this path:

1. **User selects an account** via the dashboard or chat interface.
2. **ML model scores the account** — HistGradientBoosting produces a fraud probability for each transaction.
3. **SHAP explains the score** — TreeExplainer identifies which features (round amounts, currency mismatches, velocity, etc.) increased or decreased the risk.
4. **Transaction tools gather context** — recent transactions, behavioral flags, counterparty patterns.
5. **FinCEN RAG retrieves regulatory intelligence** — relevant typologies and red flags from indexed FinCEN reports.
6. **Investigation Agent writes a draft** — structured narrative citing exact scores, amounts, and SHAP attributions.
7. **Case Review Agent validates it** — compares every claim against the raw tool outputs.
8. **At most one revision occurs** — if the reviewer finds issues, the investigator corrects them using the reviewer's feedback.
9. **Final report is displayed** — risk assessment, evidence citations, and review status.

---

## Machine Learning Model

| Property | Value |
|----------|-------|
| Algorithm | HistGradientBoosting (scikit-learn) |
| Features | 45 (transaction-level + account-level aggregates) |
| Training rows | 4,062,676 |
| Test rows | 1,015,669 |
| Test ROC AUC | 0.9758 |
| Test PR AUC | 0.3490 |
| Decision threshold | 0.0723 (calibrated at 95% recall) |
| Review volume | 12.9% of transactions flagged at 95% capture |

Key design decisions:
- **Time-based train/test split** prevents look-ahead bias
- **Account-level features use `shift(1).expanding()`** — no same-row leakage
- **Grouped cross-validation** by account — no account in both train and validation folds
- **Threshold calibrated for 95% recall** — accepts ~13% review volume to catch 95% of suspicious transactions

SHAP (TreeExplainer) provides per-transaction feature attribution, enabling investigators to understand *why* an account was flagged rather than just receiving a score.

See [docs/model.md](docs/model.md) for detailed model documentation.

---

## Agent Architecture

The system separates deterministic operations from LLM reasoning:

| Component | Type | LLM Required | Purpose |
|-----------|------|:------------:|---------|
| Risk Scorer | Deterministic tool | No | ML inference + pre-computed score lookup |
| SHAP Explainer | Deterministic tool | No | Per-transaction feature attribution |
| Transaction Retrieval | Deterministic tool | No | Account transaction history + behavioral flags |
| Dataset Analytics | Deterministic pipeline | No | Standardized AML analytics (7 sections) |
| FinCEN Retrieval | RAG tool | No | Similarity search against indexed documents |
| Investigation Agent | LLM agent | Yes | Structured investigation narrative |
| Case Review Agent | LLM agent | Yes | Quality validation against raw evidence |
| Data Analysis Agent | LLM agent | Yes | Autonomous dataset exploration |
| FinCEN RAG Agent | LLM agent | Yes | Regulatory intelligence synthesis |
| Chat Router | LLM (fallback) | Sometimes | Routes queries to specialist agents |

All agents use **structured output** via Pydantic schemas — every agent returns a typed, validated response rather than free-form text.

---

## Technology Stack

| Layer | Technology |
|-------|-----------|
| Frontend | Streamlit |
| Agent Orchestration | LangGraph |
| LLM Framework | LangChain |
| LLM Providers | Anthropic (Claude) / OpenAI (GPT) |
| Observability | LangSmith |
| ML Model | scikit-learn (HistGradientBoosting) |
| Explainability | SHAP (TreeExplainer) |
| Data Processing | Pandas, NumPy |
| RAG Embeddings | OpenAI (text-embedding-3-small) |
| Vector Store | ChromaDB |
| Document Processing | BeautifulSoup, pypdf |
| Validation | Pydantic |

---

## Project Structure

```
agentic_transaction_intelligence/
|
|-- README.md                  This file
|-- LICENSE                    MIT License
|-- .gitignore                 Excludes secrets, data, caches
|-- .env.example               Environment variable template
|-- pyproject.toml             Dependencies and project config
|
|-- src/
|   |-- models/                Model loading, inference, SHAP
|   |-- transactions/          Transaction repository, service, summaries
|   |-- tools/                 LangChain @tool wrappers
|   |-- schemas/               Pydantic models for structured outputs
|   |-- prompts/               System prompts for all agents
|   |-- agents/                Agent factory functions (4 agents)
|   |-- workflow/              LangGraph state, nodes, routing, graph
|   |-- rag/                   FinCEN RAG pipeline (7 modules)
|   |-- analytics/             Deterministic dataset intelligence
|   |-- observability/         LangSmith tracing utilities
|
|-- frontend/
|   |-- app.py                 Main Streamlit application
|   |-- services/              Application service layer
|   |-- components/            UI components (views, chat, sidebar)
|   |-- styles/                Theme and styling
|
|-- scripts/
|   |-- run_investigation.py       CLI: investigate an account
|   |-- run_data_analysis.py       CLI: dataset analysis
|   |-- sync_fincen_knowledge.py   CLI: build/refresh FinCEN index
|   |-- run_fincen_rag.py          CLI: query FinCEN knowledge base
|
|-- notebooks/                 ML pipeline (EDA, features, modeling, inference)
|-- models/                    Trained model artifacts and metadata
|-- tests/                     Deterministic pytest suite (no API keys needed)
|-- docs/                      Architecture, model, and RAG documentation
|-- data/                      Dataset directory (see data/README.md)
```

---

## Installation

### Prerequisites

- Python 3.11+
- An API key from [Anthropic](https://console.anthropic.com/settings/keys) or [OpenAI](https://platform.openai.com/api-keys)
- OpenAI API key is also required for RAG embeddings (regardless of LLM provider)

### Setup

```bash
git clone https://github.com/stmiantl/agentic_transaction_intelligence.git
cd agentic_transaction_intelligence

python -m venv .venv
```

Activate the virtual environment:

```bash
# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -e ".[dev]"
```

Or using pip directly:

```bash
pip install -r requirements.txt
```

---

## Configuration

Copy the environment template and fill in your API keys:

```bash
cp .env.example .env
```

Required variables:

```env
LLM_MODEL=anthropic:claude-sonnet-4-5-20250929   # or openai:gpt-4o
OPENAI_API_KEY=your_key_here                       # required for RAG embeddings
ANTHROPIC_API_KEY=your_key_here                    # if using Anthropic as LLM
```

Optional (LangSmith observability):

```env
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_key_here
LANGSMITH_PROJECT=your_project_name
```

See [.env.example](.env.example) for the full list of configuration options.

---

## Data Setup

1. Download the [IBM AML Dataset](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml) from Kaggle.
2. Place `HI-Small_Trans.csv` in `data/raw/`.
3. Run the notebooks in order to generate features and train the model:

```bash
# Run notebooks 1-3 sequentially
jupyter notebook notebooks/
```

See [data/README.md](data/README.md) for details.

---

## Running the Application

### Streamlit Dashboard

```bash
streamlit run frontend/app.py
```

Opens at `http://localhost:8501`.

### CLI Scripts

```bash
# Investigate a specific account
python scripts/run_investigation.py --account-id ACCOUNT_ID

# Run dataset analysis
python scripts/run_data_analysis.py --question "What features distinguish fraud?"

# Build/refresh FinCEN knowledge base
python scripts/sync_fincen_knowledge.py

# Query FinCEN intelligence
python scripts/run_fincen_rag.py --query "ransomware payment patterns"
```

---

## Testing

The test suite is fully deterministic — it uses mocks and stubs, so **no API keys or LLM calls are needed**.

```bash
pytest
```

264 tests across 8 test files covering model tools, transaction tools, investigation/review schemas, workflow routing, data analysis tools, FinCEN RAG pipeline, frontend services, and observability.

---

## Background Processing

Long-running operations (investigations, chat queries, FinCEN refresh) run in background threads. Users can navigate between workspaces while tasks complete. The UI polls for completion and updates results automatically.

---

## Security

- API credentials are supplied exclusively through environment variables.
- `.env` is excluded from version control via `.gitignore`.
- Account IDs are hashed in observability traces for privacy.
- Never commit credentials to source control.
- For deployment, store credentials in the hosting platform's secret manager.

---

## Disclaimer

This project is an **educational and portfolio demonstration** built using a public synthetic AML dataset (IBM Transactions for Anti Money Laundering). It is **not intended** for:

- Production transaction monitoring
- Regulatory decision-making
- Automated SAR (Suspicious Activity Report) filing
- Compliance obligations

Generated investigation narratives are AI-produced and would require human review in any real-world context. The ML model is trained on synthetic data and has not undergone the validation required for production AML systems.

---

## Future Improvements

- Authentication and user-level authorization
- Persistent production task queue (replacing in-process threads)
- Production database for investigation records
- Systematic evaluation of agent output quality
- CI/CD pipeline with automated testing
- Containerized deployment (Docker)
- Scalable API layer (FastAPI) separating backend from frontend
- Real-time transaction stream processing
- Multi-model ensemble for improved detection

---

## Documentation

- [Architecture](docs/architecture.md) — detailed system architecture and component mapping
- [Model Documentation](docs/model.md) — ML pipeline, features, evaluation, and SHAP
- [FinCEN RAG Pipeline](docs/rag.md) — ingestion, retrieval, caching, and freshness logic
- [Data Setup](data/README.md) — dataset source, download instructions, directory structure

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

The IBM AML dataset is subject to its own license terms on Kaggle.
