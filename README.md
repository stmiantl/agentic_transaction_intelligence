# Agentic Transaction Monitoring

### Agentic AML Transaction Monitoring & Investigation Platform

An end-to-end platform combining machine learning risk scoring, model explainability (SHAP), multi-agent investigation workflows (LangGraph/LangChain), retrieval-augmented regulatory intelligence (FinCEN RAG), and conversational AI within a Streamlit dashboard.

> **Portfolio project** built on the [IBM Synthetic AML Dataset](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml). This is a demonstration of ML + agentic AI architecture, not a production AML system.

![Application Screenshot](docs/images/app-overview.jpg)

---

## Why This Project

Production AML systems face two problems: generating too many false alerts (wasting analyst time) and providing scores without explanation (making triage difficult). This project demonstrates an architecture that addresses both:

1. **Calibrated risk scoring** -- a model threshold tuned for 95% recall captures nearly all suspicious transactions while flagging only ~13% for review, rather than defaulting to 50/50 precision-recall trade-offs.
2. **Explainable decisions** -- SHAP attribution shows *why* each score was assigned, not just *what* it is.
3. **Agentic investigation** -- instead of handing an analyst a score and a spreadsheet, the system synthesizes model output, transaction history, and regulatory intelligence into a structured investigation report, then validates it through a review agent.
4. **Domain-controlled interaction** -- the chat interface answers AML and model questions while refusing unrelated queries, demonstrating how conversational AI can be scoped for a professional domain.

---

## What the System Does

| Capability | How It Works | LLM Required |
|-----------|-------------|:------------:|
| **Risk Intelligence** | ML model scores accounts, SHAP explains the score | No |
| **Agentic Investigation** | LangGraph orchestrates investigation + review agents | Yes |
| **Dataset Intelligence** | Deterministic Pandas analytics across the AML dataset | No |
| **FinCEN Intelligence** | RAG pipeline retrieves and synthesizes regulatory reports | Yes |
| **AML Chat** | Domain-restricted conversational interface with agent routing | Yes |
| **Domain Guardrails** | Off-topic questions are rejected before reaching any agent | No |

---

## Application Walkthrough

### 1. Dataset Intelligence

Standardized AML analytics computed entirely with Pandas -- no LLM dependency. The dashboard presents KPI metrics (5.1M transactions, 5,177 laundering cases, 0.102% laundering rate, $22.9T total value), transaction volume trends over time, and a laundering rate summary.

![Dataset Intelligence - Overview](docs/images/dataset-overview.jpg)

Scrolling reveals laundering rate breakdowns by payment format (ACH dominates at 0.75%), transaction amount distributions comparing normal vs. laundering activity on a log scale, top currencies by volume with overlaid laundering rates, and the highest-risk banks ranked by laundering percentage.

![Dataset Intelligence - Charts](docs/images/dataset-charts.jpg)

The bottom section maps the top 10 high-risk bank-to-bank transaction corridors, displays network metrics (497K senders, 420.6K receivers, 4,501 corridors with laundering), and summarizes key AML insights -- all deterministic, no LLM required.

![Dataset Intelligence - Corridors & Insights](docs/images/dataset-corridors.jpg)

### 2. View Data

A searchable, filterable transaction browser across the full 5M-record dataset. Supports filtering by exact account ID, laundering label, and payment format, with paginated navigation.

![View Data](docs/images/view-data.jpg)

### 3. Risk Intelligence

Account-level risk scoring via HistGradientBoosting model with SHAP-based feature attribution. Entering an account ID triggers model loading and SHAP explanation generation.

![Risk Intelligence - Loading](docs/images/risk-loading.jpg)

Results display the risk score, risk level (HIGH/LOW), score source, and transaction count, followed by SHAP risk drivers split into risk-increasing (red) and risk-decreasing (green) factors. Model performance metrics show the calibrated decision threshold (0.0723) and the 95% suspicious capture rate at 12.9% review volume.

![Risk Intelligence - Results](docs/images/risk-results.jpg)

### 4. Agentic Investigation

LangGraph-orchestrated multi-agent workflow that synthesizes ML scores, transaction evidence, and regulatory intelligence into a structured investigation report. The overview shows risk KPIs, an executive summary, model assessment, and SHAP risk drivers alongside the investigation findings and review assessment sections.

![Investigation - Overview](docs/images/investigation-overview.jpg)

Scrolling reveals transaction observations, relevant AML typologies identified by the agent, recommended next steps for analysts, and the full investigation narrative. A Case Review Agent validates every claim against raw tool outputs, with at most one revision cycle.

![Investigation - Report](docs/images/investigation-report.jpg)

### 5. FinCEN Intelligence

RAG-powered regulatory intelligence from FinCEN Financial Trend Analysis reports. The pipeline scrapes, chunks, embeds, and retrieves report content into a vector database (17 documents indexed). The intelligence briefing surfaces trend insights on ransomware, human smuggling, and fraud typologies -- each with source citations linking back to the original FinCEN publications.

![FinCEN Intelligence](docs/images/fincen-intelligence.jpg)

### 6. AML Chat

Domain-restricted conversational assistant with multi-agent routing. The chat panel is available on every workspace view. Here a user asks about a SHAP risk driver (`ohe_Payment_Format_ACH`) and receives a contextual explanation of what the feature means and why it contributes to risk.

![Chat - Model Question](docs/images/chat-response.jpg)

### 7. Domain Guardrails

Requests outside the AML domain are rejected before reaching any agent or LLM. The chat system uses a three-stage routing architecture: domain guard, keyword router, and LLM router fallback. In this example, a request for personal information (social security numbers) is refused with an explanation of the system's scope.

![Chat - Domain Guardrail](docs/images/chat-guardrail.jpg)

For a complete feature walkthrough, see [Application Demo](docs/demo.md).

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

See [Architecture Documentation](docs/architecture.md) for detailed component descriptions and source mapping.

---

## Machine Learning Pipeline

### Pipeline Overview

```mermaid
flowchart LR
    A["IBM AML<br/>Kaggle Dataset"] --> B["Preprocessing<br/>& EDA"]
    B --> C["Feature<br/>Engineering"]
    C --> D["Model Training<br/>& Evaluation"]
    D --> E["Saved Model<br/>Artifacts"]
    E --> F["Risk Score<br/>Inference"]
    E --> G["SHAP<br/>Explainability"]
    F --> H["Risk<br/>Intelligence"]
    G --> H
    H --> I["Investigation<br/>Agent"]
```

### Dataset

| Property | Value |
|----------|-------|
| **Name** | IBM Transactions for Anti Money Laundering |
| **Source** | [Kaggle](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml) |
| **File** | `HI-Small_Trans.csv` |
| **Records** | ~5.1 million transactions |
| **Type** | Synthetic (generated by IBM) |

See [data/README.md](data/README.md) for download and setup instructions.

### Notebooks

| Stage | Notebook | Purpose | Output |
|-------|----------|---------|--------|
| EDA | `1_eda_hi_small_trans.ipynb` | Explores raw CSV, renames duplicate columns, statistical profiling | `data/interim/hi_small_trans_interim.parquet` |
| Features | `2_feature_engineering_hi_small_trans.ipynb` | 45 features: transaction-level, account aggregates (`shift(1).expanding()`), payment format shares, behavioral ratios. Time-based 80/20 split. OHE fit on train only | `data/processed/` (train + test parquet) |
| Modeling | `3_modeling_hi_small_trans.ipynb` | Compares RF, XGBoost, HistGradientBoosting via `StratifiedGroupKFold`. Calibrates decision threshold at 95% recall | `models/` (model, metadata, predictions) |
| Inference | `4_inference_hi_small_trans.ipynb` | Scores new transactions using saved model artifacts | Ranked alert list |
| SHAP | `5_shap_plots_hi_small_trans.ipynb` | Global and local SHAP visualizations for model interpretability | SHAP plots |

### Key Design Decisions

- **Time-based train/test split** prevents look-ahead bias (first 80% train, last 20% test)
- **Account-level features use `shift(1).expanding()`** -- no same-row leakage
- **Grouped cross-validation** by `From_Account` -- no account in both train and validation folds
- **All models handle NaN natively** -- no imputation step
- **One-hot encoding fit on training data only** -- prevents information leakage through category distributions

---

## Model Performance

Final model performance on the **held-out, time-based test set** (1,015,669 transactions):

| Metric | Value |
|--------|-------|
| Model | HistGradientBoosting (scikit-learn, `n_estimators=300`) |
| Features | 45 (transaction-level + account-level aggregates) |
| Training rows | 4,062,676 |
| Test rows | 1,015,669 |
| ROC AUC | 0.9758 |
| PR AUC | 0.3490 |
| Decision threshold | 0.0723 (calibrated at 95% recall) |

### Operational Performance: Review Volume at 95% Recall

Rather than evaluating the model only through generic classification metrics, the project measures how much investigative workload is required to capture 95% of known laundering activity. This translates model ranking performance into an operational transaction-monitoring metric.

| Metric | Value |
|--------|-------|
| **Recall target** | 95% |
| **Suspicious transactions captured** | 1,709 of 1,798 |
| **Actual recall achieved** | 95.05% |
| **Transactions requiring review** | 131,474 |
| **Total evaluation transactions** | 1,015,669 |
| **Review volume** | 12.94% |

At the calibrated threshold of 0.0723, analysts would review approximately **1 in 8 transactions** to capture 95% of suspicious activity -- compared to RandomForest which would require reviewing ~73% of all transactions for the same recall.

> The synthetic dataset's result demonstrates the methodology. A production system would require recalibration on real institutional data and regulatory validation.

### Model Selection

Three models were compared using 3-fold `StratifiedGroupKFold` cross-validation:

| Model | Avg ROC AUC | Avg Review Volume at 95% Recall |
|-------|-------------|--------------------------------|
| **HistGradientBoosting** | **0.9680** | **13.48%** |
| XGBoost | 0.9411 | 29.51% |
| RandomForest | 0.8881 | 73.19% |

HistGradientBoosting was selected for highest discrimination and lowest review volume.

See [Model Documentation](docs/model.md) for the complete feature list, per-fold CV results, threshold calibration, and SHAP methodology.

---

## Agent Architecture

The system intentionally separates **deterministic operations** from **LLM-powered reasoning**:

**Deterministic Tools** (no LLM required):

| Tool | Purpose |
|------|---------|
| Risk Scorer | ML inference + pre-computed score lookup |
| SHAP Explainer | Per-transaction feature attribution via `TreeExplainer` |
| Transaction Retrieval | Account transaction history + behavioral flags |
| Dataset Analytics | 7-section standardized AML analytics pipeline |
| FinCEN Retrieval | Similarity search against indexed FinCEN documents |

**LLM Agents** (structured output via Pydantic schemas):

| Agent | Tools | Output Schema | Purpose |
|-------|-------|--------------|---------|
| Investigation Agent | Model Analysis, Transactions | `InvestigationReport` | Draft investigative narrative grounded in evidence |
| Case Review Agent | None | `CaseReviewReport` | Validate draft against raw tool outputs |
| Data Analysis Agent | 7 analysis tools | `DataAnalysisResult` | Autonomous dataset exploration |
| FinCEN RAG Agent | FinCEN Retrieval | `FinCENRAGResult` | Regulatory intelligence synthesis |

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

The revise-review loop runs at most **1 time** (configurable). Evidence gathered in the first step is cached and reused during revision.

---

## FinCEN RAG Pipeline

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

- **Incremental updates** via SHA-256 content hashing -- unchanged documents are skipped
- **7-day freshness rule** auto-refreshes stale data; falls back to existing data on failure
- **Source deduplication** consolidates multiple chunks from the same PDF
- **Offline ingestion / online retrieval** separation

See [FinCEN RAG Documentation](docs/rag.md) for the full pipeline specification.

---

## Observability

Optional LangSmith integration provides trace-level observability for:

- LLM calls (prompts, responses, latency)
- Agent execution traces
- Tool call inputs/outputs
- Investigation workflow state transitions

Account IDs are hashed (SHA-256) in trace metadata for privacy. The application works without LangSmith -- set `LANGSMITH_TRACING=true` and provide a `LANGSMITH_API_KEY` to enable.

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
agentic_transaction_monitoring/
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
|-- notebooks/                 ML pipeline (EDA, features, modeling, inference, SHAP)
|-- models/                    Trained model artifacts and metadata
|-- tests/                     Deterministic pytest suite (no API keys needed)
|-- docs/                      Architecture, model, RAG, and demo documentation
|-- data/                      Dataset directory (see data/README.md)
```

---

## Reproducing the ML Pipeline

```
1. Download HI-Small_Trans.csv from Kaggle
   https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml

2. Place in data/raw/HI-Small_Trans.csv

3. Run notebook 1 (EDA + cleaning)
   notebooks/1_eda_hi_small_trans.ipynb
   --> produces data/interim/hi_small_trans_interim.parquet

4. Run notebook 2 (feature engineering)
   notebooks/2_feature_engineering_hi_small_trans.ipynb
   --> produces data/processed/ (train + test parquet files)

5. Run notebook 3 (model training + evaluation)
   notebooks/3_modeling_hi_small_trans.ipynb
   --> produces models/ (model, metadata, predictions, CV results)

6. (Optional) Run notebook 4 (inference demo)
   notebooks/4_inference_hi_small_trans.ipynb

7. Start the Streamlit application
   streamlit run frontend/app.py
```

The trained model artifacts (`models/` directory) are committed to the repository, so steps 1-5 are only needed to reproduce the training pipeline. The application can run directly from step 7 if you have the interim dataset.

---

## Running the Application

### Prerequisites

- Python 3.11+
- An API key from [Anthropic](https://console.anthropic.com/settings/keys) or [OpenAI](https://platform.openai.com/api-keys)
- OpenAI API key is also required for RAG embeddings (regardless of LLM provider)

### Setup

```bash
git clone https://github.com/stmiantl/agentic_transaction_monitoring.git
cd agentic_transaction_monitoring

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

### Configuration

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

### Launch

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

The test suite is fully deterministic -- it uses mocks and stubs, so **no API keys or LLM calls are needed**.

```bash
pytest
```

264 tests across 8 test files covering model tools, transaction tools, investigation/review schemas, workflow routing, data analysis tools, FinCEN RAG pipeline, frontend services, and observability.

---

## Documentation

| Document | Description |
|----------|-------------|
| [Application Demo](docs/demo.md) | Complete feature walkthrough with screenshots |
| [Architecture](docs/architecture.md) | System architecture, component mapping, layer descriptions |
| [Model Documentation](docs/model.md) | ML pipeline, 45 features, evaluation, SHAP methodology |
| [FinCEN RAG Pipeline](docs/rag.md) | Ingestion, retrieval, caching, and freshness logic |
| [Data Setup](data/README.md) | Dataset source, download instructions, directory structure |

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
- Real-time transaction stream processing
- Multi-model ensemble for improved detection

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

The IBM AML dataset is subject to its own license terms on Kaggle.
