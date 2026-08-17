# Architecture

**Agentic Transaction Intelligence --- Technical Architecture**

A multi-layer transaction investigation system combining machine learning, model explainability (SHAP), multi-agent AI workflows (LangGraph/LangChain), retrieval-augmented generation (RAG), and deterministic analytics within a single Streamlit application.

The platform operates on the IBM Synthetic AML Transaction Dataset and provides six workspaces: Risk Intelligence, Investigation, Data Insights, View Data, FinCEN Intelligence, and a persistent Chat interface with multi-agent routing.

## System Architecture

```mermaid
flowchart TB
    %% PRESENTATION LAYER

    subgraph UI["Presentation Layer — Streamlit"]
        direction LR
        U_RI["Risk<br/>Intelligence"]
        U_INV["Investigation"]
        U_DI["Data<br/>Insights"]
        U_VD["View<br/>Data"]
        U_FIN["FinCEN<br/>Intelligence"]
        U_CHAT["Chat"]
    end

    SVC["AMLApplicationService<br/><i>Singleton · @st.cache_resource</i>"]

    %% CHAT ROUTING

    subgraph CHATPIPE["Chat Routing Pipeline"]
        CG["Domain<br/>Guard"] --> CF["Fast Keyword<br/>Router"]
        CF -->|"uncertain"| CL["LLM<br/>Router"]
    end

    CD["Direct LLM<br/>Response"]
    CS["Multi-Agent<br/>Synthesis"]

    %% RISK INTELLIGENCE — DETERMINISTIC

    subgraph RISKBLK["Risk Intelligence — No LLM"]
        RS["Account Risk<br/>Scorer"]
        RX["SHAP<br/>Explanation"]
    end

    %% INVESTIGATION WORKFLOW — LANGGRAPH

    subgraph LGRAPH["Investigation Workflow — LangGraph StateGraph"]
        LG_G["Gather Evidence<br/><i>concurrent · no LLM</i>"]
        LG_I["Investigation<br/>Agent"]
        LG_R["Case Review<br/>Agent · <i>no tools</i>"]
        LG_V["Revise"]
        LG_F["Finalize<br/>Report"]
    end

    %% DATASET INTELLIGENCE — DETERMINISTIC

    ANPIPE["Dataset Intelligence Pipeline<br/><i>Deterministic · No LLM · Cached</i>"]

    %% SPECIALIST AGENTS

    subgraph SPECAG["Specialist Agents — LangChain"]
        AG_DA["Data Analysis<br/>Agent"]
        AG_FN["FinCEN RAG<br/>Agent"]
    end

    %% DETERMINISTIC TOOLS

    subgraph TOOLS["Deterministic Tools"]
        TL_M["Model<br/>Analysis"]
        TL_T["Transaction<br/>Retrieval"]
        TL_D["Data Analysis<br/>Tools x7"]
        TL_F["FinCEN<br/>Retrieval"]
    end

    %% ML CORE

    subgraph MLCORE["ML Core"]
        ML_M["AML Risk Model<br/><i>HistGradientBoosting</i>"]
        ML_S["SHAP<br/>TreeExplainer"]
        ML_P[("Pre-computed<br/>Scores")]
    end

    %% FINCEN RAG PIPELINE

    subgraph RAGPIPE["FinCEN RAG Pipeline"]
        RG_I["Scraper · Loader<br/>· Chunker"]
        RG_E["OpenAI Embeddings<br/><i>text-embedding-3-small</i>"]
        RG_C[("ChromaDB<br/><i>persistent local</i>")]
        RG_R["Similarity<br/>Retriever"]
    end

    %% DATA LAYER

    DS[("IBM AML Dataset<br/><i>HI-Small_Trans.csv</i>")]

    %% EXTERNAL SERVICES

    subgraph EXTERN["External Services"]
        EX_O["OpenAI API<br/><i>Embeddings</i>"]
        EX_L["LLM Provider<br/><i>Anthropic or OpenAI</i>"]
        EX_F["FinCEN Website<br/><i>fincen.gov</i>"]
        EX_LS["LangSmith<br/><i>Optional · Observability</i>"]
    end

    %% CONNECTIONS

    UI --> SVC

    SVC -->|"risk"| RS
    SVC -->|"investigate"| LG_G
    SVC -->|"insights"| ANPIPE
    SVC -->|"fincen"| AG_FN
    SVC -->|"chat"| CG
    U_VD --> DS

    RS --> RX
    RS --> ML_M
    RS --> ML_P
    RX --> ML_S

    LG_G --> TL_M & TL_T
    LG_G --> LG_I --> LG_R
    LG_R -->|"approved"| LG_F
    LG_R -->|"revision needed"| LG_V --> LG_R

    ANPIPE --> DS

    CF --> CD
    CF --> RS
    CF & CL --> AG_DA & AG_FN
    CF & CL --> LG_G
    SPECAG --> CS

    AG_DA --> TL_D
    AG_FN --> TL_F

    TL_M --> ML_M & ML_S
    TL_T --> DS
    TL_D --> DS
    TL_F --> RG_R --> RG_C

    EX_F --> RG_I --> RG_E --> RG_C
    RG_E --> EX_O

    LG_I & LG_R & AG_DA & AG_FN & CD & CL & CS --> EX_L

    SVC -.->|"traces"| EX_LS

    classDef uiStyle fill:#DBEAFE,stroke:#2563EB,color:#1E3A5F
    classDef svcStyle fill:#E0F2FE,stroke:#0284C7,color:#0C4A6E
    classDef agentStyle fill:#CCFBF1,stroke:#0D9488,color:#134E4A
    classDef toolStyle fill:#F3E8FF,stroke:#7C3AED,color:#4C1D95
    classDef mlStyle fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
    classDef dataStyle fill:#F3F4F6,stroke:#6B7280,color:#1F2937
    classDef extStyle fill:#FEF3C7,stroke:#D97706,color:#78350F
    classDef routeStyle fill:#FFF7ED,stroke:#EA580C,color:#7C2D12
    classDef detStyle fill:#F0FDF4,stroke:#16A34A,color:#14532D

    class U_RI,U_INV,U_DI,U_VD,U_FIN,U_CHAT uiStyle
    class SVC svcStyle
    class CG,CF,CL,CD,CS routeStyle
    class LG_G,LG_I,LG_R,LG_V,LG_F,AG_DA,AG_FN agentStyle
    class RS,RX,ANPIPE detStyle
    class TL_M,TL_T,TL_D,TL_F toolStyle
    class ML_M,ML_S,ML_P mlStyle
    class RG_I,RG_E,RG_R agentStyle
    class RG_C,DS dataStyle
    class EX_O,EX_L,EX_F,EX_LS extStyle
```

**Legend**

| Color | Component Type |
|-------|---------------|
| Blue | Streamlit UI |
| Light Blue | Application Service |
| Orange | Chat Routing |
| Teal | Agents / Orchestration |
| Green | Deterministic Pipelines (No LLM) |
| Purple | Tools / ML Core |
| Gray | Data Stores |
| Amber | External Services |

---

## Layer Descriptions

### Presentation Layer -- Streamlit

Six workspaces plus a persistent chat panel are served from a single Streamlit application (`frontend/app.py`) with sidebar navigation. The `AMLApplicationService` singleton provides the backend facade.

| Workspace | Purpose | AI Involvement |
|-----------|---------|----------------|
| **Risk Intelligence** | Account risk score and SHAP explanation | ML model only -- no LLM |
| **Investigation** | Full investigative analysis with multi-agent review | LangGraph + LLM agents |
| **Data Insights** | Standardized AML transaction analytics dashboard | Deterministic Pandas -- no LLM |
| **View Data** | Paginated transaction data browser with filters | Direct data access -- no LLM |
| **FinCEN Intelligence** | Regulatory trend intelligence briefing | RAG + LLM agent |
| **Chat** | Conversational interface across all capabilities | Routed to agents or direct LLM |

### Chat Routing Pipeline

The chat system uses a three-stage routing architecture designed to minimize unnecessary LLM calls:

1. **Domain Guard** -- Deterministic keyword and pattern matching rejects off-topic questions (recipes, weather, sports, etc.) before any LLM or agent call.
2. **Fast Keyword Router** -- Deterministic routing for clear-intent messages (risk queries, FinCEN questions, investigation requests, general knowledge) with zero LLM cost.
3. **LLM Router** (fallback) -- Uses `model.with_structured_output(ChatRoute)` for ambiguous queries that the keyword router cannot resolve.

Available routes: `direct_llm`, `risk_intelligence`, `investigation`, `data_analysis`, `fincen_intelligence`, or multi-agent (synthesis LLM call combines agent outputs).

### Investigation Workflow -- LangGraph

The investigation pipeline is orchestrated as a compiled LangGraph `StateGraph` with conditional routing:

```
START --> gather_evidence --> investigate --> review
    --> finalize                      (approved)
    --> revise --> review             (revision needed, budget remains)
    --> finalize_with_warnings        (max revisions reached)
--> END
```

- **Gather Evidence**: Runs model analysis and transaction retrieval concurrently via `ThreadPoolExecutor`. No LLM call -- pure deterministic tool execution.
- **Investigate**: Investigation Agent produces a structured `InvestigationReport` using pre-gathered evidence. Has access to model analysis and transaction tools for verification.
- **Review**: Case Review Agent validates the draft against raw tool outputs. No tools -- comparison only. Returns `approved` or `revision_required`.
- **Revise**: Re-invokes Investigation Agent with reviewer corrections and original evidence. Reuses cached evidence (no re-fetch).
- **Finalize**: Packages the approved draft as the final report. Maximum 1 revision cycle (configurable).

Background execution uses threading with polling-based UI updates.

### Risk Intelligence -- No LLM

A fast, deterministic path that bypasses all LLM calls:

1. Load model artifacts (cached singleton via `get_model_components()`)
2. Retrieve account features from processed parquet
3. Score via pre-computed predictions (falls back to `model.predict_proba()` if no pre-computed score exists)
4. Compute SHAP explanation via `TreeExplainer` for the highest-risk transaction
5. Return risk score, risk level, top risk drivers, and mitigating factors

Typical response time: sub-second after initial model load.

### Dataset Intelligence -- No LLM

Seven standardized analytics sections computed entirely with Pandas. No LLM dependency. Every run on the same dataset produces identical results.

- **Overview**: KPIs (total transactions, laundering rate, value, accounts, banks, date range)
- **Temporal**: Daily transaction volume and laundering rate trends
- **Payment Formats**: Laundering rate and volume by payment type
- **Amounts**: Distribution comparison (normal vs. laundering) with log-scale histograms
- **Currencies**: Cross-currency analysis and per-currency laundering rates
- **Banks**: Institution-level laundering rates (with minimum-volume threshold)
- **Network**: Bank-to-bank corridor analysis, counterparty diversity, concentration metrics
- **Insights**: Deterministic template-based key findings

Results are cached by dataset modification time (`@st.cache_data`).

### FinCEN RAG Pipeline

**Ingestion** (offline, via `scripts/sync_fincen_knowledge.py`):

```
FinCEN Website --> Scraper (BeautifulSoup, depth-1)
    --> PDF Loader (download + text extraction)
    --> Chunker (RecursiveCharacterTextSplitter)
    --> OpenAI Embeddings (text-embedding-3-small)
    --> ChromaDB (persistent local storage)
```

- Content hashing (SHA-256) enables incremental updates -- unchanged documents are skipped
- Sync metadata (`sync_metadata.json`) tracks last successful sync time
- 7-day freshness rule: auto-refresh triggers when knowledge base is stale; falls back to existing data on sync failure

**Retrieval** (online):

```
User Query --> FinCEN RAG Agent --> Retrieval Tool
    --> ChromaDB Similarity Search --> Source-Deduplicated Results
    --> Structured FinCENRAGResult
```

### ML Core

| Component | Implementation | Purpose |
|-----------|---------------|---------|
| **AML Risk Model** | HistGradientBoosting (scikit-learn) | Account-level fraud risk classification |
| **SHAP Explainer** | `shap.TreeExplainer` | Per-transaction feature attribution |
| **Pre-computed Scores** | `all_predictions.parquet` (train + test) | Fast score lookup without live inference |
| **Decision Threshold** | Calibrated at 95% recall on test set | Risk level classification (high / medium / low) |
| **Feature Engineering** | Expanding-window account aggregates with `shift(1)` | No same-row or future data leakage |

Model artifacts are loaded once and cached as a module-level singleton (`get_model_components()`).

### Agents

| Agent | Tools | Structured Output | Purpose |
|-------|-------|-------------------|---------|
| **Investigation Agent** | Model Analysis, Transaction Retrieval | `InvestigationReport` | Draft investigative analysis grounded in evidence |
| **Case Review Agent** | None | `CaseReviewReport` | Validate draft against raw tool outputs |
| **Data Analysis Agent** | 7 analysis tools (profile, stats, correlation, comparison, outliers, visualization) | `DataAnalysisResult` | Evidence-grounded dataset exploration |
| **FinCEN RAG Agent** | FinCEN Retrieval | `FinCENRAGResult` | Regulatory intelligence with source citations |

All agents are created via `langchain.agents.create_agent()` with `response_format` for structured output. The LLM model is configurable via the `LLM_MODEL` environment variable (supports `anthropic:model-name` and `openai:model-name` formats).

### External Services

| Service | Usage |
|---------|-------|
| **OpenAI API** | Embeddings (`text-embedding-3-small`) for the RAG pipeline |
| **LLM Provider** | Agent reasoning, chat responses, LLM routing decisions. Configurable via `LLM_MODEL` env var -- supports Anthropic and OpenAI |
| **FinCEN Website** (`fincen.gov`) | Source of Financial Trend Analysis PDF reports for RAG ingestion |
| **LangSmith** (optional) | Trace observability for agents, workflows, and service entry points. Activated by setting `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY`. Account IDs are hashed (SHA-256) in trace metadata for privacy |

---

## Architecture Roadmap

The following components are not currently in the repository:

| Component | Status |
|-----------|--------|
| **FastAPI backend** | All backend logic runs in-process within Streamlit |
| **Docker containerization** | No Dockerfile or docker-compose configuration |
| **Cloud deployment** | No Azure, AWS, or GCP infrastructure |
| **Worker/queue infrastructure** | No Celery, Redis, or background job system (investigations use Python threads) |
| **FinCEN enrichment in investigations** | `InvestigationState` has fields for `fincen_context` but `gather_evidence` does not populate them |

---

## Component-to-Source Mapping

| Architecture Component | Source Location |
|----------------------|----------------|
| Streamlit Application | `frontend/app.py` |
| Sidebar Navigation | `frontend/components/sidebar.py` |
| Risk Intelligence View | `frontend/components/risk_intelligence_view.py` |
| Investigation View | `frontend/components/investigation_view.py` |
| Data Insights View | `frontend/components/dataset_view.py` |
| View Data Browser | `frontend/components/data_browser.py` |
| FinCEN Intelligence View | `frontend/components/fincen_view.py` |
| Chat Panel | `frontend/components/chat_panel.py` |
| Status Bar | `frontend/components/status_bar.py` |
| Custom CSS / Theme | `frontend/styles/theme.py` |
| Application Service | `frontend/services/app_service.py` |
| Chat Router / Domain Guard | `src/workflow/chat_router.py` |
| Investigation Graph | `src/workflow/graph.py` |
| Workflow Nodes | `src/workflow/nodes.py` |
| Workflow State | `src/workflow/state.py` |
| Workflow Routing | `src/workflow/routing.py` |
| Investigation Agent | `src/agents/investigation_agent.py` |
| Case Review Agent | `src/agents/case_review_agent.py` |
| Data Analysis Agent | `src/agents/data_analysis_agent.py` |
| FinCEN RAG Agent | `src/agents/fincen_rag_agent.py` |
| Model Analysis Tool | `src/tools/model_analysis_tool.py` |
| Transaction Tool | `src/tools/transaction_tool.py` |
| Data Analysis Tools (x7) | `src/tools/data_analysis_tools.py` |
| FinCEN Retrieval Tool | `src/tools/fincen_retrieval_tool.py` |
| Model Loader (singleton) | `src/models/loader.py` |
| Account Inference | `src/models/inference.py` |
| SHAP Explainability | `src/models/explainability.py` |
| Dataset Intelligence Pipeline | `src/analytics/dataset_intelligence.py` |
| Transaction Repository | `src/transactions/repository.py` |
| Transaction Service | `src/transactions/service.py` |
| Transaction Summaries | `src/transactions/summaries.py` |
| FinCEN Scraper | `src/rag/scraper.py` |
| PDF Loader | `src/rag/loader.py` |
| Document Chunker | `src/rag/chunker.py` |
| OpenAI Embeddings | `src/rag/embeddings.py` |
| ChromaDB Vector Store | `src/rag/vectorstore.py` |
| Ingestion Orchestrator | `src/rag/ingest.py` |
| Similarity Retriever | `src/rag/retriever.py` |
| Investigation Prompt | `src/prompts/investigation_prompt.py` |
| Review Prompt | `src/prompts/review_prompt.py` |
| Data Analysis Prompt | `src/prompts/data_analysis_prompt.py` |
| FinCEN RAG Prompt | `src/prompts/fincen_rag_prompt.py` |
| Investigation Report Schema | `src/schemas/investigation_report.py` |
| Review Report Schema | `src/schemas/review_report.py` |
| Data Analysis Schema | `src/schemas/data_analysis.py` |
| FinCEN RAG Schema | `src/schemas/fincen_rag.py` |
| Chat Route Schema | `src/schemas/chat_router.py` |
| Observability / Tracing | `src/observability/tracing.py` |
