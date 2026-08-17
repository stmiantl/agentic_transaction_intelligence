# Application Demo

**Agentic Transaction Intelligence -- Feature Walkthrough**

This document provides a detailed walkthrough of the application's capabilities using actual screenshots from the running system.

---

## Landing Page

The application opens to a welcome page with a concise overview of capabilities, navigation, and system status indicators showing model, dataset, and FinCEN knowledge base readiness.

![Application Overview](images/app-overview.png)

Six workspaces are accessible from the sidebar: Homepage, View Data, Data Insights, Risk Intelligence, Investigation, and FinCEN Intelligence. A persistent chat interface is available on every page.

---

## 1. Dataset Intelligence

**Workspace: Data Insights**

Standardized AML transaction analytics computed entirely with Pandas. No LLM dependency -- every run on the same dataset produces identical results.

### Key Metrics

The overview displays the dataset's core AML statistics:

- **5.1 million** total transactions
- **5,177** laundering-labeled transactions
- **0.102%** laundering rate
- **$22.9 trillion** total transaction value
- **515,100** unique accounts across **30,500** banks

![Dataset Intelligence Overview](images/data-analysis-overview.png)

### Analytical Sections

Scrolling reveals deeper analysis:

- **Transaction Volume Over Time** -- daily trends with laundering overlay
- **Laundering Rate by Payment Format** -- ACH shows the highest rate
- **Transaction Amount Distribution** -- log-scale comparison of normal vs. laundering amounts
- **Top Currencies: Volume & Laundering Rate** -- cross-currency patterns
- **Highest Laundering Rate Banks** -- institution-level rates (minimum 100 transactions)
- **Top 10 High-Risk Transaction Corridors** -- bank-to-bank corridor analysis

![Dataset Intelligence Charts](images/data-analysis-details.png)

All analytics are cached by dataset modification time (`@st.cache_data`) and refresh automatically if the underlying data changes.

---

## 2. Risk Intelligence

**Workspace: Risk Intelligence**

Account-level risk scoring using the trained HistGradientBoosting model. This is a fast, deterministic path that bypasses all LLM calls -- typical response time is sub-second after initial model load.

### Example: Account 80EB1E930

This account demonstrates a clear high-risk result:

| Metric | Value |
|--------|-------|
| Risk Score | 0.9998 |
| Risk Level | HIGH |
| Score Source | Pre Computed |
| Transactions | 25 |

### SHAP Risk Drivers

SHAP (TreeExplainer) provides per-transaction feature attribution, showing which features pushed the score up (risk-increasing) and which pulled it down (risk-decreasing):

**Risk Increasing:**
- `ohe_Payment_Format_ACH` (+5.6769) -- ACH payment format strongly associated with risk
- `share_fmt_ACH` (+2.3402) -- high proportion of ACH transactions in account history
- `share_fmt_Cheque` (+1.7413) -- cheque usage pattern
- `currency_mismatch` (+0.9109) -- payment/receiving currency difference
- `log_amount_received` (+0.8870) -- large received amounts

**Risk Decreasing:**
- `acct_curr_mm_rate` (-0.9517) -- lower historical mismatch rate reduces risk
- `amt_vs_acct_mean` (-0.1197) -- current amount near the account's average

### Model Performance

The view also shows the model's calibrated performance:
- **Decision Threshold:** 0.0723
- **95% Suspicious Capture:** 12.9% review volume
- **Transactions Requiring Review:** 131,474 of 1,015,669

![Risk Intelligence](images/risk-intelligence.png)

---

## 3. Agentic Investigation

**Workspace: Investigation**

The investigation workflow is orchestrated as a LangGraph `StateGraph`:

```
Gather Evidence (no LLM) --> Investigation Agent --> Case Review Agent
    --> Finalize (if approved)
    --> Revise --> Review (if revision needed, max 1 cycle)
    --> Finalize with Warnings (if max revisions reached)
```

### Example: Account 80EB1E930

The investigation produces a structured report with multiple sections:

**Executive Summary:**
> The account has been flagged with a high risk score of 0.999757, indicating concerning transaction patterns and multiple attributes suggesting elevated risk. Key observations include a large volume of outgoing transactions, rapid fund movements, and currency mismatches.

**Model Assessment:**
> The model assessed this account with a risk score of 0.999757, notably above the decision threshold of 0.072265, classifying it as high risk. SHAP analysis indicates that the model attributed increased risk primarily to features such as `ohe_Payment_Format_ACH` (SHAP +5.6769) and `share_fmt_ACH` (SHAP +2.3402).

![Investigation Overview](images/investigation-overview.png)

**Investigation Findings:**

Supporting indicators identified by the agent:
- High volume of outgoing transactions totaling $2,569,601.39 across 25 transactions
- Thirteen self-loop transactions totaling $1,340,000.11
- 60 instances of rapid fund movement where incoming funds were sent out within 48 hours
- Currency mismatches in 11 transactions

**Review Assessment:**

The Case Review Agent validated the investigation against raw tool outputs:
- Status: Accepted With Warnings
- Grounding Score: 0.7/10
- Unresolved issues identified for further review

![Investigation Report](images/investigation-report.png)

The review agent operates without tools -- it compares the investigation draft against the raw evidence and returns `approved` or `revision_required`. This separation ensures the investigator's claims are grounded in actual data.

---

## 4. FinCEN Intelligence

**Workspace: FinCEN Intelligence**

The RAG pipeline scrapes FinCEN Financial Trend Analysis PDF reports, chunks and embeds the text, and stores it in a persistent ChromaDB vector store. The FinCEN RAG Agent retrieves and synthesizes relevant intelligence.

### Intelligence Output

The application generates trend insights with source citations:

- **Emerging Trends in Identity-Related Fraud** -- fraud incidents amounting to $149 billion across 1.3 million reports
- **Mail Theft-Related Check Fraud Patterns** -- surge in check fraud from February to August 2023

Each insight includes its source document and publication date for traceability.

![FinCEN Intelligence](images/fincen-intelligence.png)

### Freshness Rule

The knowledge base automatically refreshes when older than 7 days. If the sync fails, the application falls back to existing data rather than showing nothing.

---

## 5. AML Chat

**Available on: Every page (side panel or centered on Homepage)**

The chat interface supports domain-specific questions about:

- Model behavior and interpretation
- Account risk and SHAP drivers
- Transaction patterns and activity
- FinCEN intelligence and regulatory trends
- AML concepts and financial crime
- Application capabilities

### Example: Model Interpretation Question

> **User:** What model is used in this application and how should I interpret the decision threshold and 95% recall metric?

> **Assistant:** The application utilizes a risk model specifically designed for AML and financial crime detection. The decision threshold is a predetermined value used to classify a transaction as suspicious or not. A lower threshold may result in more transactions being flagged, while a higher threshold may reduce false positives but potentially miss suspicious activity.
>
> The 95% recall metric indicates the model's ability to correctly identify 95% of actual positive cases (e.g., genuine instances of fraud or AML events). This means that 95% of the true positives are captured by the model, which is crucial for minimizing undetected risks.

![Chat - Model Question](images/chat-model-question.png)

### Chat Routing Architecture

The chat uses a three-stage routing pipeline:

1. **Domain Guard** -- deterministic keyword/pattern matching rejects off-topic questions
2. **Fast Keyword Router** -- routes clear-intent messages to agents with zero LLM cost
3. **LLM Router** (fallback) -- `model.with_structured_output(ChatRoute)` for ambiguous queries

---

## 6. Domain Guardrails

The chat intentionally refuses questions outside the AML/financial-crime domain. This demonstrates that the assistant is designed with **domain boundaries** rather than functioning as an unrestricted general-purpose chatbot.

### Example: Off-Topic Question

> **User:** What is the capital of France?

> **Assistant:** I can only assist with topics related to the AML/Fraud application and financial-crime-related topics. Please let me know if you have any questions regarding those areas.

![Chat - Domain Guardrail](images/chat-domain-guardrail.png)

The domain guard operates as a deterministic first stage before any LLM call, so off-topic questions are rejected with zero API cost.
