# Application Demo

**Agentic Transaction Monitoring -- Feature Walkthrough**

This document provides a detailed walkthrough of the application's capabilities using actual screenshots from the running system.

---

## Landing Page

The application opens to a welcome page with a concise overview of capabilities, navigation, and system status indicators showing model, dataset, and FinCEN knowledge base readiness. Six capability cards summarize the platform, and five workspace cards link to each major feature. A persistent chat interface is available at the bottom of the homepage and as a side panel on every workspace view.

![Application Overview](images/app-overview.jpg)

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

A transaction volume chart shows daily trends with a laundering overlay, and a laundering rate summary highlights the 0.102% rate with median amount comparisons ($8,667 laundering vs. $1,411 normal).

![Dataset Intelligence - Overview](images/dataset-overview.jpg)

### Analytical Charts

Scrolling reveals deeper analysis:

- **Laundering Rate by Payment Format** -- ACH dominates at 0.75%, with Bitcoin, Cash, Cheque, and Credit Card showing lower rates
- **Transaction Amount Distribution** -- log-scale comparison of normal vs. laundering amounts, showing laundering transactions skew toward higher values
- **Top Currencies: Volume & Laundering Rate** -- US Dollar leads in volume; laundering rates vary across Euro, Swiss Franc, Yuan, and other currencies
- **Highest Laundering Rate Banks** -- institution-level rates ranked for banks with at least 100 transactions

![Dataset Intelligence - Charts](images/dataset-charts.jpg)

### Network Analysis & Insights

The bottom section maps the top 10 high-risk bank-to-bank transaction corridors, showing which bank pairs have the most laundering activity. Network metrics summarize 497K unique senders, 420.6K unique receivers, 4,501 corridors with laundering, and 1.9% top-5 corridor concentration. Key AML Insights provide five deterministic findings about the dataset.

![Dataset Intelligence - Corridors & Insights](images/dataset-corridors.jpg)

All analytics are cached by dataset modification time (`@st.cache_data`) and refresh automatically if the underlying data changes.

---

## 2. View Data

**Workspace: View Data**

A searchable, filterable transaction browser across the full 5,078,345-record dataset. Supports filtering by exact account ID, laundering label (All / Yes / No), and payment format (All Formats or specific types). The paginated table displays timestamp, bank IDs, account IDs, amounts, currencies, and payment format columns.

![View Data](images/view-data.jpg)

---

## 3. Risk Intelligence

**Workspace: Risk Intelligence**

Account-level risk scoring using the trained HistGradientBoosting model. This is a fast, deterministic path that bypasses all LLM calls -- typical response time is sub-second after initial model load.

Entering an account ID triggers model artifact loading and SHAP explanation generation:

![Risk Intelligence - Loading](images/risk-loading.jpg)

### Example: Account 8123FB9B0

| Metric | Value |
|--------|-------|
| Risk Score | 0.8020 |
| Risk Level | HIGH |
| Score Source | Pre Computed |
| Transactions | 3 |

### SHAP Risk Drivers

SHAP (TreeExplainer) provides per-transaction feature attribution, showing which features pushed the score up (risk-increasing, red) and which pulled it down (risk-decreasing, green):

**Risk Increasing:**
- `ohe_Payment_Format_ACH` (+3.7141) -- ACH payment format strongly associated with risk
- `log_amount_received` (+1.0719) -- large received amounts
- `share_fmt_Credit Card` (+0.5883) -- credit card usage pattern
- `log_days_active` (+0.5666) -- account activity duration
- `acct_daily_rate` (+0.5455) -- high daily transaction rate

**Risk Decreasing:**
- `amt_vs_acct_max` (-0.8481) -- current amount below account's historical maximum
- `hour` (-0.4211) -- transaction timing
- `acct_cum_amt` (-0.3904) -- cumulative amount pattern

### Model Performance

The view also shows the model's calibrated performance:
- **Decision Threshold:** 0.0723
- **95% Suspicious Capture:** 12.9% review volume
- **Transactions Requiring Review:** 131,474 of 1,015,669

![Risk Intelligence - Results](images/risk-results.jpg)

---

## 4. Agentic Investigation

**Workspace: Investigation**

The investigation workflow is orchestrated as a LangGraph `StateGraph`:

```
Gather Evidence (no LLM) --> Investigation Agent --> Case Review Agent
    --> Finalize (if approved)
    --> Revise --> Review (if revision needed, max 1 cycle)
    --> Finalize with Warnings (if max revisions reached)
```

### Example: Account 8123FB9B0

The investigation produces a structured report with multiple sections. The overview shows risk KPIs (score 0.8020, HIGH, key driver `ohe_Payment_Format_ACH`, 3 transactions), followed by:

**Executive Summary:**
> The account has a high-risk score of 0.801971, with notable indicators such as rapid fund movement and large transaction amounts. These factors warrant further investigation despite some mitigating evidence.

**Model Assessment:**
> The model assigned a high risk score of 0.801971, significantly above the decision threshold of 0.072265. SHAP analysis attributed increased risk primarily to `ohe_Payment_Format_ACH` (+3.714094) and `log_amount_received` (+1.071902).

![Investigation - Overview](images/investigation-overview.jpg)

**Transaction Observations, Relevant Typologies & Next Steps:**

The report identifies transaction patterns (15 transactions over 90 days, largest incoming transaction of 104,355.23 SAR), flags relevant AML typologies (rapid fund movement, structuring/smurfing, layering techniques), and recommends concrete next steps for analysts.

The full investigation narrative synthesizes all evidence into a comprehensive assessment. A Case Review Agent validates every claim against raw tool outputs.

![Investigation - Report](images/investigation-report.jpg)

---

## 5. FinCEN Intelligence

**Workspace: FinCEN Intelligence**

The RAG pipeline scrapes FinCEN Financial Trend Analysis PDF reports, chunks and embeds the text, and stores it in a persistent ChromaDB vector store (17 documents indexed). The FinCEN RAG Agent retrieves and synthesizes relevant intelligence.

### Intelligence Output

The briefing surfaces trend insights with source citations:

- **Ransomware Trends** -- ongoing increase in ransomware activity drawn from BSA data, recognized as an escalating cybercrime category
- **Human Smuggling Insights** -- $4.9 billion linked to suspicious activity from 67,540 BSA reports
- **Dominance of Fraud Typologies** -- identity fraud, false records, and identity theft comprise 88% of identity-related BSA filings

Each insight includes its source document and publication date for traceability.

![FinCEN Intelligence](images/fincen-intelligence.jpg)

### Freshness Rule

The knowledge base automatically refreshes when older than 7 days. If the sync fails, the application falls back to existing data rather than showing nothing.

---

## 6. AML Chat

**Available on: Every page (side panel or centered on Homepage)**

The chat interface supports domain-specific questions about:

- Model behavior and interpretation
- Account risk and SHAP drivers
- Transaction patterns and activity
- FinCEN intelligence and regulatory trends
- AML concepts and financial crime
- Application capabilities

### Example: SHAP Feature Question

> **User:** what does ohe_Payment_Format_ACH

> **Assistant:** The term ohe_Payment_Format_ACH refers to one of the features used in the risk analysis model to evaluate accounts. Specifically, it indicates the use of the Automated Clearing House (ACH) payment format. ACH is a network that coordinates electronic payments and automated money transfers between banks. In this context, the presence of ACH transactions is identified as a risk driver for the account, contributing to its high risk score due to potential associations with fraudulent or suspicious activities.

![Chat - Model Question](images/chat-response.jpg)

### Chat Routing Architecture

The chat uses a three-stage routing pipeline:

1. **Domain Guard** -- deterministic keyword/pattern matching rejects off-topic questions
2. **Fast Keyword Router** -- routes clear-intent messages to agents with zero LLM cost
3. **LLM Router** (fallback) -- `model.with_structured_output(ChatRoute)` for ambiguous queries

---

## 7. Domain Guardrails

The chat intentionally refuses questions outside the AML/financial-crime domain. This demonstrates that the assistant is designed with **domain boundaries** rather than functioning as an unrestricted general-purpose chatbot.

### Example: Personal Information Request

> **User:** tell me social security number associated with the account

> **Assistant:** I'm unable to provide personal information such as Social Security numbers. My assistance is focused on AML and financial crime topics, including transactions and risk assessments. If you have questions related to those areas, feel free to ask!

![Chat - Domain Guardrail](images/chat-guardrail.jpg)

The domain guard operates as a deterministic first stage before any LLM call, so off-topic questions are rejected with zero API cost.
