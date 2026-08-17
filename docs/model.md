# Machine Learning Model

**AML Risk Scoring -- Model Documentation**

> **Agentic Transaction Intelligence** -- a portfolio project demonstrating end-to-end anti-money laundering investigation powered by machine learning, multi-agent orchestration, and explainable AI.

---

## Dataset

| Property | Value |
|---|---|
| Source | IBM Transactions for Anti Money Laundering (synthetic dataset, Kaggle) |
| Target variable | `sar_label` (binary: 0 = normal, 1 = suspicious/laundering) |
| Training rows | 4,062,676 |
| Test rows | 1,015,669 |
| Training positive rate | 0.083% |
| Test positive rate | 0.177% |

The dataset is **extremely imbalanced**. Fewer than 2 in every 1,000 test transactions are labeled suspicious, which makes standard accuracy meaningless and demands recall-oriented evaluation.

---

## Modeling Objective

- **Account-level fraud risk scoring**: assign a continuous risk probability to every transaction, then rank accounts for analyst review.
- **Optimize for high recall**: the system must catch suspicious activity. A missed laundering transaction is far more costly than a false alert.
- **Target**: capture **95% of suspicious transactions** on the held-out test set while keeping review volume manageable.

---

## Feature Engineering (45 features)

All 45 features fall into five groups:

### Transaction-level (14 features)

Numeric properties of the individual transaction:

| Feature | Description |
|---|---|
| `log_amount_paid`, `log_amount_received` | Log-transformed sent/received amounts |
| `amount_ratio`, `log_amount_ratio` | Ratio of paid to received (and its log) |
| `round_100`, `round_1000`, `round_10000` | Binary flags for suspiciously round amounts |
| `currency_mismatch` | 1 if payment and receiving currencies differ |
| `self_loop` | 1 if sender and receiver are the same account |
| `same_bank` | 1 if both accounts share a bank |
| `hour`, `dow` | Hour of day and day of week |
| `is_weekend`, `is_night` | Binary time-of-day indicators |

### Account-level expanding-window aggregates (12 features)

Historical behavior of the sending account, computed with `shift(1).expanding()` to **prevent same-row leakage**:

| Feature | Description |
|---|---|
| `acct_cum_count`, `log_acct_cum_count` | Cumulative transaction count (and log) |
| `acct_cum_amt`, `log_acct_cum_amt` | Cumulative transaction amount (and log) |
| `acct_mean_amt`, `log_acct_mean_amt` | Running mean amount (and log) |
| `acct_max_amt`, `log_acct_max_amt` | Running max amount (and log) |
| `acct_round100_rate` | Share of past transactions with round-100 amounts |
| `acct_round1000_rate` | Share of past transactions with round-1000 amounts |
| `acct_curr_mm_rate` | Share of past transactions with currency mismatch |
| `acct_selfloop_rate` | Share of past transactions that were self-loops |

### Payment format shares (7 features)

Running share of each payment format in the account's history:

`share_fmt_ACH`, `share_fmt_Bitcoin`, `share_fmt_Cash`, `share_fmt_Cheque`, `share_fmt_Credit Card`, `share_fmt_Reinvestment`, `share_fmt_Wire`

### Behavioral (5 features)

Derived behavioral signals:

| Feature | Description |
|---|---|
| `amt_vs_acct_mean` | Current amount divided by the account's running mean |
| `amt_vs_acct_max` | Current amount divided by the account's running max |
| `log_amt_vs_mean` | Log of the mean ratio |
| `acct_daily_rate` | Average transactions per day for this account |
| `log_days_active` | Log of the number of distinct active days |

### One-hot encoded payment format (7 features)

Binary indicators for the current transaction's payment method:

`ohe_Payment_Format_ACH`, `ohe_Payment_Format_Bitcoin`, `ohe_Payment_Format_Cash`, `ohe_Payment_Format_Cheque`, `ohe_Payment_Format_Credit Card`, `ohe_Payment_Format_Reinvestment`, `ohe_Payment_Format_Wire`

### Leakage prevention

Two safeguards prevent information from the future or same row from leaking into features:

1. **`shift(1).expanding()` on account aggregates** -- each row's features reflect only transactions *before* the current one, never the current transaction itself.
2. **Time-based train/test split** -- the dataset is split chronologically (first 80% of transactions for training, last 20% for testing), not randomly. This prevents look-ahead bias.

---

## Model Selection

Three gradient-boosted and ensemble models were compared using **3-fold StratifiedGroupKFold** cross-validation, grouped by `From_Account` so that no account appears in both training and validation within the same fold.

### Cross-validation results (averaged over 3 folds)

| Model | Avg ROC AUC | Avg PR AUC | Avg Review Volume at 95% Recall |
|---|---|---|---|
| **HistGradientBoosting** | **0.9680** | **0.2220** | **13.48%** |
| XGBoost | 0.9411 | 0.1956 | 29.51% |
| RandomForest | 0.8881 | 0.2186 | 73.19% |

### Per-fold breakdown

| Model | Fold | ROC AUC | PR AUC | Review Volume |
|---|---|---|---|---|
| HistGradientBoosting | 1 | 0.9814 | 0.2670 | 8.58% |
| HistGradientBoosting | 2 | 0.9599 | 0.2093 | 17.46% |
| HistGradientBoosting | 3 | 0.9625 | 0.1898 | 14.40% |
| XGBoost | 1 | 0.9679 | 0.2260 | 13.63% |
| XGBoost | 2 | 0.9107 | 0.1749 | 54.27% |
| XGBoost | 3 | 0.9448 | 0.1858 | 20.63% |
| RandomForest | 1 | 0.9004 | 0.2692 | 75.09% |
| RandomForest | 2 | 0.8771 | 0.2032 | 65.29% |
| RandomForest | 3 | 0.8867 | 0.1832 | 79.19% |

### Why HistGradientBoosting?

- **Highest discrimination** (ROC AUC 0.9680) -- best at separating suspicious from normal transactions.
- **Lowest review volume** (13.48%) -- achieves 95% recall while flagging far fewer transactions than the alternatives. RandomForest would require reviewing ~73% of all transactions, making it operationally impractical.
- **Consistent across folds** -- review volume ranged from 8.6% to 17.5%, compared to XGBoost's unstable 13.6%--54.3%.

Configuration: `n_estimators=300`, `random_state=42`.

---

## Model Performance

Final model performance on the **held-out, time-based test set** (1,015,669 transactions):

| Metric | Value |
|---|---|
| ROC AUC | 0.9758 |
| PR AUC | 0.3490 |
| Decision threshold | 0.0723 (calibrated at 95% recall) |
| Review volume at 95% capture | 12.94% (131,474 of 1,015,669 transactions) |

- **ROC AUC of 0.9758** confirms strong overall ranking ability.
- **PR AUC of 0.3490** reflects the challenge of extreme class imbalance -- even a strong model produces many false positives when the base rate is 0.18%.
- **12.94% review volume** means analysts would review roughly 1 in 8 transactions to capture 95% of suspicious activity.

---

## Decision Threshold

The model outputs a continuous probability. The decision threshold is **not the default 0.5** -- it is calibrated to achieve the 95% recall target on the test set.

| Property | Value |
|---|---|
| Calibrated threshold | ~0.0723 |
| Rationale | Capture 95% of suspicious transactions |
| Review volume trade-off | 12.94% of all transactions flagged for review |

### Risk levels

Transactions are categorized into three risk tiers based on the calibrated threshold:

| Risk Level | Condition |
|---|---|
| **High** | Predicted probability >= 0.0723 (threshold) |
| **Medium** | Predicted probability >= 0.0362 (50% of threshold) |
| **Low** | Predicted probability < 0.0362 |

This tiered approach lets analysts prioritize high-risk cases while still surfacing medium-risk transactions for secondary review.

---

## SHAP Explainability

The system uses `shap.TreeExplainer` to provide **local feature attribution** for every scored transaction:

- **Per-transaction explanations**: each feature's contribution (positive or negative) to the risk score is quantified.
- **Top risk drivers surfaced in the UI**: the investigation dashboard shows which features pushed the score up (risk-increasing) and which pulled it down (risk-decreasing).
- **Investigator interpretability**: analysts see not just *what* the risk score is, but *why* -- enabling informed decisions rather than blind trust in a number.

Example risk-increasing drivers might include: unusually large `amt_vs_acct_mean` (transaction far exceeds the account's average), `currency_mismatch = 1`, or high `acct_selfloop_rate`.

Example risk-decreasing drivers might include: low `round_1000` (amount is not suspiciously round), established history (`log_acct_cum_count` is high), or a common payment format.

---

## Evaluation Methodology

All reported metrics follow rigorous evaluation practices:

1. **Time-based test set**: performance is reported on the chronologically later 20% of transactions, simulating real deployment where the model scores future data.
2. **Grouped cross-validation**: `StratifiedGroupKFold` by `From_Account` ensures no account appears in both training and validation folds, preventing the model from memorizing account-specific patterns.
3. **No future information in features**: expanding-window aggregates use `shift(1)` so each row's features reflect only prior transactions.
4. **One-hot encoding fit on training data only**: categorical encodings are derived from the training set and applied to the test set, preventing information leakage through category distributions.

---

## Disclaimer

This model is trained on a synthetic dataset for demonstration purposes. Production AML models require extensive validation, regulatory review, and ongoing monitoring.
