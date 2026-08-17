"""Deterministic AML dataset intelligence pipeline.

Computes standardized analytics on the IBM AML transaction dataset.
All calculations are pure Python/Pandas -- no LLM dependency.
Every run on the same dataset produces identical results.
"""

import logging
import time
from datetime import datetime

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Bank minimum-transaction threshold for laundering-rate ranking.
# Banks with fewer transactions are excluded from "highest laundering rate"
# lists to avoid misleading rates from tiny sample sizes.
_BANK_MIN_TRANSACTIONS = 100

# Number of top corridors to include in network visualization.
_TOP_CORRIDORS = 10

# Number of top banks to display in charts.
_TOP_BANKS = 15

# Number of histogram bins for amount distribution.
_AMOUNT_BINS = 40


def compute_dataset_intelligence(df: pd.DataFrame) -> dict:
    """Compute the full standardized AML analytics suite.

    Parameters
    ----------
    df : pd.DataFrame
        Transaction dataset with columns: Timestamp, From_Bank,
        From_Account, To_Bank, To_Account, Amount_Received,
        Receiving_Currency, Amount_Paid, Payment_Currency,
        Payment_Format, Is_Laundering.

    Returns
    -------
    dict
        Complete analytics with sections: overview, temporal,
        payment_formats, amounts, currencies, banks, network, insights.
    """
    timings = {}
    t_total = time.perf_counter()

    is_laundering = df["Is_Laundering"] == 1

    t0 = time.perf_counter()
    overview = _compute_overview(df, is_laundering)
    timings["overview"] = round(time.perf_counter() - t0, 3)

    t0 = time.perf_counter()
    temporal = _compute_temporal(df, is_laundering)
    timings["temporal"] = round(time.perf_counter() - t0, 3)

    t0 = time.perf_counter()
    payment = _compute_payment_formats(df, is_laundering)
    timings["payment_formats"] = round(time.perf_counter() - t0, 3)

    t0 = time.perf_counter()
    amounts = _compute_amounts(df, is_laundering)
    timings["amounts"] = round(time.perf_counter() - t0, 3)

    t0 = time.perf_counter()
    currencies = _compute_currencies(df, is_laundering)
    timings["currencies"] = round(time.perf_counter() - t0, 3)

    t0 = time.perf_counter()
    banks = _compute_banks(df, is_laundering)
    timings["banks"] = round(time.perf_counter() - t0, 3)

    t0 = time.perf_counter()
    network = _compute_network(df, is_laundering)
    timings["network"] = round(time.perf_counter() - t0, 3)

    metrics = {
        "overview": overview,
        "temporal": temporal,
        "payment": payment,
        "amounts": amounts,
        "currencies": currencies,
        "banks": banks,
        "network": network,
    }

    t0 = time.perf_counter()
    insights = _generate_insights(metrics)
    timings["insights"] = round(time.perf_counter() - t0, 3)

    timings["total"] = round(time.perf_counter() - t_total, 3)
    logger.info("Dataset intelligence computed in %.3fs", timings["total"])
    for section, t in timings.items():
        if section != "total":
            logger.debug("  %s: %.3fs", section, t)

    return {
        "computed_at": datetime.now().isoformat(),
        "overview": overview,
        "temporal": temporal,
        "payment_formats": payment,
        "amounts": amounts,
        "currencies": currencies,
        "banks": banks,
        "network": network,
        "insights": insights,
        "timings": timings,
    }


# Section 1: Overview


def _compute_overview(df: pd.DataFrame, is_laundering: pd.Series) -> dict:
    total = len(df)
    laundering = int(is_laundering.sum())
    total_value = float(df["Amount_Paid"].sum())

    sender_set = set(df["From_Account"].unique())
    receiver_set = set(df["To_Account"].unique())
    bank_set = set(df["From_Bank"].unique()) | set(df["To_Bank"].unique())

    return {
        "total_transactions": total,
        "laundering_transactions": laundering,
        "laundering_rate": laundering / total if total > 0 else 0.0,
        "total_value": total_value,
        "avg_transaction_value": float(df["Amount_Paid"].mean()),
        "median_transaction_value": float(df["Amount_Paid"].median()),
        "unique_senders": len(sender_set),
        "unique_receivers": len(receiver_set),
        "unique_accounts": len(sender_set | receiver_set),
        "unique_banks": len(bank_set),
        "payment_formats": int(df["Payment_Format"].nunique()),
        "currencies": int(
            len(
                set(df["Payment_Currency"].unique())
                | set(df["Receiving_Currency"].unique())
            )
        ),
        "date_range_start": str(df["Timestamp"].min()),
        "date_range_end": str(df["Timestamp"].max()),
        "date_range_days": int(
            (df["Timestamp"].max() - df["Timestamp"].min()).days
        ),
    }


# Section 2: Temporal Analysis


def _compute_temporal(df: pd.DataFrame, is_laundering: pd.Series) -> dict:
    date_range_days = (df["Timestamp"].max() - df["Timestamp"].min()).days

    # Daily aggregation -- clean for any reasonable dataset size
    period = df["Timestamp"].dt.date

    total_by_period = period.value_counts().sort_index()
    laundering_by_period = period[is_laundering].value_counts().sort_index()

    timeline = pd.DataFrame({"total": total_by_period})
    timeline["laundering"] = laundering_by_period.reindex(timeline.index).fillna(0).astype(int)
    timeline["rate"] = timeline["laundering"] / timeline["total"]
    timeline.index = timeline.index.astype(str)

    return {
        "aggregation": "daily",
        "date_range_days": int(date_range_days),
        "periods": timeline.index.tolist(),
        "total": timeline["total"].tolist(),
        "laundering": timeline["laundering"].tolist(),
        "rate": timeline["rate"].tolist(),
    }


# Section 3: Payment Format Analysis


def _compute_payment_formats(df: pd.DataFrame, is_laundering: pd.Series) -> dict:
    total = len(df)
    pf_total = df["Payment_Format"].value_counts()
    pf_laundering = df.loc[is_laundering, "Payment_Format"].value_counts()
    pf_value = df.groupby("Payment_Format")["Amount_Paid"].sum()

    pf = pd.DataFrame({
        "total": pf_total,
        "laundering": pf_laundering,
        "total_value": pf_value,
    })
    pf["laundering"] = pf["laundering"].fillna(0).astype(int)
    pf["pct_of_volume"] = pf["total"] / total
    pf["laundering_rate"] = pf["laundering"] / pf["total"]
    pf = pf.sort_values("laundering_rate", ascending=False)

    highest_rate = pf.index[0]
    most_count = pf.sort_values("laundering", ascending=False).index[0]
    highest_volume = pf.sort_values("total", ascending=False).index[0]

    records = []
    for fmt in pf.index:
        records.append({
            "format": fmt,
            "total": int(pf.loc[fmt, "total"]),
            "laundering": int(pf.loc[fmt, "laundering"]),
            "total_value": float(pf.loc[fmt, "total_value"]),
            "pct_of_volume": float(pf.loc[fmt, "pct_of_volume"]),
            "laundering_rate": float(pf.loc[fmt, "laundering_rate"]),
        })

    return {
        "data": records,
        "highest_rate_format": highest_rate,
        "highest_rate_value": float(pf.loc[highest_rate, "laundering_rate"]),
        "most_laundering_format": most_count,
        "most_laundering_count": int(pf.loc[most_count, "laundering"]),
        "highest_volume_format": highest_volume,
    }


# Section 4: Transaction Amount Analysis


def _compute_amounts(df: pd.DataFrame, is_laundering: pd.Series) -> dict:
    normal_amt = df.loc[~is_laundering, "Amount_Paid"]
    laundering_amt = df.loc[is_laundering, "Amount_Paid"]

    def _stats(s: pd.Series) -> dict:
        return {
            "count": int(len(s)),
            "mean": float(s.mean()),
            "median": float(s.median()),
            "std": float(s.std()),
            "p25": float(s.quantile(0.25)),
            "p75": float(s.quantile(0.75)),
            "p90": float(s.quantile(0.90)),
            "p95": float(s.quantile(0.95)),
            "p99": float(s.quantile(0.99)),
            "max": float(s.max()),
        }

    normal_stats = _stats(normal_amt)
    laundering_stats = _stats(laundering_amt)

    median_ratio = (
        laundering_stats["median"] / normal_stats["median"]
        if normal_stats["median"] > 0
        else 0.0
    )

    # Log-scale histogram for visualization
    # Filter to positive amounts (zeros break log scale)
    normal_pos = normal_amt[normal_amt > 0].values
    laundering_pos = laundering_amt[laundering_amt > 0].values

    if len(normal_pos) > 0 and len(laundering_pos) > 0:
        all_pos = np.concatenate([normal_pos, laundering_pos])
        log_min = np.floor(np.log10(all_pos.min()))
        log_max = np.ceil(np.log10(all_pos.max()))
        # Cap at reasonable range for visualization
        log_max = min(log_max, 8)  # up to $100M
        bins = np.logspace(log_min, log_max, _AMOUNT_BINS + 1)
        normal_hist, _ = np.histogram(normal_pos, bins=bins)
        laundering_hist, _ = np.histogram(laundering_pos, bins=bins)
        # Bin centers (geometric mean of edges) for plotting
        bin_centers = np.sqrt(bins[:-1] * bins[1:])
    else:
        bins = []
        normal_hist = []
        laundering_hist = []
        bin_centers = []

    return {
        "normal": normal_stats,
        "laundering": laundering_stats,
        "median_ratio": float(median_ratio),
        "histogram": {
            "bin_edges": [float(b) for b in bins] if len(bins) else [],
            "bin_centers": [float(b) for b in bin_centers] if len(bin_centers) else [],
            "normal_counts": [int(c) for c in normal_hist] if len(normal_hist) else [],
            "laundering_counts": [int(c) for c in laundering_hist] if len(laundering_hist) else [],
        },
    }


# Section 5: Currency Analysis


def _compute_currencies(df: pd.DataFrame, is_laundering: pd.Series) -> dict:
    # Cross-currency analysis
    cross = df["Payment_Currency"] != df["Receiving_Currency"]
    same_total = int((~cross).sum())
    same_laund = int((is_laundering & ~cross).sum())
    cross_total = int(cross.sum())
    cross_laund = int((is_laundering & cross).sum())

    cross_analysis = {
        "same_currency": {
            "total": same_total,
            "laundering": same_laund,
            "rate": same_laund / same_total if same_total > 0 else 0.0,
        },
        "cross_currency": {
            "total": cross_total,
            "laundering": cross_laund,
            "rate": cross_laund / cross_total if cross_total > 0 else 0.0,
        },
    }

    # Top currencies by volume (Payment_Currency side)
    curr_total = df["Payment_Currency"].value_counts()
    curr_laund = df.loc[is_laundering, "Payment_Currency"].value_counts()
    curr_value = df.groupby("Payment_Currency")["Amount_Paid"].sum()

    curr = pd.DataFrame({
        "total": curr_total,
        "laundering": curr_laund,
        "total_value": curr_value,
    })
    curr["laundering"] = curr["laundering"].fillna(0).astype(int)
    curr["rate"] = curr["laundering"] / curr["total"]
    curr = curr.sort_values("total", ascending=False)

    records = []
    for name in curr.index:
        records.append({
            "currency": name,
            "total": int(curr.loc[name, "total"]),
            "laundering": int(curr.loc[name, "laundering"]),
            "total_value": float(curr.loc[name, "total_value"]),
            "rate": float(curr.loc[name, "rate"]),
        })

    return {
        "cross_currency_analysis": cross_analysis,
        "currencies": records,
        "total_currencies": len(records),
    }


# Section 6: Bank / Institution Analysis


def _compute_banks(df: pd.DataFrame, is_laundering: pd.Series) -> dict:
    # Sending-bank perspective (origin of funds)
    bank_total = df["From_Bank"].value_counts()
    bank_laund = df.loc[is_laundering, "From_Bank"].value_counts()
    bank_value = df.groupby("From_Bank")["Amount_Paid"].sum()

    banks = pd.DataFrame({
        "total": bank_total,
        "laundering": bank_laund,
        "total_value": bank_value,
    })
    banks["laundering"] = banks["laundering"].fillna(0).astype(int)
    banks["rate"] = banks["laundering"] / banks["total"]

    # Qualified banks (minimum volume threshold)
    qualified = banks[banks["total"] >= _BANK_MIN_TRANSACTIONS].copy()

    top_by_rate = (
        qualified[qualified["laundering"] > 0]
        .sort_values("rate", ascending=False)
        .head(_TOP_BANKS)
    )
    top_by_count = (
        banks[banks["laundering"] > 0]
        .sort_values("laundering", ascending=False)
        .head(_TOP_BANKS)
    )

    def _bank_records(subset: pd.DataFrame) -> list[dict]:
        records = []
        for bank_id in subset.index:
            records.append({
                "bank": int(bank_id),
                "total": int(subset.loc[bank_id, "total"]),
                "laundering": int(subset.loc[bank_id, "laundering"]),
                "rate": float(subset.loc[bank_id, "rate"]),
                "total_value": float(subset.loc[bank_id, "total_value"]),
            })
        return records

    return {
        "min_threshold": _BANK_MIN_TRANSACTIONS,
        "total_banks": int(len(banks)),
        "qualified_banks": int(len(qualified)),
        "top_by_laundering_rate": _bank_records(top_by_rate),
        "top_by_laundering_count": _bank_records(top_by_count),
    }


# Section 7: Network / Corridor Analysis


def _compute_network(df: pd.DataFrame, is_laundering: pd.Series) -> dict:
    # Account-level metrics (fast via value_counts)
    sender_counts = df["From_Account"].value_counts()
    receiver_counts = df["To_Account"].value_counts()
    unique_senders = len(sender_counts)
    unique_receivers = len(receiver_counts)

    # Accounts in most laundering transactions (sending side)
    laundering_senders = (
        df.loc[is_laundering, "From_Account"].value_counts().head(10)
    )
    top_laundering_accounts = [
        {"account": acc, "laundering_count": int(cnt)}
        for acc, cnt in laundering_senders.items()
    ]

    # Top senders by counterparty diversity
    counterparty_counts = df.groupby("From_Account")["To_Account"].nunique()
    top_counterparty = counterparty_counts.sort_values(ascending=False).head(10)
    top_counterparty_accounts = [
        {"account": acc, "counterparties": int(cnt)}
        for acc, cnt in top_counterparty.items()
    ]

    # Bank-to-bank corridors
    corridor_groups = df.groupby(["From_Bank", "To_Bank"])
    corridor_total = corridor_groups.size().rename("total")
    corridor_laund = (
        df.loc[is_laundering]
        .groupby(["From_Bank", "To_Bank"])
        .size()
        .rename("laundering")
    )

    corridors = pd.DataFrame({"total": corridor_total})
    corridors["laundering"] = corridor_laund.reindex(corridors.index).fillna(0).astype(int)
    corridors["rate"] = corridors["laundering"] / corridors["total"]

    # Top corridors by laundering count
    suspicious = corridors[corridors["laundering"] > 0].sort_values(
        "laundering", ascending=False
    )
    top = suspicious.head(_TOP_CORRIDORS)

    top_corridors = []
    for (from_bank, to_bank), row in top.iterrows():
        top_corridors.append({
            "from_bank": f"Bank {int(from_bank)}",
            "to_bank": f"Bank {int(to_bank)}",
            "from_bank_id": int(from_bank),
            "to_bank_id": int(to_bank),
            "laundering": int(row["laundering"]),
            "total": int(row["total"]),
            "rate": float(row["rate"]),
        })

    # Concentration: % of laundering flowing through top 5 corridors
    total_laundering = int(is_laundering.sum())
    top5_laundering = sum(c["laundering"] for c in top_corridors[:5])
    concentration = (
        top5_laundering / total_laundering if total_laundering > 0 else 0.0
    )

    return {
        "unique_senders": unique_senders,
        "unique_receivers": unique_receivers,
        "top_laundering_accounts": top_laundering_accounts,
        "top_counterparty_accounts": top_counterparty_accounts,
        "top_corridors": top_corridors,
        "top5_corridor_concentration": float(concentration),
        "total_corridors": int(len(corridors)),
        "corridors_with_laundering": int((corridors["laundering"] > 0).sum()),
    }


# Section 8: Key AML Insights


def _generate_insights(metrics: dict) -> list[str]:
    """Generate key AML insights from computed metrics.

    Uses deterministic templates -- no LLM. Insights are derived from
    the already-calculated analytics sections.
    """
    insights = []
    ov = metrics["overview"]
    amt = metrics["amounts"]
    pmt = metrics["payment"]
    curr = metrics["currencies"]
    net = metrics["network"]
    temp = metrics["temporal"]

    # 1. Laundering prevalence
    insights.append(
        f"Laundering activity represents {ov['laundering_rate']:.3%} of all "
        f"transactions ({ov['laundering_transactions']:,} of "
        f"{ov['total_transactions']:,})."
    )

    # 2. Payment format with highest laundering rate
    if pmt.get("highest_rate_format"):
        if pmt["highest_rate_format"] == pmt["most_laundering_format"]:
            insights.append(
                f"{pmt['highest_rate_format']} dominates laundering activity with "
                f"both the highest laundering rate ({pmt['highest_rate_value']:.2%}) "
                f"and the most laundering transactions "
                f"({pmt['most_laundering_count']:,})."
            )
        else:
            insights.append(
                f"{pmt['highest_rate_format']} has the highest laundering rate at "
                f"{pmt['highest_rate_value']:.2%}, while "
                f"{pmt['most_laundering_format']} accounts for the most laundering "
                f"transactions ({pmt['most_laundering_count']:,})."
            )

    # 3. Transaction amount behavior
    if amt["median_ratio"] > 0:
        direction = "higher" if amt["median_ratio"] > 1 else "lower"
        insights.append(
            f"Laundering transactions have a median value "
            f"{'%.1fx' % amt['median_ratio']} that of normal transactions "
            f"(${amt['laundering']['median']:,.2f} vs "
            f"${amt['normal']['median']:,.2f})."
        )

    # 4. Corridor concentration
    if net["top5_corridor_concentration"] > 0:
        insights.append(
            f"{net['top5_corridor_concentration']:.1%} of all laundering activity "
            f"flows through the top 5 bank-to-bank corridors "
            f"(out of {net['corridors_with_laundering']:,} corridors with "
            f"laundering activity)."
        )

    # 5. Cross-currency comparison
    cc = curr["cross_currency_analysis"]
    if cc["cross_currency"]["total"] > 0:
        insights.append(
            f"Cross-currency transactions have a laundering rate of "
            f"{cc['cross_currency']['rate']:.3%} versus "
            f"{cc['same_currency']['rate']:.3%} for same-currency transactions "
            f"({cc['cross_currency']['total']:,} cross-currency transactions "
            f"out of {ov['total_transactions']:,} total)."
        )

    # 6. Temporal peak -- exclude partial days with very few transactions
    if temp.get("rate"):
        rates = temp["rate"]
        periods = temp["periods"]
        totals = temp["total"]
        # Only consider days with at least 1% of average daily volume
        avg_daily = sum(totals) / len(totals) if totals else 0
        min_for_peak = max(avg_daily * 0.01, 100)
        valid = [i for i, t in enumerate(totals) if t >= min_for_peak]
        if valid:
            peak_idx = max(valid, key=lambda i: rates[i])
            peak_period = periods[peak_idx]
            peak_rate = rates[peak_idx]
            insights.append(
                f"Laundering activity peaks on {peak_period} with a daily rate "
                f"of {peak_rate:.3%}."
            )

    return insights
