"""Deterministic transaction summaries and behavioral flags.

All computations are rule-based — no LLM reasoning, no model scores.
Every flag includes the supporting transaction evidence.
"""

import numpy as np
import pandas as pd


def compute_transaction_summary(transactions: pd.DataFrame) -> dict:
    """Aggregate statistics for a set of transactions.

    Parameters
    ----------
    transactions : pd.DataFrame
        Output of TransactionService.get_recent_transactions()
        (must include 'direction' column).

    Returns
    -------
    dict with totals, counts, and counterparty stats.
    """
    if transactions.empty:
        return {
            "total_incoming_amount": 0,
            "total_outgoing_amount": 0,
            "incoming_count": 0,
            "outgoing_count": 0,
            "unique_counterparties": 0,
            "largest_transaction": 0,
            "currency_count": 0,
            "unique_payment_formats": [],
            "date_range_start": None,
            "date_range_end": None,
        }

    incoming = transactions[transactions["direction"] == "incoming"]
    outgoing = transactions[transactions["direction"] == "outgoing"]

    return {
        "total_incoming_amount": round(float(incoming["Amount_Received"].sum()), 2),
        "total_outgoing_amount": round(float(outgoing["Amount_Paid"].sum()), 2),
        "incoming_count": len(incoming),
        "outgoing_count": len(outgoing),
        "unique_counterparties": int(transactions["counterparty_account"].nunique()),
        "largest_transaction": round(
            float(
                max(
                    transactions["Amount_Paid"].max(),
                    transactions["Amount_Received"].max(),
                )
            ),
            2,
        ),
        "currency_count": int(
            pd.concat([
                transactions["Payment_Currency"],
                transactions["Receiving_Currency"],
            ]).nunique()
        ),
        "unique_payment_formats": sorted(
            transactions["Payment_Format"].unique().tolist()
        ),
        "date_range_start": str(transactions["Timestamp"].min()),
        "date_range_end": str(transactions["Timestamp"].max()),
    }


def compute_behavioral_flags(
    transactions: pd.DataFrame,
    rapid_hours: float = 48,
    large_percentile: float = 95,
) -> list:
    """Detect deterministic behavioral patterns.

    Each flag includes the observation, supporting transaction indices,
    and the numeric evidence so the Review Agent can verify.

    Parameters
    ----------
    transactions : pd.DataFrame
        Output of TransactionService.get_recent_transactions().
    rapid_hours : float
        Threshold for "rapid movement" — incoming followed by
        outgoing within this many hours.
    large_percentile : float
        Percentile above which a transaction is flagged as large.

    Returns
    -------
    list of dicts, each with 'flag', 'observation', and evidence fields.
    """
    if transactions.empty:
        return []

    flags = []
    txns = transactions.sort_values("Timestamp").reset_index(drop=True)

    # --- 1. Self-loop transactions (send to self) ---
    self_loops = txns[txns["From_Account"] == txns["To_Account"]]
    if len(self_loops) > 0:
        flags.append({
            "flag": "self_loop_transactions",
            "observation": f"{len(self_loops)} transaction(s) sent to the same account",
            "count": len(self_loops),
            "total_amount": round(float(self_loops["Amount_Paid"].sum()), 2),
            "timestamps": self_loops["Timestamp"].dt.strftime("%Y-%m-%d %H:%M").tolist(),
        })

    # --- 2. Rapid movement of funds ---
    incoming = txns[txns["direction"] == "incoming"].copy()
    outgoing = txns[txns["direction"] == "outgoing"].copy()

    rapid_pairs = []
    for _, inc_row in incoming.iterrows():
        window_end = inc_row["Timestamp"] + pd.Timedelta(hours=rapid_hours)
        followups = outgoing[
            (outgoing["Timestamp"] > inc_row["Timestamp"])
            & (outgoing["Timestamp"] <= window_end)
        ]
        for _, out_row in followups.iterrows():
            elapsed = (out_row["Timestamp"] - inc_row["Timestamp"]).total_seconds() / 3600
            rapid_pairs.append({
                "incoming_time": str(inc_row["Timestamp"]),
                "incoming_amount": round(float(inc_row["Amount_Received"]), 2),
                "incoming_from": inc_row["counterparty_account"],
                "outgoing_time": str(out_row["Timestamp"]),
                "outgoing_amount": round(float(out_row["Amount_Paid"]), 2),
                "outgoing_to": out_row["counterparty_account"],
                "elapsed_hours": round(elapsed, 1),
            })

    if rapid_pairs:
        flags.append({
            "flag": "rapid_fund_movement",
            "observation": (
                f"{len(rapid_pairs)} instance(s) of incoming funds moved out "
                f"within {rapid_hours} hours"
            ),
            "pairs": rapid_pairs[:20],  # cap to avoid huge payloads
        })

    # --- 3. Large transactions ---
    all_amounts = pd.concat([txns["Amount_Paid"], txns["Amount_Received"]])
    if len(all_amounts) > 1:
        threshold = float(np.percentile(all_amounts.dropna(), large_percentile))
        large_txns = txns[
            (txns["Amount_Paid"] > threshold) | (txns["Amount_Received"] > threshold)
        ]
        if len(large_txns) > 0:
            flags.append({
                "flag": "large_transactions",
                "observation": (
                    f"{len(large_txns)} transaction(s) above the "
                    f"{large_percentile}th percentile ({threshold:,.2f})"
                ),
                "threshold": round(threshold, 2),
                "count": len(large_txns),
                "transactions": [
                    {
                        "timestamp": str(row["Timestamp"]),
                        "direction": row["direction"],
                        "amount_paid": round(float(row["Amount_Paid"]), 2),
                        "counterparty": row["counterparty_account"],
                    }
                    for _, row in large_txns.iterrows()
                ],
            })

    # --- 4. Currency mismatch ---
    currency_mm = txns[txns["Payment_Currency"] != txns["Receiving_Currency"]]
    if len(currency_mm) > 0:
        flags.append({
            "flag": "currency_mismatch",
            "observation": (
                f"{len(currency_mm)} transaction(s) where payment and "
                f"receiving currencies differ"
            ),
            "count": len(currency_mm),
            "pairs": [
                {
                    "timestamp": str(row["Timestamp"]),
                    "payment_currency": row["Payment_Currency"],
                    "receiving_currency": row["Receiving_Currency"],
                    "amount_paid": round(float(row["Amount_Paid"]), 2),
                }
                for _, row in currency_mm.head(20).iterrows()
            ],
        })

    # --- 5. Round-amount transactions (structuring indicator) ---
    round_txns = txns[
        (txns["Amount_Paid"] > 0)
        & (txns["Amount_Paid"] % 1000 < 1)
    ]
    if len(round_txns) > 0:
        flags.append({
            "flag": "round_amount_transactions",
            "observation": (
                f"{len(round_txns)} transaction(s) with round amounts "
                f"(multiples of 1,000)"
            ),
            "count": len(round_txns),
            "amounts": round_txns["Amount_Paid"].tolist(),
        })

    return flags
