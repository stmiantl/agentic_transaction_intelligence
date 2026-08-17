"""LLM-facing tools for transaction evidence retrieval.

Two separate tools keep the architecture clean:
  get_account_transactions — raw transaction records + deterministic summary
  get_behavior_summary     — behavioral flags with supporting evidence

Both are deterministic data-access tools.  They do not interpret model
scores, generate narratives, or make fraud decisions.
"""

import json
import logging

from langchain_core.tools import tool

from src.observability import traceable
from src.transactions.repository import get_transaction_repository
from src.transactions.service import TransactionService
from src.transactions.summaries import (
    compute_transaction_summary,
    compute_behavioral_flags,
)

logger = logging.getLogger(__name__)


def _get_service() -> TransactionService:
    return TransactionService(get_transaction_repository())


@traceable(run_type="tool", name="build_account_transactions")
def _build_account_transactions(
    account_id: str,
    lookback_days: int = 90,
    limit: int = 100,
) -> dict:
    """Internal implementation for retrieving account transactions.

    Parameters
    ----------
    account_id : str
        The account identifier to look up.
    lookback_days : int
        How many days of history to include (from the account's
        latest transaction).
    limit : int
        Maximum number of transaction records to return.

    Returns
    -------
    dict with account metadata, summary, behavioral observations, and transactions.
    """
    service = _get_service()

    transactions = service.get_recent_transactions(
        account_id=account_id,
        lookback_days=lookback_days,
        limit=limit,
    )

    if transactions.empty:
        return {
            "account_id": account_id,
            "lookback_days": lookback_days,
            "total_matching_transactions": 0,
            "returned_transaction_count": 0,
            "summary": {},
            "behavioral_observations": [],
            "transactions": [],
            "error": f"No transactions found for account '{account_id}'.",
        }

    summary = compute_transaction_summary(transactions)

    # Compute behavioral flags with the same transaction window
    raw_flags = compute_behavioral_flags(transactions)
    behavioral_observations = []
    for flag_data in raw_flags:
        obs = {
            "flag": flag_data["flag"],
            "observation": flag_data["observation"],
            "supporting_values": {
                k: v for k, v in flag_data.items()
                if k not in ("flag", "observation")
            },
        }
        behavioral_observations.append(obs)

    # Build clean transaction records for the LLM
    records = []
    for _, row in transactions.iterrows():
        records.append({
            "timestamp": str(row["Timestamp"]),
            "direction": row["direction"],
            "counterparty_account": str(row["counterparty_account"]),
            "counterparty_bank": int(row["counterparty_bank"]),
            "amount_paid": round(float(row["Amount_Paid"]), 2),
            "amount_received": round(float(row["Amount_Received"]), 2),
            "payment_currency": str(row["Payment_Currency"]),
            "receiving_currency": str(row["Receiving_Currency"]),
            "payment_format": str(row["Payment_Format"]),
            "is_laundering": int(row["Is_Laundering"]),
        })

    # Determine the as_of_date that was actually used
    as_of_date = str(transactions["Timestamp"].max())

    return {
        "account_id": account_id,
        "as_of_date": as_of_date,
        "lookback_days": lookback_days,
        "total_matching_transactions": len(records),
        "returned_transaction_count": len(records),
        "summary": summary,
        "behavioral_observations": behavioral_observations,
        "transactions": records,
    }


@tool
def get_account_transactions(
    account_id: str,
    lookback_days: int = 90,
    limit: int = 100,
) -> str:
    """Retrieve recent transactions and behavioral patterns for a single account.

    Call this tool to get factual transaction records for an account as either
    sender or receiver.  The result includes raw transaction records, aggregate
    statistics (incoming/outgoing totals, counterparty counts), and deterministic
    behavioral flags (rapid fund movement, round amounts, currency mismatches).

    This tool does NOT interpret model scores or decide whether fraud occurred.

    Args:
        account_id: The account identifier to look up (From_Account or To_Account).
        lookback_days: How many days of history to include from the account's latest transaction.
        limit: Maximum number of transaction records to return.

    Returns:
        JSON string with transactions, summary, and behavioral observations.
    """
    try:
        result = _build_account_transactions(account_id, lookback_days, limit)
        return json.dumps(result, default=str)
    except Exception as exc:
        logger.exception("Transaction retrieval failed for account %s", account_id)
        return json.dumps({"error": f"Transaction retrieval failed: {exc}"})
