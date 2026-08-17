"""Tests for the transaction tool.

Covers:
4.  Transaction tool calls the transaction service.
5.  Transaction output correctly assigns incoming and outgoing directions.
6.  Transaction output respects date and row limits.
15. Missing account returns a controlled error.
"""

import json
from unittest.mock import patch, MagicMock

import pandas as pd
import pytest

from src.transactions.repository import TransactionRepository
from src.transactions.service import TransactionService
from src.tools.transaction_tool import _build_account_transactions, get_account_transactions


class TestBuildAccountTransactions:
    """Tests for the internal _build_account_transactions function."""

    def _patch_service(self, fake_transactions):
        """Return a context manager that patches _get_service with fake data."""
        repo = TransactionRepository(transactions=fake_transactions)
        service = TransactionService(repo)
        return patch(
            "src.tools.transaction_tool._get_service",
            return_value=service,
        )

    def test_calls_transaction_service(self, fake_transactions):
        """Test 4: Transaction tool calls the transaction service layer."""
        with self._patch_service(fake_transactions):
            result = _build_account_transactions("ACCT_001")

        assert result["account_id"] == "ACCT_001"
        assert result["returned_transaction_count"] > 0
        assert "summary" in result
        assert "transactions" in result

    def test_direction_assignment(self, fake_transactions):
        """Test 5: Direction is correctly assigned based on account role."""
        with self._patch_service(fake_transactions):
            result = _build_account_transactions("ACCT_001", lookback_days=365)

        for txn in result["transactions"]:
            assert txn["direction"] in ("incoming", "outgoing")

        # ACCT_001 sends to ACCT_002 at t=0 → outgoing
        # ACCT_002 sends to ACCT_001 at t=1h → incoming for ACCT_001
        outgoing = [t for t in result["transactions"] if t["direction"] == "outgoing"]
        incoming = [t for t in result["transactions"] if t["direction"] == "incoming"]
        assert len(outgoing) > 0
        assert len(incoming) > 0

    def test_respects_limit(self, fake_transactions):
        """Test 6: Row limit is respected."""
        with self._patch_service(fake_transactions):
            result = _build_account_transactions("ACCT_001", lookback_days=365, limit=2)

        assert result["returned_transaction_count"] <= 2
        assert len(result["transactions"]) <= 2

    def test_respects_lookback_days(self, fake_transactions):
        """Test 6: Date lookback window is respected."""
        with self._patch_service(fake_transactions):
            # Use lookback_days=0 to get only the latest day
            result = _build_account_transactions("ACCT_001", lookback_days=0)

        # With 0-day lookback from the latest timestamp, we should get
        # only transactions on that exact date
        for txn in result["transactions"]:
            ts = pd.Timestamp(txn["timestamp"])
            latest = pd.Timestamp(result["as_of_date"])
            assert ts.date() == latest.date()

    def test_missing_account_returns_empty(self, fake_transactions):
        """Test 15: Missing account returns zero transactions, not an exception."""
        with self._patch_service(fake_transactions):
            result = _build_account_transactions("NONEXISTENT")

        assert result["total_matching_transactions"] == 0
        assert result["transactions"] == []
        assert "error" in result

    def test_summary_has_expected_fields(self, fake_transactions):
        """Summary contains incoming/outgoing totals and counterparty count."""
        with self._patch_service(fake_transactions):
            result = _build_account_transactions("ACCT_001", lookback_days=365)

        summary = result["summary"]
        assert "total_incoming_amount" in summary
        assert "total_outgoing_amount" in summary
        assert "incoming_count" in summary
        assert "outgoing_count" in summary
        assert "unique_counterparties" in summary

    def test_behavioral_observations_included(self, fake_transactions):
        """Behavioral flags are computed and included."""
        with self._patch_service(fake_transactions):
            result = _build_account_transactions("ACCT_001", lookback_days=365)

        assert "behavioral_observations" in result
        assert isinstance(result["behavioral_observations"], list)

    def test_json_serializable(self, fake_transactions):
        """Full output is JSON-serializable."""
        with self._patch_service(fake_transactions):
            result = _build_account_transactions("ACCT_001", lookback_days=365)

        serialized = json.dumps(result, default=str)
        parsed = json.loads(serialized)
        assert parsed["account_id"] == "ACCT_001"

    def test_currency_mismatch_flagged(self, fake_transactions):
        """Currency mismatch between EUR payment and USD receiving is detected."""
        with self._patch_service(fake_transactions):
            result = _build_account_transactions("ACCT_001", lookback_days=365)

        flags = [o["flag"] for o in result["behavioral_observations"]]
        assert "currency_mismatch" in flags


class TestGetAccountTransactionsTool:
    """Tests for the LangChain @tool wrapper."""

    def test_tool_returns_json_string(self, fake_transactions):
        """The @tool wrapper returns a JSON string."""
        repo = TransactionRepository(transactions=fake_transactions)
        service = TransactionService(repo)
        with patch(
            "src.tools.transaction_tool._get_service",
            return_value=service,
        ):
            result_str = get_account_transactions.invoke({
                "account_id": "ACCT_001",
                "lookback_days": 365,
            })

        parsed = json.loads(result_str)
        assert parsed["account_id"] == "ACCT_001"

    def test_tool_has_docstring(self):
        """The tool has a descriptive docstring for the agent."""
        assert get_account_transactions.description
        assert "transaction" in get_account_transactions.description.lower()
