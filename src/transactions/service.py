"""Applies date filtering, direction labelling, and sorting to raw transactions.

Business logic for retrieving a usable transaction window.
"""

from datetime import timedelta

import pandas as pd

from src.transactions.repository import TransactionRepository


class TransactionService:
    """Retrieves and prepares transaction records for an account."""

    def __init__(self, repository: TransactionRepository):
        self.repository = repository

    def get_recent_transactions(
        self,
        account_id: str,
        as_of_date: pd.Timestamp = None,
        lookback_days: int = 90,
        limit: int = 100,
    ) -> pd.DataFrame:
        """Return recent transactions with direction labels.

        Parameters
        ----------
        account_id : str
            The account to look up.
        as_of_date : pd.Timestamp, optional
            End of the lookback window.  Defaults to the latest
            transaction timestamp in the dataset.
        lookback_days : int
            How many days back from as_of_date to include.
        limit : int
            Maximum number of transactions to return.

        Returns
        -------
        pd.DataFrame with columns: Timestamp, direction, counterparty_account,
        counterparty_bank, Amount_Paid, Amount_Received, Payment_Currency,
        Receiving_Currency, Payment_Format, Is_Laundering, From_Bank, To_Bank,
        From_Account, To_Account.
        """
        transactions = self.repository.get_account_transactions(account_id)

        if transactions.empty:
            return transactions

        if as_of_date is None:
            as_of_date = transactions["Timestamp"].max()
        as_of_date = pd.Timestamp(as_of_date)

        start_date = as_of_date - timedelta(days=lookback_days)

        transactions = transactions[
            transactions["Timestamp"].between(start_date, as_of_date, inclusive="both")
        ].copy()

        if transactions.empty:
            return transactions

        # Label direction relative to the account
        transactions["direction"] = transactions.apply(
            lambda row: (
                "outgoing" if row["From_Account"] == account_id else "incoming"
            ),
            axis=1,
        )

        # Identify the counterparty
        transactions["counterparty_account"] = transactions.apply(
            lambda row: (
                row["To_Account"]
                if row["From_Account"] == account_id
                else row["From_Account"]
            ),
            axis=1,
        )
        transactions["counterparty_bank"] = transactions.apply(
            lambda row: (
                row["To_Bank"]
                if row["From_Account"] == account_id
                else row["From_Bank"]
            ),
            axis=1,
        )

        return (
            transactions
            .sort_values("Timestamp", ascending=False)
            .head(limit)
            .reset_index(drop=True)
        )
