"""Loads transactions from the interim parquet dataset.

Pure data-access layer — no filtering, no business logic.
"""

import pandas as pd
from pathlib import Path


class TransactionRepository:
    """Read-only access to the full transaction dataset."""

    def __init__(self, transactions: pd.DataFrame = None, data_path=None):
        """
        Parameters
        ----------
        transactions : pd.DataFrame, optional
            Pre-loaded transaction dataframe.
        data_path : str or Path, optional
            Path to the interim parquet file.  Auto-detected if omitted.
        """
        if transactions is not None:
            self.transactions = transactions
        else:
            if data_path is None:
                base_dir = Path(__file__).resolve().parents[2]
                data_path = base_dir / "data" / "interim" / "hi_small_trans_interim.parquet"
            self.transactions = pd.read_parquet(data_path)
            self.transactions["Timestamp"] = pd.to_datetime(
                self.transactions["Timestamp"]
            )

    def get_account_transactions(self, account_id: str) -> pd.DataFrame:
        """Return every transaction where the account appears as sender OR receiver.

        Parameters
        ----------
        account_id : str
            The account identifier (matches From_Account or To_Account).

        Returns
        -------
        pd.DataFrame  — copy of matching rows, unsorted.
        """
        mask = (
            self.transactions["From_Account"].eq(account_id)
            | self.transactions["To_Account"].eq(account_id)
        )
        return self.transactions.loc[mask].copy()


_repo: TransactionRepository = None


def get_transaction_repository() -> TransactionRepository:
    """Singleton accessor — loads the dataset once."""
    global _repo
    if _repo is None:
        _repo = TransactionRepository()
    return _repo
