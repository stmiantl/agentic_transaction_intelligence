"""Pydantic schemas for transaction tool output."""

from pydantic import BaseModel, Field


class TransactionRecord(BaseModel):
    """A single transaction record."""

    timestamp: str = Field(description="Transaction timestamp")
    direction: str = Field(description="'incoming' or 'outgoing' relative to the queried account")
    counterparty_account: str = Field(description="The other account in the transaction")
    counterparty_bank: int = Field(description="Bank ID of the counterparty")
    amount_paid: float = Field(description="Amount sent")
    amount_received: float = Field(description="Amount received")
    payment_currency: str = Field(description="Currency of payment")
    receiving_currency: str = Field(description="Currency received")
    payment_format: str = Field(description="Payment method/format")
    is_laundering: int = Field(description="Ground-truth label (0 or 1)")


class TransactionSummary(BaseModel):
    """Deterministic aggregate statistics for an account's transactions."""

    total_incoming_amount: float = Field(default=0.0)
    total_outgoing_amount: float = Field(default=0.0)
    incoming_count: int = Field(default=0)
    outgoing_count: int = Field(default=0)
    unique_counterparties: int = Field(default=0)
    largest_transaction: float = Field(default=0.0)
    currency_count: int = Field(default=0)
    unique_payment_formats: list[str] = Field(default_factory=list)
    date_range_start: str | None = Field(default=None)
    date_range_end: str | None = Field(default=None)


class BehavioralFlag(BaseModel):
    """A deterministic behavioral observation with supporting evidence."""

    flag: str = Field(description="Machine-readable flag type")
    observation: str = Field(description="Human-readable description of the pattern")
    supporting_values: dict = Field(
        default_factory=dict,
        description="Numeric evidence supporting this flag",
    )


class TransactionAnalysisResult(BaseModel):
    """Structured output from the transaction analysis tool."""

    account_id: str = Field(description="The queried account identifier")
    lookback_days: int = Field(description="Number of days in the lookback window")
    total_matching_transactions: int = Field(
        description="Total transactions found in the window"
    )
    returned_transaction_count: int = Field(
        description="Number of transactions returned (may be capped by limit)"
    )
    summary: TransactionSummary = Field(description="Aggregate statistics")
    behavioral_observations: list[BehavioralFlag] = Field(
        default_factory=list,
        description="Deterministic behavioral patterns detected",
    )
    transactions: list[TransactionRecord] = Field(
        default_factory=list,
        description="Individual transaction records",
    )
