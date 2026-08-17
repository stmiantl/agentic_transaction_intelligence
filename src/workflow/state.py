"""Typed shared state for the investigation LangGraph workflow."""

from typing import TypedDict


class InvestigationState(TypedDict, total=False):
    """Shared state passed between all workflow nodes.

    Fields are populated progressively as the workflow executes:
    investigate → review → (revise → review)* → finalize.
    """

    # Input
    account_id: str
    user_request: str

    # Evidence from deterministic tools (preserved for review)
    model_evidence: dict | None
    transaction_evidence: dict | None

    # Agent outputs
    draft_report: dict | None
    review_report: dict | None
    final_report: dict | None

    # Control flow
    revision_count: int
    max_revisions: int
    status: str         # "investigating", "reviewing", "revising", "finalized", "failed"
    errors: list[str]

    # Optional data analysis (populated when Data Analysis Agent is used)
    data_analysis: dict | None
    analysis_plots: list[dict] | None

    # Optional FinCEN RAG context (populated when RAG enrichment is used)
    fincen_context: dict | None
    fincen_sources: list[dict] | None
    rag_used: bool
