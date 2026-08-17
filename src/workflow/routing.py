"""Conditional routing logic for the investigation LangGraph workflow."""

from src.workflow.state import InvestigationState


def after_gather(state: InvestigationState) -> str:
    """Route after evidence gathering.

    Returns 'investigate' if evidence was collected, 'failed' otherwise.
    """
    if state.get("status") == "failed":
        return "finalize_with_warnings"
    return "investigate"


def after_review(state: InvestigationState) -> str:
    """Route after the review node.

    Returns:
        'finalize'              — review approved the draft
        'revise'                — revision needed and budget remains
        'finalize_with_warnings' — revision needed but max revisions reached
    """
    review = state.get("review_report", {})
    status = review.get("review_status", "revision_required")

    if status == "approved":
        return "finalize"

    revision_count = state.get("revision_count", 0)
    max_revisions = state.get("max_revisions", 2)

    if revision_count < max_revisions:
        return "revise"

    return "finalize_with_warnings"
