"""Compiles the investigation LangGraph workflow.

Workflow:
    START → gather_evidence → investigate → review
        → finalize              (if approved)
        → revise → review       (if revision needed, budget remains)
        → finalize_with_warnings (if max revisions reached)
    → END
"""

import logging

from langgraph.graph import StateGraph, START, END

from src.workflow.state import InvestigationState
from src.workflow.nodes import (
    gather_evidence,
    investigate,
    review,
    revise,
    finalize,
    finalize_with_warnings,
)
from src.workflow.routing import after_gather, after_review

logger = logging.getLogger(__name__)


def build_investigation_graph(max_revisions: int = 1):
    """Build and compile the investigation workflow graph.

    Parameters
    ----------
    max_revisions : int
        Maximum number of revision cycles before forcing finalization.

    Returns
    -------
    CompiledStateGraph
        Ready to invoke with:
        ``graph.invoke({"account_id": "...", "user_request": "...",
                        "revision_count": 0, "max_revisions": 2,
                        "errors": [], "status": "starting"})``
    """
    builder = StateGraph(InvestigationState)

    # Add nodes
    builder.add_node("gather_evidence", gather_evidence)
    builder.add_node("investigate", investigate)
    builder.add_node("review", review)
    builder.add_node("revise", revise)
    builder.add_node("finalize", finalize)
    builder.add_node("finalize_with_warnings", finalize_with_warnings)

    # Edges
    builder.add_edge(START, "gather_evidence")
    builder.add_conditional_edges("gather_evidence", after_gather)
    builder.add_edge("investigate", "review")
    builder.add_conditional_edges("review", after_review)
    builder.add_edge("revise", "review")
    builder.add_edge("finalize", END)
    builder.add_edge("finalize_with_warnings", END)

    graph = builder.compile()
    logger.info("Investigation graph compiled (max_revisions=%d)", max_revisions)
    return graph
