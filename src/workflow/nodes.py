"""LangGraph node functions for the investigation workflow.

Each node receives the full InvestigationState and returns a partial
state update dict.  Tool calls and agent invocations happen here.
"""

import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig

from src.agents.investigation_agent import create_investigation_agent
from src.agents.case_review_agent import create_case_review_agent
from src.observability import traceable, get_trace_config, sanitize_account_id
from src.tools.model_analysis_tool import _build_model_analysis
from src.tools.transaction_tool import _build_account_transactions
from src.workflow.state import InvestigationState

logger = logging.getLogger(__name__)


# Cache agent graphs so they aren't rebuilt on every node call
_investigation_agent = None
_review_agent = None


def _get_investigation_agent(model=None):
    global _investigation_agent
    if _investigation_agent is None:
        _investigation_agent = create_investigation_agent(model)
    return _investigation_agent


def _get_review_agent(model=None):
    global _review_agent
    if _review_agent is None:
        _review_agent = create_case_review_agent(model)
    return _review_agent


def reset_agent_cache():
    """Clear cached agents (useful for testing with different models)."""
    global _investigation_agent, _review_agent
    _investigation_agent = None
    _review_agent = None


def gather_evidence(state: InvestigationState, config: RunnableConfig = None) -> dict:
    """Run deterministic tools to collect model and transaction evidence.

    Runs model analysis and transaction retrieval concurrently for speed.
    """
    account_id = state["account_id"]
    errors = list(state.get("errors", []))

    model_evidence = None
    transaction_evidence = None

    t0 = time.perf_counter()

    with ThreadPoolExecutor(max_workers=2) as executor:
        model_future = executor.submit(
            _build_model_analysis, account_id, False,
        )
        txn_future = executor.submit(
            _build_account_transactions, account_id,
        )

        try:
            model_evidence = model_future.result()
        except Exception as exc:
            msg = f"Model analysis failed: {exc}"
            logger.error(msg)
            errors.append(msg)

        try:
            transaction_evidence = txn_future.result()
        except Exception as exc:
            msg = f"Transaction retrieval failed: {exc}"
            logger.error(msg)
            errors.append(msg)

    elapsed = time.perf_counter() - t0
    logger.info("gather_evidence: %.3fs (concurrent)", elapsed)

    if model_evidence is None and transaction_evidence is None:
        return {
            "model_evidence": None,
            "transaction_evidence": None,
            "status": "failed",
            "errors": errors,
        }

    return {
        "model_evidence": model_evidence,
        "transaction_evidence": transaction_evidence,
        "status": "investigating",
        "errors": errors,
    }


def investigate(state: InvestigationState, config: RunnableConfig = None) -> dict:
    """Invoke the Investigation Agent to produce a draft report.

    The agent receives the pre-gathered evidence in its prompt so it
    can use its tools for verification but already has the data.
    """
    account_id = state["account_id"]
    model_evidence = state.get("model_evidence")
    transaction_evidence = state.get("transaction_evidence")
    errors = list(state.get("errors", []))

    # Build the user message with pre-gathered evidence
    parts = [f"Investigate account {account_id}."]
    if model_evidence:
        parts.append(
            f"\n\n## Pre-gathered model evidence\n```json\n"
            f"{json.dumps(model_evidence, indent=2, default=str)}\n```"
        )
    if transaction_evidence:
        parts.append(
            f"\n\n## Pre-gathered transaction evidence\n```json\n"
            f"{json.dumps(transaction_evidence, indent=2, default=str)}\n```"
        )
    if errors:
        parts.append(
            f"\n\n## Evidence gathering errors\n"
            + "\n".join(f"- {e}" for e in errors)
        )

    user_message = "\n".join(parts)

    t0 = time.perf_counter()
    try:
        agent = _get_investigation_agent()
        agent_config = get_trace_config(
            run_name=f"investigation_agent:{sanitize_account_id(account_id)}",
            tags=["investigation", "agent"],
            metadata={"account_id_hash": sanitize_account_id(account_id)},
        )
        result = agent.invoke(
            {"messages": [HumanMessage(content=user_message)]},
            config=agent_config,
        )
        report = result.get("structured_response")
        if report is None:
            raise RuntimeError("Investigation agent returned no structured_response")
        draft = report.model_dump()
    except Exception as exc:
        logger.exception("Investigation agent failed")
        errors.append(f"Investigation agent error: {exc}")
        return {"status": "failed", "errors": errors}

    logger.info("investigate node: %.3fs", time.perf_counter() - t0)
    return {
        "draft_report": draft,
        "status": "reviewing",
    }


def review(state: InvestigationState, config: RunnableConfig = None) -> dict:
    """Invoke the Case Review Agent to validate the draft."""
    draft = state.get("draft_report")
    model_evidence = state.get("model_evidence")
    transaction_evidence = state.get("transaction_evidence")
    revision_count = state.get("revision_count", 0)
    errors = list(state.get("errors", []))

    review_message = (
        f"## Draft investigation report (revision {revision_count})\n"
        f"```json\n{json.dumps(draft, indent=2, default=str)}\n```\n\n"
        f"## Original model analysis tool output\n"
        f"```json\n{json.dumps(model_evidence, indent=2, default=str)}\n```\n\n"
        f"## Original transaction tool output\n"
        f"```json\n{json.dumps(transaction_evidence, indent=2, default=str)}\n```\n\n"
        f"Compare the draft against the tool outputs and return your review."
    )

    t0 = time.perf_counter()
    try:
        agent = _get_review_agent()
        account_id = state["account_id"]
        agent_config = get_trace_config(
            run_name=f"review_agent:{sanitize_account_id(account_id)}",
            tags=["review", "agent"],
            metadata={
                "account_id_hash": sanitize_account_id(account_id),
                "revision_count": revision_count,
            },
        )
        result = agent.invoke(
            {"messages": [HumanMessage(content=review_message)]},
            config=agent_config,
        )
        review_report = result.get("structured_response")
        if review_report is None:
            raise RuntimeError("Review agent returned no structured_response")
        review_dict = review_report.model_dump()
    except Exception as exc:
        logger.exception("Review agent failed")
        errors.append(f"Review agent error: {exc}")
        return {"status": "failed", "errors": errors}

    logger.info("review node: %.3fs", time.perf_counter() - t0)
    return {
        "review_report": review_dict,
    }


def revise(state: InvestigationState, config: RunnableConfig = None) -> dict:
    """Re-invoke the Investigation Agent with review corrections.

    Provides the previous draft, the review feedback, and the original
    evidence so the agent can correct without re-running tools.
    """
    draft = state.get("draft_report")
    review_report = state.get("review_report", {})
    model_evidence = state.get("model_evidence")
    transaction_evidence = state.get("transaction_evidence")
    revision_count = state.get("revision_count", 0)
    errors = list(state.get("errors", []))

    corrections = review_report.get("required_corrections", [])
    corrections_text = "\n".join(f"- {c}" for c in corrections)

    account_id = state["account_id"]
    revision_message = (
        f"Your previous draft for account {account_id} requires revision.\n\n"
        f"## Required corrections\n{corrections_text}\n\n"
        f"## Reviewer summary\n{review_report.get('reviewer_summary', '')}\n\n"
        f"## Your previous draft\n```json\n{json.dumps(draft, indent=2, default=str)}\n```\n\n"
        f"## Original model evidence\n```json\n{json.dumps(model_evidence, indent=2, default=str)}\n```\n\n"
        f"## Original transaction evidence\n```json\n{json.dumps(transaction_evidence, indent=2, default=str)}\n```\n\n"
        f"Address every correction and return the revised InvestigationReport."
    )

    try:
        agent = _get_investigation_agent()
        agent_config = get_trace_config(
            run_name=f"revision_agent:{sanitize_account_id(account_id)}",
            tags=["investigation", "revision", "agent"],
            metadata={
                "account_id_hash": sanitize_account_id(account_id),
                "revision_count": revision_count + 1,
            },
        )
        result = agent.invoke(
            {"messages": [HumanMessage(content=revision_message)]},
            config=agent_config,
        )
        report = result.get("structured_response")
        if report is None:
            raise RuntimeError("Revision agent returned no structured_response")
        revised = report.model_dump()
    except Exception as exc:
        logger.exception("Revision failed")
        errors.append(f"Revision error: {exc}")
        return {"status": "failed", "errors": errors}

    return {
        "draft_report": revised,
        "revision_count": revision_count + 1,
        "status": "reviewing",
    }


def finalize(state: InvestigationState) -> dict:
    """Package the approved draft as the final report."""
    draft = state.get("draft_report", {})
    review = state.get("review_report")

    final = dict(draft)
    final["review_status"] = "approved"
    if review:
        final["grounding_score"] = review.get("grounding_score")

    return {
        "final_report": final,
        "status": "finalized",
    }


def finalize_with_warnings(state: InvestigationState) -> dict:
    """Finalize after max revisions with unresolved review warnings."""
    draft = state.get("draft_report", {})
    review = state.get("review_report", {})

    final = dict(draft)
    final["review_status"] = "accepted_with_warnings"
    final["grounding_score"] = review.get("grounding_score")
    final["unresolved_issues"] = review.get("required_corrections", [])

    errors = list(state.get("errors", []))
    errors.append(
        f"Report finalized with unresolved review issues after "
        f"{state.get('revision_count', 0)} revision(s)."
    )

    return {
        "final_report": final,
        "status": "finalized",
        "errors": errors,
    }
