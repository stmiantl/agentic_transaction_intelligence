"""Factory for the Case Review Agent.

The Case Review Agent receives the investigation draft and the original
tool outputs, then checks every factual claim against the evidence.
It has no tools — it works purely from the context it receives.
"""

import logging
import os

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel

from src.prompts.review_prompt import REVIEW_SYSTEM_PROMPT
from src.schemas.review_report import CaseReviewReport

logger = logging.getLogger(__name__)


def create_case_review_agent(model: BaseChatModel | str | None = None):
    """Create the Case Review Agent graph.

    Parameters
    ----------
    model : BaseChatModel or str, optional
        A LangChain chat model instance or a model string identifier.
        If None, reads from the LLM_MODEL environment variable.

    Returns
    -------
    CompiledStateGraph
        A LangChain agent graph that accepts
        ``{"messages": [HumanMessage(...)]}`` and returns an AgentState
        with ``structured_response`` containing a CaseReviewReport.
    """
    if model is None:
        model = os.environ.get("LLM_MODEL")
        if not model:
            raise ValueError(
                "No model provided. Pass a model argument or set the "
                "LLM_MODEL environment variable (e.g. 'anthropic:claude-sonnet-4-5-20250929')."
            )

    logger.info("Creating case review agent with model=%s", model)

    return create_agent(
        model=model,
        tools=None,
        system_prompt=REVIEW_SYSTEM_PROMPT,
        response_format=CaseReviewReport,
        name="case_review_agent",
    )
