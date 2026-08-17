"""Factory for the Investigation Agent.

The Investigation Agent calls deterministic tools (model analysis and
transaction retrieval) and produces an evidence-grounded draft report.
"""

import logging
import os

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel

from src.prompts.investigation_prompt import INVESTIGATION_SYSTEM_PROMPT
from src.schemas.investigation_report import InvestigationReport
from src.tools.model_analysis_tool import get_model_analysis
from src.tools.transaction_tool import get_account_transactions

logger = logging.getLogger(__name__)

# Extension point: add new tools here as they become available.
# For example, a typology retrieval tool could be added to this list
# once a typology knowledge base is implemented.
_INVESTIGATION_TOOLS = [
    get_model_analysis,
    get_account_transactions,
]


def create_investigation_agent(model: BaseChatModel | str | None = None):
    """Create the Investigation Agent graph.

    Parameters
    ----------
    model : BaseChatModel or str, optional
        A LangChain chat model instance or a model string identifier
        (e.g. "anthropic:claude-sonnet-4-5-20250929").
        If None, reads from the LLM_MODEL environment variable.

    Returns
    -------
    CompiledStateGraph
        A LangChain agent graph that accepts
        ``{"messages": [HumanMessage(...)]}`` and returns an AgentState
        with ``structured_response`` containing an InvestigationReport.
    """
    if model is None:
        model = os.environ.get("LLM_MODEL")
        if not model:
            raise ValueError(
                "No model provided. Pass a model argument or set the "
                "LLM_MODEL environment variable (e.g. 'anthropic:claude-sonnet-4-5-20250929')."
            )

    logger.info("Creating investigation agent with model=%s", model)

    return create_agent(
        model=model,
        tools=_INVESTIGATION_TOOLS,
        system_prompt=INVESTIGATION_SYSTEM_PROMPT,
        response_format=InvestigationReport,
        name="investigation_agent",
    )
