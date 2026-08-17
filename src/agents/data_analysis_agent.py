"""Factory for the Data Analysis Agent.

The Data Analysis Agent autonomously explores a dataset using controlled
analysis tools and produces an evidence-grounded set of insights.
It has no access to arbitrary code execution — all calculations are
performed by deterministic tool functions.
"""

import logging
import os

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel

from src.prompts.data_analysis_prompt import DATA_ANALYSIS_SYSTEM_PROMPT
from src.schemas.data_analysis import DataAnalysisResult
from src.tools.data_analysis_tools import (
    dataset_profile,
    numeric_summary,
    categorical_summary,
    correlation_analysis,
    target_comparison,
    outlier_analysis,
    generate_visualization,
)

logger = logging.getLogger(__name__)

_DATA_ANALYSIS_TOOLS = [
    dataset_profile,
    numeric_summary,
    categorical_summary,
    correlation_analysis,
    target_comparison,
    outlier_analysis,
    generate_visualization,
]


def create_data_analysis_agent(model: BaseChatModel | str | None = None):
    """Create the Data Analysis Agent graph.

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
        with ``structured_response`` containing a DataAnalysisResult.
    """
    if model is None:
        model = os.environ.get("LLM_MODEL")
        if not model:
            raise ValueError(
                "No model provided. Pass a model argument or set the "
                "LLM_MODEL environment variable (e.g. 'anthropic:claude-sonnet-4-5-20250929')."
            )

    logger.info("Creating data analysis agent with model=%s", model)

    return create_agent(
        model=model,
        tools=_DATA_ANALYSIS_TOOLS,
        system_prompt=DATA_ANALYSIS_SYSTEM_PROMPT,
        response_format=DataAnalysisResult,
        name="data_analysis_agent",
    )
