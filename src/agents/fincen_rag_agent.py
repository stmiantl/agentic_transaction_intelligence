"""Factory for the FinCEN RAG Agent.

The FinCEN RAG Agent retrieves and synthesizes context from official
FinCEN Financial Trend Analysis publications. It provides external
regulatory context — typologies, red flags, and SAR trends — to
support AML investigations.

It does NOT analyze case-specific data. Use it independently for
research or as an enrichment step in the investigation workflow.
"""

import logging
import os

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel

from src.prompts.fincen_rag_prompt import FINCEN_RAG_SYSTEM_PROMPT
from src.schemas.fincen_rag import FinCENRAGResult
from src.tools.fincen_retrieval_tool import query_fincen_knowledge

logger = logging.getLogger(__name__)

_FINCEN_RAG_TOOLS = [
    query_fincen_knowledge,
]


def create_fincen_rag_agent(model: BaseChatModel | str | None = None):
    """Create the FinCEN RAG Agent graph.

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
        with ``structured_response`` containing a FinCENRAGResult.
    """
    if model is None:
        model = os.environ.get("LLM_MODEL")
        if not model:
            raise ValueError(
                "No model provided. Pass a model argument or set the "
                "LLM_MODEL environment variable (e.g. 'anthropic:claude-sonnet-4-5-20250929')."
            )

    logger.info("Creating FinCEN RAG agent with model=%s", model)

    return create_agent(
        model=model,
        tools=_FINCEN_RAG_TOOLS,
        system_prompt=FINCEN_RAG_SYSTEM_PROMPT,
        response_format=FinCENRAGResult,
        name="fincen_rag_agent",
    )
