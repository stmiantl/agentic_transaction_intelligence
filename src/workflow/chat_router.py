"""Chat routing and multi-agent orchestration for the Streamlit frontend.

Provides a router that selects which specialist agents to invoke for a
user's chat question, executes them, and synthesizes the results into
a single coherent response.

This does NOT use a compiled LangGraph — it uses the LLM with structured
output for routing and a simple orchestration function for execution.
The agents themselves are LangGraph-compiled agent graphs.

Includes a lightweight domain guard that rejects questions unrelated to
AML, fraud, financial crime, or this application before any expensive
agent or LLM call is made.
"""

import json
import logging
import os
import re
import time

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from src.observability import traceable, get_trace_config, sanitize_account_id
from src.schemas.chat_router import ChatRoute

logger = logging.getLogger(__name__)


# Domain guard

_DOMAIN_REJECT_MESSAGE = (
    "I can help with questions related to this AML/Fraud application, "
    "account and transaction analysis, model risk, FinCEN intelligence, "
    "and financial crime."
)

# Keywords that indicate the question is within domain.
_DOMAIN_KEYWORDS = [
    # AML / financial crime
    "aml", "anti-money", "money launder", "launder", "fraud",
    "suspicious", " sar ", "sars", "sar filing", "sar report",
    "bsa", "kyc", "cdd", "edd", "due diligence",
    "financial crime", "illicit", "terrorist financ",
    "sanctions", "compliance", "regulatory",
    "structur", "smurfing", "layering", "placement",
    "shell compan", "beneficial owner", "correspondent bank",
    "wire transfer", "swift", "offshore", "funnel account",
    "money mule", "trade-based", "hawala",
    # Application / model / data
    "account", "transaction", "risk score", "risk level",
    "shap", "model", "investigation", "investigate",
    "dataset", "data insight", "fincen", "payment",
    "wire", "ach", "check fraud", "currency",
    "bank", "alert", "typolog", "red flag",
    "score", "driver", "feature", "prediction",
    "threshold", "classifier", "gradient boost",
    "false positive", "false negative", "precision", "recall",
    "feature importance", "explainability", "waterfall",
    # Application features / UI
    "this app", "the app", "application", "dashboard",
    "agent", "copilot", "tool", "workflow",
    "risk intelligence", "data browser", "view data",
    "chart", "plot", "visualization", "metric",
    "data analysis", "dataset analysis",
    # Financial / banking
    "banking", "financial", "transfer",
    "deposit", "withdrawal",
    "transaction monitor", "batch process",
    "laundering rate", "fraud rate", "payment format",
]

# Patterns that strongly indicate out-of-scope questions.
_REJECT_PATTERNS = [
    re.compile(r"\b(recipe|cook|bake|ingredien)\b", re.I),
    re.compile(r"\b(weather|forecast|temperature|rain|sunny)\b", re.I),
    re.compile(r"\b(super bowl|world cup|nba|nfl|mlb|premier league|soccer|football game|baseball)\b", re.I),
    re.compile(r"\b(movie|tv show|netflix|spotify|playlist|song|album)\b", re.I),
    re.compile(r"\b(vacation|hotel|flight|trip to|travel to|visit\s+\w+\s+city|tour)\b", re.I),
    re.compile(r"\b(poem|haiku|limerick|sonnet|creative writ|dating profile|love letter)\b", re.I),
    re.compile(r"\b(quantum|photosynthesis|black hole|solar system|dinosaur|evolution)\b", re.I),
    re.compile(r"\b(video game|minecraft|fortnite|chess|sudoku)\b", re.I),
    re.compile(r"\b(president|election|who won|prime minister|politic)\b", re.I),
    re.compile(r"\b(lose weight|diet plan|exercise routine|workout|yoga)\b", re.I),
    re.compile(r"\b(horoscope|astrology|zodiac)\b", re.I),
    re.compile(r"\b(relationship advice|breakup|marriage)\b", re.I),
    re.compile(r"\bwrite (me |a )?(python |code |script )?(for |to )?(a )?(game|website|blog|app)\b", re.I),
    re.compile(r"\b(plan me|plan a|book a|recommend a).{0,20}(vacation|trip|restaurant|hotel)\b", re.I),
]

# Short follow-up patterns that rely on prior conversation context.
_FOLLOWUP_PATTERNS = [
    re.compile(r"^(why|how|what|which|where|when)\??$", re.I),
    re.compile(r"^(tell me more|explain|elaborate|go on|continue)\b", re.I),
    re.compile(r"\b(that (chart|score|result|driver|account|metric|number))\b", re.I),
    re.compile(r"\b(the (chart|score|result|driver|account|metric|number))\b", re.I),
    re.compile(r"^(can you|could you) explain\b", re.I),
    re.compile(r"\b(what does (it|that|this) mean)\b", re.I),
    re.compile(r"\b(the (first|second|third|top|bottom|last) (one|driver|factor|feature|insight))\b", re.I),
]


@traceable(run_type="chain", name="check_domain")
def check_domain(
    question: str,
    session_context: dict | None = None,
    chat_history: list[dict] | None = None,
) -> bool:
    """Return True if the question is within the AML/app domain.

    Runs fast deterministic checks only — no LLM call.

    The decision flow:
    1. Domain keywords present → allow
    2. Reject patterns matched → reject
    3. Follow-up with prior context → allow
    4. Short/ambiguous with active session context → allow
    5. Otherwise → reject
    """
    q = question.lower().strip()

    # 1. Any domain keyword → allow immediately
    if any(kw in q for kw in _DOMAIN_KEYWORDS):
        return True

    # Also allow if the question contains an account-ID-like pattern
    if _ACCOUNT_ID_PATTERN.search(question):
        return True

    # 2. Clear reject signals → reject
    if any(p.search(q) for p in _REJECT_PATTERNS):
        return False

    # 3. Follow-up referencing prior context
    has_context = bool(session_context) or bool(
        chat_history and len(chat_history) >= 2
    )
    if has_context and any(p.search(q) for p in _FOLLOWUP_PATTERNS):
        return True

    # 4. Very short message (< 8 words) with active session context
    #    — likely a follow-up even without explicit patterns
    if has_context and len(q.split()) < 8:
        return True

    # 5. Greetings / pleasantries — allow (harmless, keeps UX friendly)
    if re.match(r"^(hi|hello|hey|thanks|thank you|good morning|good evening)\b", q, re.I):
        return True

    # 6. Default: reject
    return False

ROUTER_SYSTEM_PROMPT = """\
You are a routing assistant for an AML (Anti-Money Laundering) intelligence platform.

Given a user question, decide which specialist agents are needed to answer it.

Available agents:
- **investigation**: For questions about a specific account's risk score, SHAP/model explanation, transactions, or case investigation. Requires an account ID.
- **data_analysis**: For questions about the overall dataset, feature distributions, fraud vs non-fraud comparisons, statistical patterns, or data quality.
- **fincen_intelligence**: For questions about FinCEN typologies, regulatory trends, red flags, SAR filing patterns, or external AML intelligence.

Rules:
1. Select ONLY agents whose information materially helps answer the question.
2. General knowledge questions (e.g. "What is SHAP?") need NO agents — return an empty list.
3. A question about a specific account's risk needs "investigation", not "data_analysis".
4. A question about overall dataset patterns needs "data_analysis", not "investigation".
5. A question about FinCEN/regulatory context needs "fincen_intelligence".
6. A question comparing an account to the dataset needs both "investigation" and "data_analysis".
7. A question connecting account activity to FinCEN typologies needs "investigation" and "fincen_intelligence".
8. Set requires_account_id=True ONLY if the question needs account-specific data.
9. Be conservative — agent calls cost time and API tokens.
"""

SYNTHESIS_SYSTEM_PROMPT = """\
You are an AML intelligence synthesis assistant. You have received outputs from
one or more specialist agents. Combine their findings into a single, coherent,
well-structured answer to the user's question.

Rules:
1. Clearly distinguish between CASE EVIDENCE (account-specific model scores,
   SHAP values, transactions) and EXTERNAL CONTEXT (FinCEN typologies, trends).
2. Clearly distinguish between DATASET EVIDENCE (overall statistics, distributions)
   and account-specific findings.
3. Do NOT claim that FinCEN context proves anything about a specific account.
4. Cite FinCEN sources by title and date when referencing them.
5. Do not invent numbers — use only what the agents provided.
6. Keep the response focused on the user's actual question.
7. Use clear formatting with headers and bullet points where appropriate.
8. If agents returned errors, acknowledge the limitation.
"""


def _get_model():
    """Get a chat model instance from the LLM_MODEL env var."""
    model_str = os.environ.get("LLM_MODEL", "")
    if not model_str:
        raise ValueError("LLM_MODEL environment variable is not set.")

    if ":" in model_str:
        provider, model_name = model_str.split(":", 1)
    else:
        raise ValueError(f"Invalid LLM_MODEL format: {model_str}. Expected 'provider:model-name'.")

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=model_name)
    elif provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=model_name)
    else:
        raise ValueError(f"Unsupported LLM provider: {provider}")


# Fast keyword-based router

_FINCEN_SIGNALS = [
    "fincen", "financial trend analysis", "bsa advisory",
    "regulatory trend", "sar filing pattern", "money laundering trend",
    "check fraud trend", "typolog",
]
_INVESTIGATION_PATTERN = re.compile(
    r"\b(investigat\w*|full\s+case|case\s+report|why\s+is\s+\w+\s+suspicious)\b", re.I,
)
_RISK_SIGNALS = [
    "risk score", "shap driv", "risk level", "model score",
    "risk driver", "how risky", "risk for account", "score for account",
    "risk assessment", "shap value", "shap explanation",
]
_DATA_SIGNALS = [
    "dataset", "data analysis", "fraud rate", "feature importance",
    "correlation", "outlier", "statistical", "data profil",
    "distribution of", "feature distribut",
]
_GENERAL_PATTERNS = [
    re.compile(r"^(what|who|how|why|when|where|explain|describe|define|tell me)\b", re.I),
    re.compile(r"^(hi|hello|hey|thanks|thank you|good morning|good evening)\b", re.I),
    re.compile(r"\b(mean|definition|concept|methodology|principle|important)\b", re.I),
]
_DATA_ANCHORS = [
    "account", "transaction data", "this account", "the dataset",
    "our data", "the data", "investigate", "fincen",
]
_ACCOUNT_ID_PATTERN = re.compile(r"\b[0-9A-F]{8,10}[0-9]?\b", re.I)


@traceable(run_type="chain", name="fast_route")
def fast_route(question: str, account_id: str | None = None) -> str | None:
    """Lightweight keyword-based router — no LLM call.

    Returns a route string or None if uncertain (fall back to LLM router).
    """
    q = question.lower().strip()

    # 1. FinCEN / regulatory
    if any(s in q for s in _FINCEN_SIGNALS):
        return "fincen_intelligence"

    # 2. Explicit investigation request
    if _INVESTIGATION_PATTERN.search(q):
        has_acct = account_id or _ACCOUNT_ID_PATTERN.search(question)
        if has_acct:
            return "investigation"

    # 3. Risk / model score queries
    if any(s in q for s in _RISK_SIGNALS):
        has_acct = account_id or _ACCOUNT_ID_PATTERN.search(question)
        if has_acct:
            return "risk_intelligence"

    # 4. Dataset analysis
    if any(s in q for s in _DATA_SIGNALS):
        return "data_analysis"

    # 5. General knowledge — LLM can answer without tools
    if any(p.search(q) for p in _GENERAL_PATTERNS):
        if not any(a in q for a in _DATA_ANCHORS):
            return "direct_llm"

    # Uncertain — fall back to LLM router
    return None


_DIRECT_LLM_SYSTEM = (
    "You are the conversational assistant for an AML and financial-crime "
    "investigation application.\n\n"
    "Your scope is limited to:\n"
    "- this application and its capabilities\n"
    "- AML and financial crime\n"
    "- fraud and transaction monitoring\n"
    "- accounts and transactions available through the application\n"
    "- risk models, model scores, and explainability (SHAP)\n"
    "- FinCEN intelligence\n"
    "- banking and financial-risk concepts relevant to the application\n\n"
    "Do not answer unrelated general-purpose questions. If a user asks an "
    "unrelated question, briefly state that you can only assist with "
    "AML/Fraud application and financial-crime-related topics.\n\n"
    "Do not invent account, transaction, model, or FinCEN information. "
    "If the question references prior conversation context or investigation "
    "results, use the provided context to give a relevant answer.\n\n"
    "Be concise and professional."
)


def direct_llm_response(
    question: str,
    chat_history: list[dict] | None = None,
    session_context: dict | None = None,
    model=None,
) -> str:
    """Answer a general knowledge question directly — no agent invocation."""
    model = model or _get_model()

    messages = [SystemMessage(content=_DIRECT_LLM_SYSTEM)]

    # Inject session context for follow-up questions
    if session_context:
        ctx_parts = []
        ri = session_context.get("risk_intelligence")
        if ri and isinstance(ri, dict):
            ctx_parts.append(
                f"Recent risk analysis: Account {ri.get('account_id')}, "
                f"risk score {ri.get('risk_score')}, risk level {ri.get('risk_level')}. "
                f"Top risk drivers: {', '.join(d.get('feature', '') for d in ri.get('top_risk_drivers', [])[:5])}."
            )
        inv = session_context.get("investigation_result")
        if inv and isinstance(inv, dict) and inv.get("final_report"):
            fr = inv["final_report"]
            ctx_parts.append(
                f"Recent investigation: Account {fr.get('account_id')}, "
                f"risk score {fr.get('risk_score')}. "
                f"Summary: {str(fr.get('executive_summary', ''))[:300]}"
            )
        if ctx_parts:
            messages.append(SystemMessage(
                content="Context from recent analyses:\n" + "\n".join(ctx_parts)
            ))

    # Add recent chat history for conversational continuity
    if chat_history:
        for msg in chat_history[-10:]:
            role = msg.get("role", "")
            content = msg.get("content", "")
            if role == "user":
                messages.append(HumanMessage(content=content))
            elif role == "assistant":
                messages.append(AIMessage(content=content))

    messages.append(HumanMessage(content=question))

    response = model.invoke(messages)
    return response.content


def route_chat_message(
    question: str,
    account_id: str | None = None,
    model=None,
) -> ChatRoute:
    """Use the LLM to determine which agents are needed for a question.

    Parameters
    ----------
    question : str
        The user's chat question.
    account_id : str or None
        Currently active account ID (provides context to the router).
    model : BaseChatModel, optional
        LLM to use for routing. If None, creates one from LLM_MODEL.

    Returns
    -------
    ChatRoute
        Routing decision with selected agents and account requirement.
    """
    if model is None:
        model = _get_model()

    context_note = ""
    if account_id:
        context_note = f"\n\nThe user currently has account '{account_id}' active in the investigation view."

    llm_with_structure = model.with_structured_output(ChatRoute)

    result = llm_with_structure.invoke([
        SystemMessage(content=ROUTER_SYSTEM_PROMPT),
        HumanMessage(content=f"User question: {question}{context_note}"),
    ])

    logger.info(
        "Routed to agents=%s, requires_account=%s, rationale=%s",
        result.agents, result.requires_account_id, result.rationale,
    )
    return result


@traceable(run_type="chain", name="execute_chat")
def execute_chat(
    question: str,
    route: ChatRoute,
    account_id: str | None = None,
    chat_history: list[dict] | None = None,
    model=None,
) -> str:
    """Execute the routed agents and synthesize a response.

    Parameters
    ----------
    question : str
        The user's chat question.
    route : ChatRoute
        Routing decision from route_chat_message().
    account_id : str or None
        Account ID for investigation queries.
    chat_history : list[dict], optional
        Recent chat history for context.
    model : BaseChatModel, optional
        LLM for synthesis. If None, creates one from LLM_MODEL.

    Returns
    -------
    str
        The synthesized response text.
    """
    if model is None:
        model = _get_model()

    agents_selected = route.agents

    # No agents needed — direct LLM answer
    if not agents_selected:
        response = model.invoke([
            SystemMessage(content=_DIRECT_LLM_SYSTEM),
            HumanMessage(content=question),
        ])
        return response.content

    # Check account requirement
    if route.requires_account_id and not account_id:
        return (
            "This question requires a specific account ID, but none is currently "
            "active. Please investigate an account first using the **Investigate Account** "
            "button, or specify an account ID in your question."
        )

    # Execute selected agents
    agent_outputs: dict[str, str] = {}

    for agent_name in agents_selected:
        try:
            output = _invoke_agent(agent_name, question, account_id)
            agent_outputs[agent_name] = output
        except Exception as exc:
            logger.exception("Agent %s failed", agent_name)
            agent_outputs[agent_name] = f"Error: {exc}"

    # Single agent, no synthesis needed for simple cases
    if len(agent_outputs) == 1 and not any("Error:" in v for v in agent_outputs.values()):
        agent_name = list(agent_outputs.keys())[0]
        output = agent_outputs[agent_name]
        # For single-agent responses, still use synthesis for formatting
        # but with simpler context
        return _synthesize(question, agent_outputs, model)

    # Multiple agents or errors — synthesize
    return _synthesize(question, agent_outputs, model)


@traceable(run_type="chain", name="invoke_agent")
def _invoke_agent(agent_name: str, question: str, account_id: str | None) -> str:
    """Invoke a single specialist agent and return its output as a string."""

    if agent_name == "investigation":
        if not account_id:
            return "No account ID provided for investigation."

        from src.workflow.graph import build_investigation_graph

        graph = build_investigation_graph(max_revisions=1)
        state = {
            "account_id": account_id,
            "user_request": question,
            "revision_count": 0,
            "max_revisions": 1,
            "errors": [],
            "status": "starting",
        }
        trace_config = get_trace_config(
            run_name=f"chat_investigation:{sanitize_account_id(account_id)}",
            tags=["chat", "investigation"],
            metadata={"account_id_hash": sanitize_account_id(account_id)},
        )
        final_state = graph.invoke(state, config=trace_config)
        report = final_state.get("final_report", {})
        return json.dumps(report, indent=2, default=str)

    elif agent_name == "data_analysis":
        from langchain_core.messages import HumanMessage as HM
        from src.agents.data_analysis_agent import create_data_analysis_agent
        from src.tools.data_analysis_tools import reset_run_id

        reset_run_id()
        agent = create_data_analysis_agent()
        user_msg = (
            f"Analyze the transaction dataset to answer this question: {question}\n\n"
            f"Start by profiling the dataset, then run analyses relevant to the question. "
            f"Ground all findings in tool evidence."
        )
        da_config = get_trace_config(
            run_name="chat_data_analysis",
            tags=["chat", "data_analysis"],
        )
        result = agent.invoke({"messages": [HM(content=user_msg)]}, config=da_config)
        analysis = result.get("structured_response")
        if analysis:
            return json.dumps(analysis.model_dump(), indent=2, default=str)
        return "Data analysis agent returned no structured response."

    elif agent_name == "fincen_intelligence":
        from langchain_core.messages import HumanMessage as HM
        from src.agents.fincen_rag_agent import create_fincen_rag_agent

        agent = create_fincen_rag_agent()
        user_msg = (
            f"Research the following using the FinCEN knowledge base:\n\n{question}\n\n"
            f"Search for relevant FinCEN reports, then synthesize findings with citations."
        )
        fincen_config = get_trace_config(
            run_name="chat_fincen_rag",
            tags=["chat", "fincen_rag"],
        )
        result = agent.invoke({"messages": [HM(content=user_msg)]}, config=fincen_config)
        analysis = result.get("structured_response")
        if analysis:
            return json.dumps(analysis.model_dump(), indent=2, default=str)
        return "FinCEN RAG agent returned no structured response."

    else:
        return f"Unknown agent: {agent_name}"


def _synthesize(question: str, agent_outputs: dict[str, str], model) -> str:
    """Combine multiple agent outputs into a single coherent response."""
    parts = [f"## User Question\n{question}\n"]

    label_map = {
        "investigation": "CASE EVIDENCE (Investigation Agent)",
        "data_analysis": "DATASET EVIDENCE (Data Analysis Agent)",
        "fincen_intelligence": "EXTERNAL FINCEN CONTEXT (FinCEN Intelligence Agent)",
    }

    for agent_name, output in agent_outputs.items():
        label = label_map.get(agent_name, agent_name)
        parts.append(f"## {label}\n```\n{output}\n```\n")

    combined = "\n".join(parts)

    response = model.invoke([
        SystemMessage(content=SYNTHESIS_SYSTEM_PROMPT),
        HumanMessage(content=combined),
    ])
    return response.content
