"""Application service layer for the Streamlit frontend.

Delegates all business logic to existing backend modules.
The frontend calls these methods and displays results.
"""

import json
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from src.observability import traceable, get_trace_config, sanitize_account_id

logger = logging.getLogger(__name__)

MAX_FINCEN_AGE = timedelta(days=7)
MAX_CHAT_HISTORY = 20


@dataclass
class FinCENKnowledgeStatus:
    """Status of the FinCEN knowledge base."""

    last_successful_sync: datetime | None
    documents_indexed: int
    is_fresh: bool
    document_urls: list[str]


@dataclass
class SystemStatus:
    """Overall system readiness."""

    model_loaded: bool
    dataset_ready: bool
    fincen_kb_ready: bool
    last_fincen_sync: datetime | None
    model_error: str | None = None
    dataset_error: str | None = None


class AMLApplicationService:
    """Facade over the backend agents, tools, and workflows."""

    _project_root = Path(__file__).resolve().parents[2]
    _fincen_dir = _project_root / "data" / "vectorstore" / "fincen"

    def _read_fincen_files(self) -> tuple[dict, dict]:
        """Read FinCEN status directly from JSON files (no heavy imports).

        Returns (hash_registry, sync_metadata).
        """
        registry = {}
        hash_path = self._fincen_dir / "ingested_hashes.json"
        if hash_path.exists():
            with open(hash_path, "r") as f:
                registry = json.load(f)

        sync_meta = {}
        meta_path = self._fincen_dir / "sync_metadata.json"
        if meta_path.exists():
            with open(meta_path, "r") as f:
                sync_meta = json.load(f)

        return registry, sync_meta

    def get_system_status(self) -> SystemStatus:
        """Check readiness of all backend components.

        Uses file-existence checks (no heavy imports) so the page
        renders instantly on startup.
        """
        model_loaded = False
        model_error = None
        dataset_ready = False
        dataset_error = None

        try:
            model_dir = self._project_root / "models"
            joblib_files = list(model_dir.glob("*_fraud_model.joblib"))
            if joblib_files:
                model_loaded = True
            else:
                model_error = "Model file not found. Run notebook 3 first."
        except Exception as exc:
            model_error = str(exc)

        try:
            data_path = self._project_root / "data" / "interim" / "hi_small_trans_interim.parquet"
            dataset_ready = data_path.exists()
            if not dataset_ready:
                dataset_error = "Dataset file not found. Run notebook 1 first."
        except Exception as exc:
            dataset_error = str(exc)

        fincen_status = self.get_fincen_status()

        return SystemStatus(
            model_loaded=model_loaded,
            dataset_ready=dataset_ready,
            fincen_kb_ready=fincen_status.documents_indexed > 0,
            last_fincen_sync=fincen_status.last_successful_sync,
            model_error=model_error,
            dataset_error=dataset_error,
        )

    def get_fincen_status(self) -> FinCENKnowledgeStatus:
        """Get FinCEN knowledge base status with freshness check.

        Reads JSON files directly to avoid importing heavy RAG modules
        (chromadb, openai, pypdf) on every page load.
        """
        registry, sync_meta = self._read_fincen_files()

        last_sync = None
        ts = sync_meta.get("last_sync_timestamp")
        if ts:
            last_sync = datetime.fromisoformat(ts)

        is_fresh = False
        if last_sync is not None:
            age = datetime.now(timezone.utc) - last_sync
            is_fresh = age <= MAX_FINCEN_AGE

        return FinCENKnowledgeStatus(
            last_successful_sync=last_sync,
            documents_indexed=len(registry),
            is_fresh=is_fresh,
            document_urls=list(registry.keys()),
        )

    def ensure_fincen_fresh(self, force: bool = False) -> dict:
        """Ensure FinCEN knowledge base is fresh, syncing if needed.

        Returns
        -------
        dict
            Keys: 'action' ('skipped' or 'synced'), 'status' (FinCENKnowledgeStatus),
            'sync_result' (IngestResult dict if synced), 'error' (str if failed).
        """
        status = self.get_fincen_status()

        if not force and status.is_fresh:
            return {
                "action": "skipped",
                "status": status,
                "sync_result": None,
                "error": None,
            }

        # Need to sync
        try:
            from src.rag.ingest import ingest_fincen_reports
            from src.rag.vectorstore import reset_vectorstore

            reset_vectorstore()
            result = ingest_fincen_reports(force=force)

            # Refresh status after sync
            status = self.get_fincen_status()

            return {
                "action": "synced",
                "status": status,
                "sync_result": result.to_dict(),
                "error": None,
            }
        except Exception as exc:
            logger.exception("FinCEN sync failed")
            # Return existing status — don't discard existing KB
            return {
                "action": "failed",
                "status": status,
                "sync_result": None,
                "error": str(exc),
            }

    @traceable(run_type="chain", name="get_fincen_trends")
    def get_fincen_trends(self) -> dict:
        """Get latest FinCEN trends via the RAG agent.

        Returns
        -------
        dict
            Keys: 'report' (FinCENRAGResult dict), 'status' (FinCENKnowledgeStatus),
            'error' (str or None).
        """
        from langchain_core.messages import HumanMessage
        from src.agents.fincen_rag_agent import create_fincen_rag_agent

        try:
            agent = create_fincen_rag_agent()
            fincen_config = get_trace_config(
                run_name="fincen_trends",
                tags=["fincen_rag", "trends"],
            )
            result = agent.invoke(
                {"messages": [HumanMessage(content=(
                    "Provide a comprehensive summary of the latest and most important "
                    "trends from the FinCEN Financial Trend Analysis reports in the "
                    "knowledge base. Prioritize the most recent publications. "
                    "Cover key typologies, emerging red flags, and notable statistics."
                ))]},
                config=fincen_config,
            )

            analysis = result.get("structured_response")
            if analysis is None:
                return {"report": None, "error": "Agent returned no structured response."}

            return {
                "report": analysis.model_dump(),
                "status": self.get_fincen_status(),
                "error": None,
            }
        except Exception as exc:
            logger.exception("FinCEN trends query failed")
            return {"report": None, "status": self.get_fincen_status(), "error": str(exc)}

    def validate_account_id(self, account_id: str) -> tuple[bool, str]:
        """Validate that an account ID exists in the dataset.

        Returns (is_valid, error_message).
        """
        if not account_id or not account_id.strip():
            return False, "Please enter an Account ID."

        account_id = account_id.strip()

        try:
            from src.models.loader import get_model_components
            from src.models.inference import get_account_data

            components = get_model_components()
            get_account_data(account_id, components)
            return True, ""
        except ValueError as exc:
            return False, f"Account '{account_id}' not found in the dataset."
        except FileNotFoundError:
            return False, "Model artifacts not loaded. Cannot validate account."
        except Exception as exc:
            return False, f"Validation error: {exc}"

    @traceable(run_type="chain", name="investigate_account")
    def investigate_account(self, account_id: str, max_revisions: int = 1) -> dict:
        """Run the full investigation workflow for an account.

        Returns
        -------
        dict
            The final LangGraph state dict with final_report, status, errors, etc.
        """
        from src.workflow.graph import build_investigation_graph

        graph = build_investigation_graph(max_revisions=max_revisions)
        initial_state = {
            "account_id": account_id,
            "user_request": f"Investigate account {account_id}",
            "revision_count": 0,
            "max_revisions": max_revisions,
            "errors": [],
            "status": "starting",
        }

        trace_config = get_trace_config(
            run_name=f"investigate:{sanitize_account_id(account_id)}",
            tags=["investigation", "workflow"],
            metadata={
                "account_id_hash": sanitize_account_id(account_id),
                "max_revisions": max_revisions,
            },
        )
        final_state = graph.invoke(initial_state, config=trace_config)
        return dict(final_state)

    @traceable(run_type="chain", name="analyze_dataset")
    def analyze_dataset(self, question: str | None = None) -> dict:
        """Run the Data Analysis Agent.

        Returns
        -------
        dict
            Keys: 'report' (DataAnalysisResult dict), 'output_dir' (str), 'error' (str or None).
        """
        from langchain_core.messages import HumanMessage
        from src.agents.data_analysis_agent import create_data_analysis_agent
        from src.tools.data_analysis_tools import reset_run_id, _get_output_dir

        reset_run_id()

        try:
            agent = create_data_analysis_agent()

            if question:
                user_message = (
                    f"Analyze the transaction dataset and focus on this question: "
                    f"{question}\n\n"
                    f"Start by profiling the dataset, then run analyses relevant "
                    f"to the question. Generate visualizations for key findings. "
                    f"Ground all findings in tool evidence."
                )
            else:
                user_message = (
                    "Perform an exploratory analysis of the transaction dataset. "
                    "Start by profiling the dataset, then identify the most important "
                    "patterns, especially those relevant to fraud detection. "
                    "Generate visualizations for your key findings."
                )

            da_config = get_trace_config(
                run_name="dataset_analysis",
                tags=["data_analysis"],
            )
            result = agent.invoke(
                {"messages": [HumanMessage(content=user_message)]},
                config=da_config,
            )
            analysis = result.get("structured_response")

            if analysis is None:
                return {"report": None, "output_dir": None, "error": "Agent returned no structured response."}

            output_dir = str(_get_output_dir())
            return {
                "report": analysis.model_dump(),
                "output_dir": output_dir,
                "error": None,
            }
        except Exception as exc:
            logger.exception("Dataset analysis failed")
            return {"report": None, "output_dir": None, "error": str(exc)}

    @traceable(run_type="chain", name="get_risk_intelligence")
    def get_risk_intelligence(self, account_id: str) -> dict:
        """Get fast model risk assessment — no LLM calls.

        Uses pre-computed scores when available. Only computes SHAP
        explanation for the highest-risk transaction.

        Returns
        -------
        dict
            Merged score + SHAP results with timing breakdown.
        """
        timings = {}
        t0 = time.perf_counter()

        from src.models.loader import get_model_components
        from src.models.inference import get_account_data, score_account
        from src.models.explainability import get_local_shap_explanation

        t1 = time.perf_counter()
        timings["imports"] = round(t1 - t0, 3)

        components = get_model_components()
        t2 = time.perf_counter()
        timings["model_load"] = round(t2 - t1, 3)

        X_acct, meta_acct = get_account_data(account_id, components)
        t3 = time.perf_counter()
        timings["account_lookup"] = round(t3 - t2, 3)

        score_result = score_account(account_id, components, X_acct, meta_acct)
        t4 = time.perf_counter()
        timings["scoring"] = round(t4 - t3, 3)

        shap_result = get_local_shap_explanation(
            X_acct, components,
            transaction_idx=score_result["top_transaction_idx"],
        )
        shap_result.pop("_shap_values", None)
        t5 = time.perf_counter()
        timings["shap"] = round(t5 - t4, 3)

        timings["total"] = round(t5 - t0, 3)

        logger.info(
            "Risk Intelligence: account=%s, score=%.4f, level=%s, total=%.3fs",
            account_id, score_result.get("risk_score", 0),
            score_result.get("risk_level", "unknown"), timings["total"],
        )

        return {**score_result, **shap_result, "timings": timings, "error": None}

    @staticmethod
    def _format_risk_chat_response(result: dict) -> str:
        """Format risk intelligence as a chat-friendly message."""
        lines = [
            f"**Risk Intelligence for Account {result['account_id']}**\n",
            f"- **Risk Score:** {result['risk_score']:.4f}",
            f"- **Risk Level:** {result['risk_level'].upper()}",
            f"- **Score Source:** {result['score_source']}",
            f"- **Transactions Analyzed:** {result['n_transactions']}",
        ]
        drivers = result.get("top_risk_drivers", [])
        if drivers:
            lines.append("\n**Top Risk Drivers:**")
            for d in drivers[:5]:
                lines.append(f"- {d['feature']}: {d['shap_value']:+.4f}")
        mitigating = result.get("top_mitigating_drivers", [])
        if mitigating:
            lines.append("\n**Mitigating Factors:**")
            for d in mitigating[:5]:
                lines.append(f"- {d['feature']}: {d['shap_value']:+.4f}")
        return "\n".join(lines)

    @traceable(run_type="chain", name="chat")
    def chat(
        self,
        question: str,
        account_id: str | None = None,
        chat_history: list[dict] | None = None,
        session_context: dict | None = None,
    ) -> dict:
        """Process a chat message with domain guard and fast keyword routing.

        1. Domain guard rejects out-of-scope questions immediately.
        2. Fast keyword router handles clear-intent messages (no LLM).
        3. Falls back to LLM-based routing only when ambiguous.

        Returns
        -------
        dict
            Keys: 'response', 'agents_used', 'route', 'error'.
        """
        from src.workflow.chat_router import (
            check_domain, _DOMAIN_REJECT_MESSAGE,
            fast_route, direct_llm_response,
            route_chat_message, execute_chat,
        )

        t0 = time.perf_counter()
        recent_history = chat_history[-MAX_CHAT_HISTORY:] if chat_history else None

        try:
            # Step 0: Domain guard — reject out-of-scope questions
            if not check_domain(question, session_context, recent_history):
                logger.info("Chat: domain_guard rejected question: %s", question[:80])
                return {
                    "response": _DOMAIN_REJECT_MESSAGE,
                    "agents_used": [],
                    "route": "domain_rejected",
                    "error": None,
                }

            # Step 1: Fast keyword routing (no LLM call)
            route_type = fast_route(question, account_id)
            t_route = time.perf_counter()

            # Direct LLM — general knowledge, no agents
            if route_type == "direct_llm":
                response = direct_llm_response(
                    question, recent_history, session_context,
                )
                t_done = time.perf_counter()
                logger.info(
                    "Chat: route=direct_llm, route=%.3fs, llm=%.3fs, total=%.3fs",
                    t_route - t0, t_done - t_route, t_done - t0,
                )
                return {
                    "response": response, "agents_used": [],
                    "route": "direct_llm", "error": None,
                }

            # Risk intelligence — model scores + SHAP, no LLM
            if route_type == "risk_intelligence":
                if not account_id:
                    return {
                        "response": (
                            "Please provide an account ID to retrieve risk intelligence. "
                            "Enter one in the sidebar or include it in your question."
                        ),
                        "agents_used": [], "route": "risk_intelligence",
                        "error": None,
                    }
                result = self.get_risk_intelligence(account_id)
                response = self._format_risk_chat_response(result)
                t_done = time.perf_counter()
                logger.info(
                    "Chat: route=risk_intelligence, route=%.3fs, compute=%.3fs, total=%.3fs",
                    t_route - t0, t_done - t_route, t_done - t0,
                )
                return {
                    "response": response, "agents_used": ["risk_intelligence"],
                    "route": "risk_intelligence", "error": None,
                }

            # Known agent from fast route
            if route_type in ("investigation", "data_analysis", "fincen_intelligence"):
                from src.schemas.chat_router import ChatRoute

                route = ChatRoute(
                    agents=[route_type],
                    requires_account_id=(route_type == "investigation"),
                    rationale="fast_route",
                )
                response = execute_chat(
                    question, route, account_id, recent_history,
                )
                t_done = time.perf_counter()
                logger.info(
                    "Chat: route=%s (fast), route=%.3fs, agent=%.3fs, total=%.3fs",
                    route_type, t_route - t0, t_done - t_route, t_done - t0,
                )
                return {
                    "response": response, "agents_used": [route_type],
                    "route": route_type, "error": None,
                }

            # Step 2: Fall back to LLM router
            route = route_chat_message(question, account_id)
            t_llm_route = time.perf_counter()
            response = execute_chat(
                question, route, account_id, recent_history,
            )
            t_done = time.perf_counter()
            logger.info(
                "Chat: route=llm_routed, agents=%s, route=%.3fs, agent=%.3fs, total=%.3fs",
                route.agents, t_llm_route - t0, t_done - t_llm_route, t_done - t0,
            )
            return {
                "response": response, "agents_used": route.agents,
                "route": "llm_routed", "error": None,
            }

        except Exception as exc:
            logger.exception("Chat processing failed")
            return {
                "response": None, "agents_used": [],
                "route": "error", "error": f"Chat processing failed: {exc}",
            }
