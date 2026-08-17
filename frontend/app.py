"""AML/FinCEN Transaction Monitoring System -- Streamlit Frontend.

Launch with:
    streamlit run frontend/app.py
"""

import os
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

# Ensure project root is on sys.path for imports
project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from dotenv import load_dotenv
load_dotenv(project_root / ".env")

import streamlit as st

from frontend.services.app_service import AMLApplicationService
from frontend.styles.theme import inject_custom_css
from frontend.components.sidebar import render_sidebar
from frontend.components.status_bar import render_status_bar
from frontend.components.investigation_view import render_investigation
from frontend.components.risk_intelligence_view import render_risk_intelligence
from frontend.components.dataset_view import render_dataset_analysis
from frontend.components.data_browser import render_data_browser
from frontend.components.fincen_view import render_fincen_intelligence
from frontend.components.chat_panel import render_chat_panel


# Page config

st.set_page_config(
    page_title="AML/FinCEN Transaction Monitoring System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()


# Application service (singleton)

@st.cache_resource
def get_service():
    return AMLApplicationService()


service = get_service()


# Dataset intelligence (cached computation)

_DATASET_PATH = project_root / "data" / "interim" / "hi_small_trans_interim.parquet"


@st.cache_data(show_spinner=False)
def _get_dataset_intelligence(dataset_mtime: float) -> dict:
    """Compute standardized AML analytics -- cached by dataset mtime."""
    from src.transactions.repository import get_transaction_repository
    from src.analytics.dataset_intelligence import compute_dataset_intelligence

    repo = get_transaction_repository()
    return compute_dataset_intelligence(repo.transactions)


def _load_dataset_intelligence() -> dict | None:
    """Load dataset intelligence, handling missing files gracefully."""
    try:
        if not _DATASET_PATH.exists():
            return {"error": "Dataset not found. Run notebook 1 first."}
        mtime = os.path.getmtime(_DATASET_PATH)
        return _get_dataset_intelligence(mtime)
    except Exception as exc:
        return {"error": str(exc)}


# FinCEN intelligence (cached by sync timestamp)

@st.cache_data(show_spinner="Generating FinCEN intelligence...")
def _get_fincen_intelligence(sync_timestamp: str) -> dict:
    """Generate FinCEN trends via RAG agent -- cached by sync timestamp.

    Raises on failure so errors are not permanently cached.
    """
    from langchain_core.messages import HumanMessage
    from src.agents.fincen_rag_agent import create_fincen_rag_agent
    from src.observability import get_trace_config

    agent = create_fincen_rag_agent()
    fincen_config = get_trace_config(
        run_name="fincen_intelligence_cached",
        tags=["fincen_rag", "cached"],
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
        raise RuntimeError("FinCEN RAG agent returned no structured response")
    return {"report": analysis.model_dump(), "error": None}


def _load_fincen_intelligence() -> dict | None:
    """Auto-populate FinCEN intelligence from cached RAG agent call."""
    try:
        status = service.get_fincen_status()
        if status.documents_indexed == 0:
            return {
                "report": None,
                "status": status,
                "error": "FinCEN knowledge base is empty. Run sync_fincen_knowledge.py first.",
            }
        sync_ts = ""
        if status.last_successful_sync:
            sync_ts = status.last_successful_sync.isoformat()
        if not sync_ts:
            return {
                "report": None,
                "status": status,
                "error": "No sync timestamp available.",
            }
        result = _get_fincen_intelligence(sync_ts)
        result["status"] = status
        return result
    except Exception as exc:
        status = service.get_fincen_status()
        return {"report": None, "status": status, "error": str(exc)}


# Helpers — background job launchers

def _start_investigation(svc, acct: str):
    """Launch investigation in a background thread."""
    job = {"status": "running", "account_id": acct, "result": None, "error": None}
    st.session_state.investigation_job = job

    def _worker(job_dict, service_obj, account_id):
        try:
            result = service_obj.investigate_account(account_id)
            job_dict["result"] = result
            job_dict["status"] = "complete"
        except Exception as exc:
            job_dict["error"] = str(exc)
            job_dict["status"] = "failed"

    thread = threading.Thread(target=_worker, args=(job, svc, acct), daemon=True)
    thread.start()


def _start_fincen_init(svc, force: bool = False):
    """Launch FinCEN knowledge base validation/refresh in a background thread.

    When data is fresh (< 7 days): only pre-warms the vectorstore
    singleton — no scraping, no embedding API calls, no LLM calls.
    Trends intelligence is lazy-loaded on first FinCEN tab visit.

    When data is stale or missing: runs ingestion, pre-warms
    vectorstore, and generates the FinCEN trends briefing.

    Parameters
    ----------
    svc : AMLApplicationService
        Application service.
    force : bool
        If True, force re-ingestion regardless of content hashes.
    """
    existing = st.session_state.get("fincen_init_job")
    if existing and existing.get("status") in ("checking", "updating", "generating"):
        return  # Already running

    job = {"status": "checking", "result": None, "error": None, "_transferred": False}
    st.session_state.fincen_init_job = job

    def _worker(job_dict, service_obj, force_flag):
        try:
            status = service_obj.get_fincen_status()

            needs_update = (
                status.documents_indexed == 0
                or not status.is_fresh
                or force_flag
            )

            if needs_update:
                job_dict["status"] = "updating"
                freshness = service_obj.ensure_fincen_fresh(force=force_flag)
                if freshness["action"] == "failed":
                    status = service_obj.get_fincen_status()
                    if status.documents_indexed == 0:
                        job_dict["error"] = freshness.get(
                            "error", "FinCEN sync failed",
                        )
                        job_dict["status"] = "failed"
                        return
                    # Has existing data — continue with degraded state

            # Pre-warm vectorstore singleton (loads persisted index
            # from disk — no embedding API calls)
            status = service_obj.get_fincen_status()
            if status.documents_indexed > 0:
                try:
                    from src.rag.vectorstore import get_vectorstore
                    get_vectorstore()
                except Exception:
                    pass  # Non-fatal — will be loaded on first query

                # Only generate trends via LLM when data was refreshed.
                # For fresh data, trends are lazy-loaded on first
                # FinCEN tab visit via _load_fincen_intelligence().
                if needs_update:
                    job_dict["status"] = "generating"
                    try:
                        trends = service_obj.get_fincen_trends()
                        trends["status"] = service_obj.get_fincen_status()
                        job_dict["result"] = trends
                    except Exception as exc:
                        job_dict["result"] = {
                            "report": None,
                            "status": service_obj.get_fincen_status(),
                            "error": f"Trends generation failed: {exc}",
                        }

            job_dict["status"] = "ready"
        except Exception as exc:
            job_dict["error"] = str(exc)
            job_dict["status"] = "failed"

    thread = threading.Thread(
        target=_worker, args=(job, svc, force), daemon=True,
    )
    thread.start()


# Initialize session state

if "active_view" not in st.session_state:
    st.session_state.active_view = None
if "dataset_analysis" not in st.session_state:
    st.session_state.dataset_analysis = None
if "fincen_analysis" not in st.session_state:
    st.session_state.fincen_analysis = None
if "investigation_result" not in st.session_state:
    st.session_state.investigation_result = None
if "risk_intelligence" not in st.session_state:
    st.session_state.risk_intelligence = None
if "current_account_id" not in st.session_state:
    st.session_state.current_account_id = ""
if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []
if "data_page" not in st.session_state:
    st.session_state.data_page = 0
if "investigation_job" not in st.session_state:
    st.session_state.investigation_job = None
if "risk_form_acct" not in st.session_state:
    st.session_state.risk_form_acct = ""
if "inv_form_acct" not in st.session_state:
    st.session_state.inv_form_acct = ""
if "chat_job" not in st.session_state:
    st.session_state.chat_job = None
if "fincen_init_job" not in st.session_state:
    st.session_state.fincen_init_job = None


# FinCEN auto-initialization (once per session)

if st.session_state.fincen_init_job is None:
    _start_fincen_init(service)


# Handle refresh requests (must happen before rendering)

# Dataset refresh
if st.session_state.pop("refresh_dataset", False):
    _get_dataset_intelligence.clear()

# Always populate dataset intelligence from cache
st.session_state.dataset_analysis = _load_dataset_intelligence()

# FinCEN refresh
if st.session_state.pop("refresh_fincen", False):
    _fj = st.session_state.get("fincen_init_job")
    _fj_active = _fj and _fj.get("status") in (
        "checking", "updating", "generating",
    )

    if _fj_active:
        st.session_state.fincen_refresh_msg = (
            "FinCEN Intelligence update is already in progress."
        )
    else:
        status = service.get_fincen_status()
        if status.is_fresh and status.documents_indexed > 0:
            # Less than 7 days and has data — no scrape, no rebuild
            age_days = 0
            remaining = 7
            if status.last_successful_sync:
                age = datetime.now(timezone.utc) - status.last_successful_sync
                age_days = age.days
                remaining = max(0, 7 - age_days)
            st.session_state.fincen_refresh_msg = (
                f"FinCEN Intelligence is up to date. "
                f"Last refreshed {age_days} day(s) ago. "
                f"Next refresh available in {remaining} day(s)."
            )
        else:
            # Stale or missing — start background refresh
            st.session_state.fincen_analysis = None
            _get_fincen_intelligence.clear()
            _start_fincen_init(
                service,
                force=(status.documents_indexed == 0),
            )


# Transfer FinCEN init results

_fincen_job = st.session_state.get("fincen_init_job")
if (_fincen_job
        and _fincen_job.get("status") == "ready"
        and _fincen_job.get("result")
        and not _fincen_job.get("_transferred")):
    st.session_state.fincen_analysis = _fincen_job["result"]
    _fincen_job["_transferred"] = True


# Sidebar

with st.sidebar:
    render_sidebar(service)


# Handle workflow triggers

if st.session_state.pop("run_risk_intelligence", False):
    acct = st.session_state.pop("_submitted_acct", "").strip()
    if acct:
        cached = st.session_state.get("risk_intelligence")
        if cached and cached.get("account_id") == acct and not cached.get("error"):
            st.session_state.active_view = "risk"
        else:
            st.session_state.active_view = "risk"
            with st.status("Loading risk intelligence...", expanded=True) as status_box:
                st.write("Loading model artifacts...")
                st.write("Generating SHAP explanation...")
                try:
                    result = service.get_risk_intelligence(acct)
                    status_box.update(label="Risk intelligence ready", state="complete")
                    st.session_state.risk_intelligence = result
                except ValueError as exc:
                    status_box.update(label="Account not found", state="error")
                    st.session_state.risk_intelligence = {
                        "error": str(exc), "account_id": acct,
                    }
                except Exception as exc:
                    status_box.update(label="Risk intelligence failed", state="error")
                    st.session_state.risk_intelligence = {
                        "error": str(exc), "account_id": acct,
                    }

if st.session_state.pop("run_investigation", False):
    acct = st.session_state.pop("_submitted_acct", "").strip()
    if acct:
        job = st.session_state.get("investigation_job")
        if not (job and job.get("status") == "running"):
            st.session_state.active_view = "investigation"
            st.session_state.current_account_id = acct
            is_valid, error_msg = service.validate_account_id(acct)
            if not is_valid:
                st.session_state.investigation_result = {
                    "status": "failed",
                    "errors": [error_msg],
                }
            else:
                st.session_state.investigation_result = None
                _start_investigation(service, acct)


# Welcome state

def _render_welcome():
    """Welcome state with platform introduction and capability overview."""
    # Hero header
    st.markdown(
        "<div class='app-hero'>"
        "<p class='hero-overline'>AML / FinCEN</p>"
        "<p class='hero-title'>Transaction Monitoring System</p>"
        "<p class='hero-subtitle'>"
        "AI-Powered Detection, Explainability &amp; Investigation"
        "</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    # Concise introduction
    st.markdown(
        "<div class='intro-card'>"
        "<p class='intro-text'>"
        "This platform demonstrates an agentic AML transaction-monitoring "
        "system built on the "
        "<a href='https://www.kaggle.com/datasets/ealtman2019/"
        "ibm-transactions-for-anti-money-laundering-aml' "
        "target='_blank' style='color:#2563EB; text-decoration:none; "
        "font-weight:600;'>IBM Transactions for Anti Money Laundering</a> "
        "dataset (Kaggle). It combines predictive machine learning, model "
        "explainability, AI-driven investigation agents, FinCEN regulatory "
        "intelligence, and conversational interaction to support "
        "financial-crime analysis."
        "</p>"
        "<p class='intro-disclaimer'>"
        "This project uses synthetic data and is intended for demonstration "
        "and educational purposes."
        "</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    # Capability strip
    st.markdown(
        "<div class='capability-strip'>"
        "<div class='capability-item'>"
        "<p class='capability-item-title'>Predictive Risk</p>"
        "<p class='capability-item-desc'>Model scores account-level risk</p>"
        "</div>"
        "<div class='capability-item'>"
        "<p class='capability-item-title'>Explainability</p>"
        "<p class='capability-item-desc'>Identifies major SHAP risk drivers</p>"
        "</div>"
        "<div class='capability-item'>"
        "<p class='capability-item-title'>Investigation</p>"
        "<p class='capability-item-desc'>"
        "Combines model, transactions &amp; intelligence</p>"
        "</div>"
        "<div class='capability-item'>"
        "<p class='capability-item-title'>FinCEN Intelligence</p>"
        "<p class='capability-item-desc'>Maintains regulatory trend knowledge</p>"
        "</div>"
        "<div class='capability-item'>"
        "<p class='capability-item-title'>Data Insights</p>"
        "<p class='capability-item-desc'>Explores AML transaction patterns</p>"
        "</div>"
        "<div class='capability-item'>"
        "<p class='capability-item-title'>Ask the Platform</p>"
        "<p class='capability-item-desc'>Queries findings through chat</p>"
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )

    # About This Demo (expandable)
    with st.expander("About This Demo"):
        st.markdown(
            "**Dataset**\n\n"
            "The application uses the IBM HI-Small synthetic AML dataset, "
            "which contains simulated banking transactions labeled for "
            "money-laundering activity. All data is synthetic and intended "
            "for demonstration purposes only.\n\n"
            "**Predictive Risk Model**\n\n"
            "An AML risk model analyzes account-level transaction behavior "
            "and produces a risk score that helps prioritize potentially "
            "higher-risk activity. The score is a predictive indicator, "
            "not a definitive determination.\n\n"
            "**Model Explainability**\n\n"
            "SHAP-based explainability identifies the features and behavioral "
            "patterns contributing most strongly to each prediction, helping "
            "users understand why a particular risk score was generated.\n\n"
            "**Investigation Agent**\n\n"
            "An AI investigation agent combines model risk scores, "
            "explainability drivers, transaction behavior, and relevant "
            "FinCEN intelligence to produce a structured investigative "
            "analysis. This demonstrates how AI could assist analysts "
            "during case review and SAR preparation \u2014 it does not make "
            "final filing decisions.\n\n"
            "**FinCEN Intelligence**\n\n"
            "A retrieval-augmented generation (RAG) pipeline periodically "
            "ingests FinCEN Financial Trend Analysis reports, storing them "
            "in a vector database. This enables the investigation agent "
            "and chat interface to reference recent regulatory typologies "
            "and red-flag indicators. The knowledge base refreshes "
            "approximately weekly.\n\n"
            "**Data Insights**\n\n"
            "A standardized analytics dashboard explores transaction "
            "patterns, laundering-label concentration, payment behavior, "
            "amounts, institutions, and network corridors across the "
            "dataset.\n\n"
            "**Conversational Chat**\n\n"
            "A chat interface allows users to ask questions about account "
            "risk, model findings, SHAP drivers, transaction patterns, "
            "FinCEN intelligence, and AML concepts. Queries are routed "
            "to the appropriate backend agents."
        )

    st.markdown("")

    # Workspace cards
    cols = st.columns(5)

    cards = [
        {
            "title": "Investigation",
            "desc": "AI-driven account investigation with "
                    "multi-agent review and case reports.",
        },
        {
            "title": "Risk Intelligence",
            "desc": "Instant model scores and SHAP "
                    "explanations. Pure model output.",
        },
        {
            "title": "Data Insights",
            "desc": "Standardized AML transaction "
                    "analytics and visualizations.",
        },
        {
            "title": "View Data",
            "desc": "Browse and search raw "
                    "transaction records.",
        },
        {
            "title": "FinCEN Intelligence",
            "desc": "RAG-powered FinCEN reports "
                    "for typologies and red flags.",
        },
    ]

    for col, card in zip(cols, cards):
        with col:
            st.markdown(
                f"<div class='welcome-card'>"
                f"<p class='welcome-card-title'>{card['title']}</p>"
                f"<p class='welcome-card-desc'>{card['desc']}</p>"
                f"</div>",
                unsafe_allow_html=True,
            )

    st.markdown("")
    st.caption("Use the sidebar to navigate and run analyses.")


# Main layout: Workspace + Copilot

active = st.session_state.active_view

_fincen_init_status = None
_fj_tmp = st.session_state.get("fincen_init_job")
if _fj_tmp:
    _fincen_init_status = _fj_tmp.get("status")

if active is None:
    # Homepage: centered chat below the welcome cards
    system_status = service.get_system_status()
    render_status_bar(system_status, fincen_init_status=_fincen_init_status)
    _render_welcome()

    # Centered chat panel
    _pad_left, chat_center, _pad_right = st.columns([2, 6, 2])
    with chat_center:
        render_chat_panel(service)
else:
    # Active workspace: side-by-side layout
    workspace_col, chat_col = st.columns([7, 3])

    with workspace_col:
        system_status = service.get_system_status()
        render_status_bar(system_status, fincen_init_status=_fincen_init_status)

        if active == "risk":
            st.markdown(
                "<p style='font-size:1.15rem; font-weight:700; color:#1B2A4A; "
                "margin-bottom:0.25rem;'>Risk Intelligence</p>",
                unsafe_allow_html=True,
            )
            with st.form("risk_form", border=False):
                _inp_col, _btn_col = st.columns([4, 1])
                with _inp_col:
                    _risk_acct = st.text_input(
                        "Account ID",
                        placeholder="e.g. 800042A10",
                        label_visibility="collapsed",
                        key="risk_form_acct",
                    )
                with _btn_col:
                    _risk_submitted = st.form_submit_button(
                        "Run Risk Intel",
                        icon=":material/speed:",
                        use_container_width=True,
                        type="primary",
                    )
            if _risk_submitted and (_risk_acct or "").strip():
                acct = _risk_acct.strip()
                st.session_state.current_account_id = acct
                # sidebar_account_id syncs on next rerun via current_account_id
                cached = st.session_state.get("risk_intelligence")
                if not (cached and cached.get("account_id") == acct
                        and not cached.get("error")):
                    with st.status(
                        "Loading risk intelligence...", expanded=True,
                    ) as status_box:
                        st.write("Loading model artifacts...")
                        st.write("Generating SHAP explanation...")
                        try:
                            result = service.get_risk_intelligence(acct)
                            status_box.update(
                                label="Risk intelligence ready",
                                state="complete",
                            )
                            st.session_state.risk_intelligence = result
                        except ValueError as exc:
                            status_box.update(
                                label="Account not found", state="error",
                            )
                            st.session_state.risk_intelligence = {
                                "error": str(exc), "account_id": acct,
                            }
                        except Exception as exc:
                            status_box.update(
                                label="Risk intelligence failed",
                                state="error",
                            )
                            st.session_state.risk_intelligence = {
                                "error": str(exc), "account_id": acct,
                            }
                    st.rerun()
            if st.session_state.risk_intelligence is not None:
                render_risk_intelligence(st.session_state.risk_intelligence)
            else:
                st.caption(
                    "Enter any account ID from the dataset and press "
                    "Enter or click Run Risk Intel."
                )

        elif active == "dataset" and st.session_state.dataset_analysis is not None:
            render_dataset_analysis(st.session_state.dataset_analysis)

        elif active == "data_browser":
            render_data_browser()

        elif active == "fincen":
            _fj_view = st.session_state.get("fincen_init_job")
            _fj_active = _fj_view and _fj_view.get("status") in (
                "checking", "updating", "generating",
            )

            # Show progress indicator while background init/refresh runs
            if _fj_active:
                _progress_labels = {
                    "checking": "Checking FinCEN knowledge base\u2026",
                    "updating": "Updating FinCEN knowledge base\u2026",
                    "generating": "Generating intelligence briefing\u2026",
                }
                st.info(
                    _progress_labels.get(
                        _fj_view["status"], "Initializing\u2026",
                    ),
                    icon=":material/hourglass_empty:",
                )

            # Fallback: load synchronously if init not running and
            # no cached data (e.g. init completed but trends failed)
            if st.session_state.fincen_analysis is None and not _fj_active:
                st.session_state.fincen_analysis = _load_fincen_intelligence()

            if st.session_state.fincen_analysis is not None:
                render_fincen_intelligence(st.session_state.fincen_analysis)
            elif _fj_view and _fj_view.get("status") == "failed":
                st.error(
                    f"FinCEN initialization failed: "
                    f"{_fj_view.get('error', 'Unknown error')}",
                )
            elif not _fj_active:
                st.info("FinCEN intelligence unavailable.")

        elif active == "investigation":
            st.markdown(
                "<p style='font-size:1.15rem; font-weight:700; color:#1B2A4A; "
                "margin-bottom:0.25rem;'>Investigation</p>",
                unsafe_allow_html=True,
            )

            _inv_job = st.session_state.get("investigation_job")

            # Transfer completed background results
            if _inv_job and _inv_job.get("status") == "complete":
                st.session_state.investigation_result = _inv_job["result"]
                st.session_state.investigation_job = None
                st.rerun()
            if _inv_job and _inv_job.get("status") == "failed":
                st.session_state.investigation_result = {
                    "status": "failed",
                    "errors": [_inv_job.get("error", "Unknown error")],
                }
                st.session_state.investigation_job = None
                st.rerun()

            _inv_running = bool(
                _inv_job and _inv_job.get("status") == "running"
            )

            with st.form("investigation_form", border=False):
                _inp_col2, _btn_col2 = st.columns([4, 1])
                with _inp_col2:
                    _inv_acct = st.text_input(
                        "Account ID",
                        placeholder="e.g. 800042A10",
                        label_visibility="collapsed",
                        key="inv_form_acct",
                    )
                with _btn_col2:
                    _inv_submitted = st.form_submit_button(
                        "Investigate",
                        icon=":material/search:",
                        use_container_width=True,
                        type="primary",
                        disabled=_inv_running,
                    )

            if (_inv_submitted and not _inv_running
                    and (_inv_acct or "").strip()):
                acct = _inv_acct.strip()
                st.session_state.current_account_id = acct
                # sidebar_account_id syncs on next rerun via current_account_id
                is_valid, error_msg = service.validate_account_id(acct)
                if not is_valid:
                    st.session_state.investigation_result = {
                        "status": "failed",
                        "errors": [error_msg],
                    }
                else:
                    st.session_state.investigation_result = None
                    _start_investigation(service, acct)
                st.rerun()

            if _inv_running:
                st.info(
                    f"Investigating account **{_inv_job['account_id']}**... "
                    "This typically takes **1\u20132 minutes** to complete.",
                    icon=":material/hourglass_empty:",
                )

            if st.session_state.investigation_result is not None:
                render_investigation(st.session_state.investigation_result)
            elif not _inv_running:
                st.caption(
                    "Enter any account ID from the dataset and press "
                    "Enter or click Investigate."
                )

    with chat_col:
        render_chat_panel(service)

# Auto-refresh while background jobs run
_poll_needed = False
_poll_delay = 5

# Investigation: poll when on investigation tab
_bg_inv = st.session_state.get("investigation_job")
if (_bg_inv and _bg_inv.get("status") == "running"
        and st.session_state.get("active_view") == "investigation"):
    _poll_needed = True

# Chat: poll always (chat panel is visible on every tab)
_bg_chat = st.session_state.get("chat_job")
if _bg_chat and _bg_chat.get("status") == "running":
    _poll_needed = True
    _poll_delay = min(_poll_delay, 2)

# FinCEN init/refresh: poll always for status bar updates
_bg_fin = st.session_state.get("fincen_init_job")
if _bg_fin and _bg_fin.get("status") in ("checking", "updating", "generating"):
    _poll_needed = True

if _poll_needed:
    time.sleep(_poll_delay)
    st.rerun()
