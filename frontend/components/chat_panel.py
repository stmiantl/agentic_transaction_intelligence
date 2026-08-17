"""Chat panel — right-side persistent chat for AML queries."""

import threading

import streamlit as st
from frontend.styles.theme import COLORS


def _build_session_context() -> dict:
    """Build context from session state for chat follow-up questions."""
    ctx = {}
    ri = st.session_state.get("risk_intelligence")
    if ri and isinstance(ri, dict) and not ri.get("error"):
        ctx["risk_intelligence"] = {
            "account_id": ri.get("account_id"),
            "risk_score": ri.get("risk_score"),
            "risk_level": ri.get("risk_level"),
            "top_risk_drivers": ri.get("top_risk_drivers", [])[:5],
            "top_mitigating_drivers": ri.get("top_mitigating_drivers", [])[:5],
        }
    inv = st.session_state.get("investigation_result")
    if inv and isinstance(inv, dict) and inv.get("final_report"):
        fr = inv["final_report"]
        ctx["investigation_result"] = {
            "account_id": fr.get("account_id"),
            "risk_score": fr.get("risk_score"),
            "executive_summary": str(fr.get("executive_summary", ""))[:300],
        }
    return ctx


def _start_chat_job(service, prompt, account_id, session_context):
    """Launch chat processing in a background thread."""
    chat_history = list(st.session_state.chat_messages)  # snapshot

    job = {"status": "running", "result": None, "error": None}
    st.session_state.chat_job = job

    def _worker(job_dict, svc, q, acct, history, ctx):
        try:
            result = svc.chat(
                question=q,
                account_id=acct,
                chat_history=history,
                session_context=ctx,
            )
            job_dict["result"] = result
            job_dict["status"] = "complete"
        except Exception as exc:
            job_dict["error"] = str(exc)
            job_dict["status"] = "failed"

    thread = threading.Thread(
        target=_worker,
        args=(job, service, prompt, account_id, chat_history, session_context),
        daemon=True,
    )
    thread.start()


def render_chat_panel(service):
    """Render the chat panel for AML-related queries.

    Designed to sit in a right-side column alongside the workspace,
    or centered on the welcome page.
    """
    # Initialize chat history
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []

    # Transfer completed chat job
    chat_job = st.session_state.get("chat_job")

    if chat_job and chat_job.get("status") == "complete":
        result = chat_job.get("result") or {}
        if result.get("error"):
            response_text = (
                "I encountered an error processing your question. "
                "Please try again."
            )
        else:
            response_text = result.get("response", "No response generated.")

        st.session_state.chat_messages.append({
            "role": "assistant",
            "content": response_text,
            "agents_used": result.get("agents_used", []),
        })
        st.session_state.chat_job = None
        st.rerun()

    if chat_job and chat_job.get("status") == "failed":
        st.session_state.chat_messages.append({
            "role": "assistant",
            "content": (
                "I encountered an error processing your question. "
                "Please try again."
            ),
            "agents_used": [],
        })
        st.session_state.chat_job = None
        st.rerun()

    _is_processing = bool(chat_job and chat_job.get("status") == "running")

    # Message history
    _chat_height = 480 if (st.session_state.chat_messages or _is_processing) else 140
    chat_container = st.container(height=_chat_height)

    with chat_container:
        if not st.session_state.chat_messages and not _is_processing:
            st.markdown(
                f"<div style='text-align:center; padding:2rem 1rem; "
                f"color:{COLORS['text_muted']}; font-size:0.82rem;'>"
                f"No messages yet. Ask a question to get started.</div>",
                unsafe_allow_html=True,
            )
        else:
            _avatars = {
                "user": ":material/person:",
                "assistant": ":material/auto_awesome:",
            }
            for msg in st.session_state.chat_messages:
                with st.chat_message(
                    msg["role"], avatar=_avatars.get(msg["role"]),
                ):
                    st.markdown(msg["content"])
                    if msg.get("agents_used"):
                        agents_label = ", ".join(
                            a.replace("_", " ").title()
                            for a in msg["agents_used"]
                        )
                        st.caption(f"Via: {agents_label}")

            # Show processing indicator inside chat history
            if _is_processing:
                with st.chat_message(
                    "assistant", avatar=":material/auto_awesome:",
                ):
                    st.markdown(
                        f"<span style='color:{COLORS['text_muted']}; "
                        f"font-size:0.85rem;'>Processing\u2026</span>",
                        unsafe_allow_html=True,
                    )

    # Chat input
    if prompt := st.chat_input(
        "Ask about an account, transaction activity, AML trends, or this application...",
        key="copilot_chat_input",
        disabled=_is_processing,
    ):
        # Add user message
        st.session_state.chat_messages.append({
            "role": "user",
            "content": prompt,
        })

        # Get current account context
        account_id = st.session_state.get("current_account_id")

        # Build session context for follow-up questions
        session_context = _build_session_context()

        # Start background processing
        _start_chat_job(service, prompt, account_id, session_context)
        st.rerun()
