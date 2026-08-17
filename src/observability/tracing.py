"""LangSmith tracing configuration and utilities.

Provides helpers for consistent trace naming, tagging, and metadata
sanitization across the application.  All tracing is optional — the
application runs normally without LangSmith configured.

Environment variables
---------------------
LANGSMITH_TRACING        Set to "true" to enable tracing.
LANGSMITH_API_KEY        LangSmith API key.
LANGSMITH_PROJECT        Project name (default: aml-intelligence-platform).
LANGSMITH_HIDE_INPUTS    Set to "true" to redact traced inputs (privacy).
LANGSMITH_HIDE_OUTPUTS   Set to "true" to redact traced outputs (privacy).
"""

import hashlib
import logging
import os

logger = logging.getLogger(__name__)

try:
    from langsmith import traceable
except ImportError:  # pragma: no cover
    def traceable(**kwargs):                         # type: ignore[misc]
        """No-op fallback when langsmith is not installed."""
        def decorator(func):
            return func
        return decorator

    logger.debug("langsmith not installed; @traceable is a no-op")


def is_langsmith_enabled() -> bool:
    """Return True when LangSmith tracing is active and configured."""
    return (
        os.environ.get("LANGSMITH_TRACING", "").lower() == "true"
        and bool(os.environ.get("LANGSMITH_API_KEY", "").strip())
    )


def get_trace_config(
    run_name: str,
    tags: list[str] | None = None,
    metadata: dict | None = None,
) -> dict:
    """Build a RunnableConfig dict for LangChain/LangGraph invocations.

    The returned dict is accepted by ``graph.invoke(state, config=...)``
    and ``agent.invoke(input, config=...)``.  When LangSmith tracing is
    active the values propagate into the trace; otherwise they are ignored.
    """
    config: dict = {"run_name": run_name}
    all_tags = list(tags or [])
    config["tags"] = all_tags
    if metadata:
        config["metadata"] = sanitize_metadata(metadata)
    return config


def sanitize_account_id(account_id: str) -> str:
    """Return a privacy-safe hash prefix of an account identifier.

    Uses SHA-256 truncated to 12 hex characters so account IDs are not
    stored in plain text in trace metadata.
    """
    return hashlib.sha256(account_id.encode()).hexdigest()[:12]


def sanitize_metadata(metadata: dict) -> dict:
    """Strip sensitive or oversized values from trace metadata.

    Keeps only scalar values and short collections.  Prevents accidental
    inclusion of DataFrames, large arrays, or secrets.
    """
    sanitized: dict = {}
    for key, value in metadata.items():
        if isinstance(value, (str, int, float, bool, type(None))):
            if isinstance(value, str) and len(value) > 500:
                sanitized[key] = value[:500] + "..."
            else:
                sanitized[key] = value
        elif isinstance(value, list):
            sanitized[key] = [
                v for v in value[:10]
                if isinstance(v, (str, int, float, bool, type(None)))
            ]
        elif isinstance(value, dict):
            sanitized[key] = {
                k: v
                for k, v in list(value.items())[:10]
                if isinstance(v, (str, int, float, bool, type(None)))
            }
    return sanitized
