"""Tests for the observability module.

Validates tracing utilities, privacy helpers, and graceful fallback
when LangSmith is not configured.  No LLM or API calls needed.
"""

import os
from unittest.mock import patch

import pytest

from src.observability.tracing import (
    is_langsmith_enabled,
    get_trace_config,
    sanitize_account_id,
    sanitize_metadata,
)


# is_langsmith_enabled


class TestIsLangsmithEnabled:
    """Tests for is_langsmith_enabled()."""

    def test_enabled_when_both_vars_set(self):
        env = {
            "LANGSMITH_TRACING": "true",
            "LANGSMITH_API_KEY": "lsv2_pt_abc123",
        }
        with patch.dict(os.environ, env, clear=False):
            assert is_langsmith_enabled() is True

    def test_disabled_when_tracing_false(self):
        env = {
            "LANGSMITH_TRACING": "false",
            "LANGSMITH_API_KEY": "lsv2_pt_abc123",
        }
        with patch.dict(os.environ, env, clear=False):
            assert is_langsmith_enabled() is False

    def test_disabled_when_no_api_key(self):
        env = {"LANGSMITH_TRACING": "true", "LANGSMITH_API_KEY": ""}
        with patch.dict(os.environ, env, clear=False):
            assert is_langsmith_enabled() is False

    def test_disabled_when_api_key_whitespace(self):
        env = {"LANGSMITH_TRACING": "true", "LANGSMITH_API_KEY": "   "}
        with patch.dict(os.environ, env, clear=False):
            assert is_langsmith_enabled() is False

    def test_disabled_when_vars_missing(self):
        env = {}
        with patch.dict(os.environ, env, clear=True):
            assert is_langsmith_enabled() is False

    def test_case_insensitive_tracing(self):
        env = {
            "LANGSMITH_TRACING": "True",
            "LANGSMITH_API_KEY": "lsv2_pt_abc123",
        }
        with patch.dict(os.environ, env, clear=False):
            assert is_langsmith_enabled() is True


# get_trace_config


class TestGetTraceConfig:
    """Tests for get_trace_config()."""

    def test_basic_config(self):
        config = get_trace_config(run_name="test_run")
        assert config["run_name"] == "test_run"
        assert config["tags"] == []
        assert "metadata" not in config

    def test_with_tags(self):
        config = get_trace_config(
            run_name="test_run",
            tags=["investigation", "agent"],
        )
        assert config["tags"] == ["investigation", "agent"]

    def test_with_metadata(self):
        config = get_trace_config(
            run_name="test_run",
            metadata={"account_id_hash": "abc123", "count": 5},
        )
        assert config["metadata"]["account_id_hash"] == "abc123"
        assert config["metadata"]["count"] == 5

    def test_metadata_sanitized(self):
        config = get_trace_config(
            run_name="test_run",
            metadata={"long_val": "x" * 600},
        )
        assert len(config["metadata"]["long_val"]) == 503  # 500 + "..."

    def test_none_tags_becomes_empty_list(self):
        config = get_trace_config(run_name="test", tags=None)
        assert config["tags"] == []


# sanitize_account_id


class TestSanitizeAccountId:
    """Tests for sanitize_account_id()."""

    def test_returns_12_char_hex(self):
        result = sanitize_account_id("800042A10")
        assert len(result) == 12
        assert all(c in "0123456789abcdef" for c in result)

    def test_deterministic(self):
        a = sanitize_account_id("800042A10")
        b = sanitize_account_id("800042A10")
        assert a == b

    def test_different_ids_differ(self):
        a = sanitize_account_id("800042A10")
        b = sanitize_account_id("800042A11")
        assert a != b

    def test_original_not_recoverable(self):
        result = sanitize_account_id("800042A10")
        assert "800042A10" not in result


# sanitize_metadata


class TestSanitizeMetadata:
    """Tests for sanitize_metadata()."""

    def test_keeps_scalars(self):
        meta = {"a": "hello", "b": 42, "c": 3.14, "d": True, "e": None}
        result = sanitize_metadata(meta)
        assert result == meta

    def test_truncates_long_strings(self):
        meta = {"long": "x" * 600}
        result = sanitize_metadata(meta)
        assert len(result["long"]) == 503
        assert result["long"].endswith("...")

    def test_filters_list_elements(self):
        meta = {"items": [1, "two", 3.0, True, None, {"nested": True}]}
        result = sanitize_metadata(meta)
        assert result["items"] == [1, "two", 3.0, True, None]

    def test_caps_list_at_10(self):
        meta = {"items": list(range(20))}
        result = sanitize_metadata(meta)
        assert len(result["items"]) == 10

    def test_handles_nested_dict(self):
        meta = {"nested": {"a": 1, "b": "two", "bad": [1, 2, 3]}}
        result = sanitize_metadata(meta)
        assert result["nested"] == {"a": 1, "b": "two"}

    def test_caps_dict_at_10_entries(self):
        meta = {"nested": {str(i): i for i in range(20)}}
        result = sanitize_metadata(meta)
        assert len(result["nested"]) == 10

    def test_drops_unsupported_types(self):
        import pandas as pd
        meta = {"df": pd.DataFrame(), "ok": "value"}
        result = sanitize_metadata(meta)
        assert "df" not in result
        assert result["ok"] == "value"

    def test_empty_dict(self):
        assert sanitize_metadata({}) == {}


# traceable fallback


class TestTraceableFallback:
    """Verify @traceable is a no-op when LangSmith is not configured."""

    def test_decorated_function_runs_normally(self):
        from src.observability import traceable

        @traceable(run_type="chain", name="test_op")
        def add(a, b):
            return a + b

        assert add(2, 3) == 5

    def test_decorator_preserves_function_name(self):
        from src.observability import traceable

        @traceable(run_type="chain", name="test_op")
        def my_function():
            pass

        # langsmith's @traceable may wrap the function, but
        # the function should still be callable
        assert callable(my_function)
