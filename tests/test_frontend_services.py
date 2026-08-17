"""Tests for the frontend application service layer and chat routing.

All tests are deterministic — no live API calls, no LLM invocations.
"""

import json
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch, PropertyMock

import pytest

from frontend.services.app_service import (
    AMLApplicationService,
    FinCENKnowledgeStatus,
    MAX_FINCEN_AGE,
)


# ═══════════════════════════════════════════════════════════════════
# FINCEN FRESHNESS TESTS
# ═══════════════════════════════════════════════════════════════════

class TestFinCENFreshness:
    """Tests for the 7-day FinCEN freshness calculation."""

    def test_fresh_when_synced_recently(self):
        service = AMLApplicationService()
        recent_ts = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()

        registry = {f"url{i}": f"hash{i}" for i in range(5)}
        sync_meta = {"last_sync_timestamp": recent_ts}
        with patch.object(service, "_read_fincen_files", return_value=(registry, sync_meta)):
            status = service.get_fincen_status()
            assert status.is_fresh is True
            assert status.documents_indexed == 5

    def test_stale_when_synced_over_7_days_ago(self):
        service = AMLApplicationService()
        old_ts = (datetime.now(timezone.utc) - timedelta(days=10)).isoformat()

        registry = {f"url{i}": f"hash{i}" for i in range(5)}
        sync_meta = {"last_sync_timestamp": old_ts}
        with patch.object(service, "_read_fincen_files", return_value=(registry, sync_meta)):
            status = service.get_fincen_status()
            assert status.is_fresh is False

    def test_stale_when_never_synced(self):
        service = AMLApplicationService()

        with patch.object(service, "_read_fincen_files", return_value=({}, {})):
            status = service.get_fincen_status()
            assert status.is_fresh is False
            assert status.last_successful_sync is None

    def test_fresh_at_exactly_7_days(self):
        service = AMLApplicationService()
        boundary_ts = (datetime.now(timezone.utc) - timedelta(days=7)).isoformat()

        registry = {f"url{i}": f"hash{i}" for i in range(3)}
        sync_meta = {"last_sync_timestamp": boundary_ts}
        with patch.object(service, "_read_fincen_files", return_value=(registry, sync_meta)):
            status = service.get_fincen_status()
            assert status.is_fresh is True

    def test_max_fincen_age_is_7_days(self):
        assert MAX_FINCEN_AGE == timedelta(days=7)


class TestEnsureFinCENFresh:
    """Tests for the ensure_fincen_fresh() sync logic."""

    def test_skips_sync_when_fresh(self):
        service = AMLApplicationService()
        recent_ts = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()

        registry = {f"url{i}": f"hash{i}" for i in range(5)}
        sync_meta = {"last_sync_timestamp": recent_ts}
        with patch.object(service, "_read_fincen_files", return_value=(registry, sync_meta)):
            result = service.ensure_fincen_fresh()
            assert result["action"] == "skipped"
            assert result["error"] is None

    def test_triggers_sync_when_stale(self):
        service = AMLApplicationService()
        old_ts = (datetime.now(timezone.utc) - timedelta(days=10)).isoformat()
        fresh_ts = datetime.now(timezone.utc).isoformat()

        call_count = [0]
        def mock_read():
            call_count[0] += 1
            if call_count[0] == 1:
                return (
                    {f"url{i}": f"hash{i}" for i in range(5)},
                    {"last_sync_timestamp": old_ts},
                )
            return (
                {f"url{i}": f"hash{i}" for i in range(7)},
                {"last_sync_timestamp": fresh_ts},
            )

        with patch.object(service, "_read_fincen_files", side_effect=mock_read):
            with patch("src.rag.ingest.ingest_fincen_reports") as mock_ingest:
                mock_result = MagicMock()
                mock_result.to_dict.return_value = {
                    "total_discovered": 10, "newly_ingested": 2,
                    "skipped_unchanged": 8, "failed": 0, "total_chunks": 50,
                    "errors": [],
                }
                mock_ingest.return_value = mock_result
                with patch("src.rag.vectorstore.reset_vectorstore"):
                    result = service.ensure_fincen_fresh()

            assert result["action"] == "synced"
            assert result["error"] is None
            mock_ingest.assert_called_once_with(force=False)

    def test_falls_back_on_sync_failure(self):
        service = AMLApplicationService()
        old_ts = (datetime.now(timezone.utc) - timedelta(days=10)).isoformat()

        registry = {f"url{i}": f"hash{i}" for i in range(5)}
        sync_meta = {"last_sync_timestamp": old_ts}
        with patch.object(service, "_read_fincen_files", return_value=(registry, sync_meta)):
            with patch("src.rag.ingest.ingest_fincen_reports") as mock_ingest:
                mock_ingest.side_effect = Exception("Network error")
                with patch("src.rag.vectorstore.reset_vectorstore"):
                    result = service.ensure_fincen_fresh()

            assert result["action"] == "failed"
            assert "Network error" in result["error"]
            assert result["status"].documents_indexed == 5

    def test_force_triggers_sync_even_when_fresh(self):
        service = AMLApplicationService()
        recent_ts = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()

        registry = {f"url{i}": f"hash{i}" for i in range(5)}
        sync_meta = {"last_sync_timestamp": recent_ts}
        with patch.object(service, "_read_fincen_files", return_value=(registry, sync_meta)):
            with patch("src.rag.ingest.ingest_fincen_reports") as mock_ingest:
                mock_result = MagicMock()
                mock_result.to_dict.return_value = {"newly_ingested": 0}
                mock_ingest.return_value = mock_result
                with patch("src.rag.vectorstore.reset_vectorstore"):
                    result = service.ensure_fincen_fresh(force=True)

            assert result["action"] == "synced"
            mock_ingest.assert_called_once_with(force=True)


# ═══════════════════════════════════════════════════════════════════
# ACCOUNT VALIDATION TESTS
# ═══════════════════════════════════════════════════════════════════

class TestAccountValidation:
    """Tests for account ID validation."""

    def test_empty_account_id(self):
        service = AMLApplicationService()
        is_valid, msg = service.validate_account_id("")
        assert is_valid is False
        assert "Please enter" in msg

    def test_whitespace_only_account_id(self):
        service = AMLApplicationService()
        is_valid, msg = service.validate_account_id("   ")
        assert is_valid is False
        assert "Please enter" in msg

    def test_valid_account_id(self):
        service = AMLApplicationService()

        with patch("src.models.loader.get_model_components") as mock_comp:
            mock_comp.return_value = MagicMock()
            with patch("src.models.inference.get_account_data") as mock_acct:
                mock_acct.return_value = (MagicMock(), MagicMock())
                is_valid, msg = service.validate_account_id("ACCT_001")
                assert is_valid is True
                assert msg == ""

    def test_nonexistent_account_id(self):
        service = AMLApplicationService()

        with patch("src.models.loader.get_model_components") as mock_comp:
            mock_comp.return_value = MagicMock()
            with patch("src.models.inference.get_account_data") as mock_acct:
                mock_acct.side_effect = ValueError("Account not found")
                is_valid, msg = service.validate_account_id("FAKE_ACCT")
                assert is_valid is False
                assert "not found" in msg

    def test_model_not_loaded(self):
        service = AMLApplicationService()

        with patch("src.models.loader.get_model_components") as mock_comp:
            mock_comp.side_effect = FileNotFoundError("model missing")
            is_valid, msg = service.validate_account_id("ACCT_001")
            assert is_valid is False
            assert "Model" in msg


# ═══════════════════════════════════════════════════════════════════
# CHAT ROUTER SCHEMA TESTS
# ═══════════════════════════════════════════════════════════════════

class TestChatRouteSchema:
    """Tests for the ChatRoute Pydantic model."""

    def test_valid_single_agent(self):
        from src.schemas.chat_router import ChatRoute

        route = ChatRoute(
            agents=["investigation"],
            requires_account_id=True,
            rationale="User asked about a specific account.",
        )
        assert route.agents == ["investigation"]
        assert route.requires_account_id is True

    def test_valid_multiple_agents(self):
        from src.schemas.chat_router import ChatRoute

        route = ChatRoute(
            agents=["investigation", "fincen_intelligence"],
            requires_account_id=True,
            rationale="Needs both case data and FinCEN context.",
        )
        assert len(route.agents) == 2

    def test_empty_agents_for_general_question(self):
        from src.schemas.chat_router import ChatRoute

        route = ChatRoute(
            agents=[],
            requires_account_id=False,
            rationale="General knowledge question.",
        )
        assert route.agents == []
        assert route.requires_account_id is False

    def test_all_three_agents(self):
        from src.schemas.chat_router import ChatRoute

        route = ChatRoute(
            agents=["investigation", "data_analysis", "fincen_intelligence"],
            requires_account_id=True,
            rationale="Complex question needing all agents.",
        )
        assert len(route.agents) == 3

    def test_invalid_agent_name_rejected(self):
        from src.schemas.chat_router import ChatRoute

        with pytest.raises(Exception):
            ChatRoute(
                agents=["nonexistent_agent"],
                requires_account_id=False,
                rationale="Should fail.",
            )

    def test_serializable(self):
        from src.schemas.chat_router import ChatRoute

        route = ChatRoute(
            agents=["data_analysis"],
            requires_account_id=False,
            rationale="Dataset question.",
        )
        d = route.model_dump()
        json_str = json.dumps(d)
        assert json.loads(json_str) == d


# ═══════════════════════════════════════════════════════════════════
# CHAT ROUTER LOGIC TESTS
# ═══════════════════════════════════════════════════════════════════

class TestChatRouterExecution:
    """Tests for the chat execution logic."""

    def test_no_agents_returns_direct_response(self):
        from src.workflow.chat_router import execute_chat
        from src.schemas.chat_router import ChatRoute

        route = ChatRoute(
            agents=[], requires_account_id=False, rationale="General question",
        )

        mock_model = MagicMock()
        mock_model.invoke.return_value = MagicMock(content="SHAP stands for...")

        response = execute_chat(
            question="What is SHAP?",
            route=route,
            model=mock_model,
        )
        assert "SHAP" in response
        mock_model.invoke.assert_called_once()

    def test_requires_account_id_but_none_provided(self):
        from src.workflow.chat_router import execute_chat
        from src.schemas.chat_router import ChatRoute

        route = ChatRoute(
            agents=["investigation"],
            requires_account_id=True,
            rationale="Needs account data.",
        )

        mock_model = MagicMock()
        response = execute_chat(
            question="Why is the account risky?",
            route=route,
            account_id=None,
            model=mock_model,
        )
        assert "account id" in response.lower()

    def test_single_agent_invocation(self):
        from src.workflow.chat_router import execute_chat
        from src.schemas.chat_router import ChatRoute

        route = ChatRoute(
            agents=["fincen_intelligence"],
            requires_account_id=False,
            rationale="FinCEN question.",
        )

        mock_model = MagicMock()
        mock_model.invoke.return_value = MagicMock(content="Synthesized response.")

        with patch("src.workflow.chat_router._invoke_agent") as mock_invoke:
            mock_invoke.return_value = '{"insights": []}'
            response = execute_chat(
                question="What are ransomware trends?",
                route=route,
                model=mock_model,
            )
            mock_invoke.assert_called_once_with(
                "fincen_intelligence", "What are ransomware trends?", None,
            )

    def test_multi_agent_synthesis(self):
        from src.workflow.chat_router import execute_chat
        from src.schemas.chat_router import ChatRoute

        route = ChatRoute(
            agents=["investigation", "fincen_intelligence"],
            requires_account_id=True,
            rationale="Need both.",
        )

        mock_model = MagicMock()
        mock_model.invoke.return_value = MagicMock(content="Combined analysis...")

        with patch("src.workflow.chat_router._invoke_agent") as mock_invoke:
            mock_invoke.return_value = '{"result": "data"}'
            response = execute_chat(
                question="Compare account to FinCEN typologies",
                route=route,
                account_id="ACCT_001",
                model=mock_model,
            )
            assert mock_invoke.call_count == 2

    def test_agent_failure_handled(self):
        from src.workflow.chat_router import execute_chat
        from src.schemas.chat_router import ChatRoute

        route = ChatRoute(
            agents=["data_analysis"],
            requires_account_id=False,
            rationale="Dataset question.",
        )

        mock_model = MagicMock()
        mock_model.invoke.return_value = MagicMock(content="Despite the error...")

        with patch("src.workflow.chat_router._invoke_agent") as mock_invoke:
            mock_invoke.side_effect = Exception("Agent crashed")
            response = execute_chat(
                question="What features matter?",
                route=route,
                model=mock_model,
            )
            # Should still produce a response (synthesis handles the error)
            assert isinstance(response, str)


# ═══════════════════════════════════════════════════════════════════
# SERVICE DELEGATION TESTS
# ═══════════════════════════════════════════════════════════════════

class TestServiceDelegation:
    """Tests that the service correctly delegates to backend."""

    def test_investigate_delegates_to_graph(self):
        service = AMLApplicationService()

        mock_graph = MagicMock()
        mock_graph.invoke.return_value = {
            "status": "finalized",
            "final_report": {"account_id": "ACCT_001", "risk_score": 0.9},
        }

        with patch("src.workflow.graph.build_investigation_graph") as mock_build:
            mock_build.return_value = mock_graph
            result = service.investigate_account("ACCT_001")

        mock_build.assert_called_once_with(max_revisions=1)
        assert result["status"] == "finalized"
        assert result["final_report"]["account_id"] == "ACCT_001"

    def test_analyze_dataset_delegates_to_agent(self):
        service = AMLApplicationService()

        mock_agent = MagicMock()
        mock_analysis = MagicMock()
        mock_analysis.model_dump.return_value = {
            "dataset_summary": "Test summary",
            "key_insights": [],
        }
        mock_agent.invoke.return_value = {"structured_response": mock_analysis}

        with patch("src.agents.data_analysis_agent.create_data_analysis_agent") as mock_create:
            mock_create.return_value = mock_agent
            with patch("src.tools.data_analysis_tools.reset_run_id"):
                with patch("src.tools.data_analysis_tools._get_output_dir") as mock_dir:
                    mock_dir.return_value = "/tmp/test"
                    result = service.analyze_dataset()

        assert result["report"]["dataset_summary"] == "Test summary"
        assert result["error"] is None

    def test_chat_delegates_to_router(self):
        """Test that ambiguous questions fall back to LLM router."""
        service = AMLApplicationService()

        # Force fast_route to return None (uncertain) so we hit the LLM router
        with patch("src.workflow.chat_router.fast_route", return_value=None):
            with patch("src.workflow.chat_router.route_chat_message") as mock_route:
                from src.schemas.chat_router import ChatRoute
                mock_route.return_value = ChatRoute(
                    agents=[], requires_account_id=False, rationale="General",
                )
                with patch("src.workflow.chat_router.execute_chat") as mock_exec:
                    mock_exec.return_value = "Test response"
                    result = service.chat("How does the AML investigation workflow function?")

        assert result["response"] == "Test response"
        assert result["agents_used"] == []
        assert result["error"] is None

    def test_chat_fast_routes_general_questions(self):
        """Test that general knowledge questions use direct_llm route."""
        service = AMLApplicationService()

        with patch("src.workflow.chat_router.fast_route", return_value="direct_llm"):
            with patch("src.workflow.chat_router.direct_llm_response") as mock_direct:
                mock_direct.return_value = "SHAP stands for SHapley Additive exPlanations."
                result = service.chat("What does SHAP mean?")

        assert result["response"] == "SHAP stands for SHapley Additive exPlanations."
        assert result["agents_used"] == []
        assert result["error"] is None

    def test_chat_handles_errors(self):
        service = AMLApplicationService()

        # Force fast_route to return None, then LLM router fails
        with patch("src.workflow.chat_router.fast_route", return_value=None):
            with patch("src.workflow.chat_router.route_chat_message") as mock_route:
                mock_route.side_effect = Exception("LLM unavailable")
                result = service.chat("What is the fraud rate in the dataset?")

        assert result["response"] is None
        assert "LLM unavailable" in result["error"]


# ═══════════════════════════════════════════════════════════════════
# SYSTEM STATUS TESTS
# ═══════════════════════════════════════════════════════════════════

class TestSystemStatus:
    """Tests for the system status check."""

    def test_all_systems_ready(self):
        service = AMLApplicationService()

        with patch("pathlib.Path.glob", return_value=[Path("model.joblib")]):
            with patch("pathlib.Path.exists", return_value=True):
                with patch.object(service, "get_fincen_status") as mock_fincen:
                    mock_fincen.return_value = FinCENKnowledgeStatus(
                        last_successful_sync=datetime.now(timezone.utc),
                        documents_indexed=5,
                        is_fresh=True,
                        document_urls=[],
                    )
                    status = service.get_system_status()

        assert status.model_loaded is True
        assert status.dataset_ready is True
        assert status.fincen_kb_ready is True

    def test_model_not_loaded(self):
        service = AMLApplicationService()

        with patch("pathlib.Path.glob", return_value=[]):
            with patch("pathlib.Path.exists", return_value=True):
                with patch.object(service, "get_fincen_status") as mock_fincen:
                    mock_fincen.return_value = FinCENKnowledgeStatus(
                        last_successful_sync=None, documents_indexed=0,
                        is_fresh=False, document_urls=[],
                    )
                    status = service.get_system_status()

        assert status.model_loaded is False
        assert "not found" in status.model_error.lower()


# ═══════════════════════════════════════════════════════════════════
# SYNC TIMESTAMP TESTS
# ═══════════════════════════════════════════════════════════════════

class TestSyncTimestamp:
    """Tests for the sync timestamp infrastructure."""

    def test_sync_metadata_roundtrip(self):
        from src.rag.vectorstore import load_sync_metadata, save_sync_metadata

        with tempfile.TemporaryDirectory() as tmpdir:
            ts = datetime.now(timezone.utc).isoformat()
            save_sync_metadata({"last_sync_timestamp": ts}, tmpdir)
            loaded = load_sync_metadata(tmpdir)
            assert loaded["last_sync_timestamp"] == ts

    def test_sync_metadata_missing_returns_empty(self):
        from src.rag.vectorstore import load_sync_metadata

        with tempfile.TemporaryDirectory() as tmpdir:
            loaded = load_sync_metadata(tmpdir)
            assert loaded == {}

    def test_get_sync_status_includes_timestamp(self):
        from src.rag.ingest import get_sync_status
        from src.rag.vectorstore import save_hash_registry, save_sync_metadata

        with tempfile.TemporaryDirectory() as tmpdir:
            save_hash_registry({"url1": "hash1"}, tmpdir)
            ts = datetime.now(timezone.utc).isoformat()
            save_sync_metadata({"last_sync_timestamp": ts}, tmpdir)

            status = get_sync_status(tmpdir)
            assert status["last_sync_timestamp"] == ts
            assert status["indexed_documents"] == 1

    def test_get_sync_status_no_timestamp(self):
        from src.rag.ingest import get_sync_status

        with tempfile.TemporaryDirectory() as tmpdir:
            status = get_sync_status(tmpdir)
            assert status["last_sync_timestamp"] is None
