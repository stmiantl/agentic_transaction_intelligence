"""Tests for the LangGraph investigation workflow.

Covers:
12. LangGraph routes approved reports to finalize.
13. LangGraph routes rejected reports to revise.
14. LangGraph stops after max_revisions.
15. Missing artifacts return controlled errors.
"""

import pytest

from src.workflow.state import InvestigationState
from src.workflow.routing import after_review, after_gather
from src.workflow.nodes import finalize, finalize_with_warnings


class TestRoutingLogic:
    """Tests for the conditional routing functions."""

    def test_approved_routes_to_finalize(self):
        """Test 12: Approved review routes to 'finalize'."""
        state: InvestigationState = {
            "account_id": "ACCT_001",
            "review_report": {"review_status": "approved"},
            "revision_count": 0,
            "max_revisions": 2,
        }
        assert after_review(state) == "finalize"

    def test_revision_required_routes_to_revise(self):
        """Test 13: Rejected review routes to 'revise' when budget remains."""
        state: InvestigationState = {
            "account_id": "ACCT_001",
            "review_report": {"review_status": "revision_required"},
            "revision_count": 0,
            "max_revisions": 2,
        }
        assert after_review(state) == "revise"

    def test_max_revisions_routes_to_warnings(self):
        """Test 14: Routes to 'finalize_with_warnings' when max revisions reached."""
        state: InvestigationState = {
            "account_id": "ACCT_001",
            "review_report": {"review_status": "revision_required"},
            "revision_count": 2,
            "max_revisions": 2,
        }
        assert after_review(state) == "finalize_with_warnings"

    def test_revision_count_at_boundary(self):
        """Exactly at max_revisions stops, one below continues."""
        # At boundary → stop
        at_max: InvestigationState = {
            "account_id": "ACCT_001",
            "review_report": {"review_status": "revision_required"},
            "revision_count": 3,
            "max_revisions": 3,
        }
        assert after_review(at_max) == "finalize_with_warnings"

        # One below → revise
        below_max: InvestigationState = {
            "account_id": "ACCT_001",
            "review_report": {"review_status": "revision_required"},
            "revision_count": 2,
            "max_revisions": 3,
        }
        assert after_review(below_max) == "revise"

    def test_gather_failure_routes_to_warnings(self):
        """Test 15: Failed evidence gathering routes to finalize_with_warnings."""
        state: InvestigationState = {
            "account_id": "ACCT_001",
            "status": "failed",
            "errors": ["Model analysis failed: missing artifact"],
        }
        assert after_gather(state) == "finalize_with_warnings"

    def test_gather_success_routes_to_investigate(self):
        """Successful evidence gathering routes to investigate."""
        state: InvestigationState = {
            "account_id": "ACCT_001",
            "status": "investigating",
            "errors": [],
        }
        assert after_gather(state) == "investigate"


class TestFinalizeNodes:
    """Tests for the finalize and finalize_with_warnings nodes."""

    def test_finalize_sets_approved(self):
        """Finalize packages the draft with 'approved' status."""
        state: InvestigationState = {
            "account_id": "ACCT_001",
            "draft_report": {
                "account_id": "ACCT_001",
                "risk_score": 0.85,
                "draft_narrative": "Investigation narrative.",
            },
            "review_report": {
                "review_status": "approved",
                "grounding_score": 0.95,
            },
        }
        result = finalize(state)
        assert result["status"] == "finalized"
        assert result["final_report"]["review_status"] == "approved"
        assert result["final_report"]["grounding_score"] == 0.95

    def test_finalize_with_warnings_preserves_issues(self):
        """Finalize with warnings includes unresolved corrections."""
        state: InvestigationState = {
            "account_id": "ACCT_001",
            "draft_report": {"account_id": "ACCT_001", "risk_score": 0.85},
            "review_report": {
                "review_status": "revision_required",
                "grounding_score": 0.6,
                "required_corrections": ["Fix risk score"],
            },
            "revision_count": 2,
            "errors": [],
        }
        result = finalize_with_warnings(state)
        assert result["status"] == "finalized"
        assert result["final_report"]["review_status"] == "accepted_with_warnings"
        assert "Fix risk score" in result["final_report"]["unresolved_issues"]
        assert any("unresolved" in e for e in result["errors"])


class TestGraphCompilation:
    """Test that the graph compiles without errors."""

    def test_graph_compiles(self):
        """The graph builds and compiles successfully."""
        from src.workflow.graph import build_investigation_graph

        graph = build_investigation_graph(max_revisions=1)
        assert graph is not None

    def test_graph_has_expected_nodes(self):
        """The compiled graph contains all required node names."""
        from src.workflow.graph import build_investigation_graph

        graph = build_investigation_graph()
        # LangGraph compiled graphs expose nodes via get_graph()
        node_names = set(graph.get_graph().nodes.keys())
        expected = {
            "gather_evidence", "investigate", "review",
            "revise", "finalize", "finalize_with_warnings",
        }
        assert expected.issubset(node_names)
