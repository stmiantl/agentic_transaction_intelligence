"""Tests for the Investigation Agent.

Covers:
7.  Investigation agent receives both tools.
8.  InvestigationReport validation rejects malformed output.
"""

import pytest

from src.schemas.investigation_report import InvestigationReport, EvidenceReference
from src.tools.model_analysis_tool import get_model_analysis
from src.tools.transaction_tool import get_account_transactions


class TestInvestigationAgentTools:
    """Test 7: The investigation agent is wired to both tools."""

    def test_agent_factory_uses_both_tools(self):
        """Verify the tool list contains both required tools."""
        from src.agents.investigation_agent import _INVESTIGATION_TOOLS

        tool_names = [t.name for t in _INVESTIGATION_TOOLS]
        assert "get_model_analysis" in tool_names
        assert "get_account_transactions" in tool_names

    def test_agent_factory_requires_model(self):
        """Agent factory raises ValueError when no model is provided."""
        import os
        from src.agents.investigation_agent import create_investigation_agent

        # Ensure env var is cleared
        env = os.environ.pop("LLM_MODEL", None)
        try:
            with pytest.raises(ValueError, match="No model provided"):
                create_investigation_agent(model=None)
        finally:
            if env is not None:
                os.environ["LLM_MODEL"] = env


class TestInvestigationReportSchema:
    """Test 8: InvestigationReport validation."""

    def _valid_report_data(self):
        return {
            "account_id": "ACCT_001",
            "executive_summary": "Account shows elevated risk.",
            "model_assessment": "The model scored this account at 0.85.",
            "risk_score": 0.85,
            "model_limitations": "Model score alone is not proof of fraud.",
            "supporting_indicators": [
                {
                    "indicator": "High risk score",
                    "evidence": [
                        {
                            "source": "model_analysis",
                            "field": "risk_score",
                            "value": "0.85",
                        }
                    ],
                }
            ],
            "mitigating_indicators": [],
            "transaction_observations": ["5 transactions in the lookback window."],
            "relevant_typologies": ["layering"],
            "recommended_next_steps": ["Review counterparty accounts."],
            "evidence_references": [
                {
                    "source": "model_analysis",
                    "field": "risk_score",
                    "value": "0.85",
                }
            ],
            "uncertainty_statement": "No KYC data available.",
            "draft_narrative": "Full narrative text here.",
        }

    def test_valid_report_parses(self):
        """A well-formed report passes validation."""
        report = InvestigationReport(**self._valid_report_data())
        assert report.account_id == "ACCT_001"
        assert report.risk_score == 0.85

    def test_missing_required_field_rejected(self):
        """Report without account_id is rejected."""
        data = self._valid_report_data()
        del data["account_id"]
        with pytest.raises(Exception):
            InvestigationReport(**data)

    def test_wrong_type_rejected(self):
        """Report with risk_score as string is rejected."""
        data = self._valid_report_data()
        data["risk_score"] = "not_a_number"
        with pytest.raises(Exception):
            InvestigationReport(**data)

    def test_evidence_reference_structure(self):
        """EvidenceReference requires source, field, and value."""
        ref = EvidenceReference(
            source="model_analysis", field="risk_score", value="0.85"
        )
        assert ref.source == "model_analysis"

        with pytest.raises(Exception):
            EvidenceReference(source="model_analysis")  # missing field & value
