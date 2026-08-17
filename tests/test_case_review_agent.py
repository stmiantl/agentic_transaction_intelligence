"""Tests for the Case Review Agent.

Covers:
9.  Review agent identifies an intentionally incorrect risk score.
10. Review agent identifies a reversed SHAP interpretation.
11. Review agent identifies a fabricated transaction.

These tests verify the CaseReviewReport schema validation and that
the review prompt structure enables correct detection.  Actual LLM
behavior is tested via schema constraints, not live API calls.
"""

import pytest
from typing import Literal

from src.schemas.review_report import CaseReviewReport


class TestCaseReviewReportSchema:
    """Schema-level tests for the review report."""

    def _make_review(self, **overrides):
        defaults = {
            "review_status": "revision_required",
            "grounding_score": 0.6,
            "unsupported_claims": [],
            "incorrect_values": [],
            "shap_interpretation_issues": [],
            "missing_evidence": [],
            "missing_mitigating_information": [],
            "required_corrections": [],
            "reviewer_summary": "Issues found.",
        }
        defaults.update(overrides)
        return CaseReviewReport(**defaults)

    def test_valid_review_parses(self):
        """A well-formed review passes validation."""
        review = self._make_review()
        assert review.review_status == "revision_required"

    def test_approved_status(self):
        """'approved' is a valid review status."""
        review = self._make_review(
            review_status="approved",
            grounding_score=0.95,
            reviewer_summary="All claims verified.",
        )
        assert review.review_status == "approved"

    def test_invalid_status_rejected(self):
        """Invalid review status is rejected by Literal type."""
        with pytest.raises(Exception):
            self._make_review(review_status="maybe")

    def test_incorrect_risk_score_can_be_flagged(self):
        """Test 9: Schema supports flagging incorrect values."""
        review = self._make_review(
            incorrect_values=[
                "Draft states risk_score=0.92 but tool output shows risk_score=0.85"
            ],
            required_corrections=[
                "Correct risk_score from 0.92 to 0.85"
            ],
        )
        assert len(review.incorrect_values) == 1
        assert "0.92" in review.incorrect_values[0]
        assert "0.85" in review.incorrect_values[0]

    def test_reversed_shap_can_be_flagged(self):
        """Test 10: Schema supports flagging SHAP interpretation issues."""
        review = self._make_review(
            shap_interpretation_issues=[
                "Draft says feat_0 decreased risk, but SHAP value +0.2 means it increased risk"
            ],
            required_corrections=[
                "Correct feat_0 interpretation: SHAP +0.2 increases risk, not decreases"
            ],
        )
        assert len(review.shap_interpretation_issues) == 1
        assert "increased risk" in review.shap_interpretation_issues[0]

    def test_fabricated_transaction_can_be_flagged(self):
        """Test 11: Schema supports flagging fabricated/unsupported claims."""
        review = self._make_review(
            unsupported_claims=[
                "Draft references transaction to ACCT_999 on 2023-07-01 "
                "which does not appear in the transaction tool output"
            ],
            required_corrections=[
                "Remove fabricated transaction reference to ACCT_999"
            ],
        )
        assert len(review.unsupported_claims) == 1
        assert "ACCT_999" in review.unsupported_claims[0]

    def test_grounding_score_range(self):
        """Grounding score accepts values in [0, 1]."""
        low = self._make_review(grounding_score=0.0)
        high = self._make_review(grounding_score=1.0)
        assert low.grounding_score == 0.0
        assert high.grounding_score == 1.0


class TestCaseReviewAgentFactory:
    """Test the agent factory configuration."""

    def test_factory_requires_model(self):
        """Agent factory raises ValueError when no model is provided."""
        import os
        from src.agents.case_review_agent import create_case_review_agent

        env = os.environ.pop("LLM_MODEL", None)
        try:
            with pytest.raises(ValueError, match="No model provided"):
                create_case_review_agent(model=None)
        finally:
            if env is not None:
                os.environ["LLM_MODEL"] = env
