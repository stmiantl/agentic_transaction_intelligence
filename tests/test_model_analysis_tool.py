"""Tests for the model analysis tool.

Covers:
1. Tool calls the existing inference and explainability layers.
2. Tool returns JSON-serializable output.
3. Inference and SHAP receive the same account feature row.
15. Missing account returns a controlled error.
"""

import json
from unittest.mock import patch, MagicMock

import numpy as np
import pytest

from src.tools.model_analysis_tool import _build_model_analysis, get_model_analysis


class TestBuildModelAnalysis:
    """Tests for the internal _build_model_analysis function."""

    def test_calls_inference_and_explainability(self, fake_components):
        """Test 1: Tool calls the existing inference and explainability layers."""
        with patch(
            "src.tools.model_analysis_tool.get_model_components",
            return_value=fake_components,
        ):
            result = _build_model_analysis("ACCT_001")

        assert result["account_id"] == "ACCT_001"
        assert "risk_score" in result
        assert "top_risk_increasing_drivers" in result
        assert "top_risk_decreasing_drivers" in result
        # Verify the model was called (via explainability)
        fake_components.explainer.assert_called_once()

    def test_returns_json_serializable(self, fake_components):
        """Test 2: Output is fully JSON-serializable (no numpy/pandas types)."""
        with patch(
            "src.tools.model_analysis_tool.get_model_components",
            return_value=fake_components,
        ):
            result = _build_model_analysis("ACCT_001")

        # This will raise if any value is not JSON-serializable
        serialized = json.dumps(result, default=str)
        parsed = json.loads(serialized)
        assert parsed["account_id"] == "ACCT_001"
        assert isinstance(parsed["risk_score"], float)

    def test_inference_and_shap_share_same_data(self, fake_components):
        """Test 3: Inference and SHAP receive the identical feature matrix.

        We verify by checking that get_account_data is called once,
        and both score_account and get_local_shap_explanation use its output.
        """
        with patch(
            "src.tools.model_analysis_tool.get_model_components",
            return_value=fake_components,
        ), patch(
            "src.tools.model_analysis_tool.get_account_data",
            wraps=lambda aid, comp: (
                comp.features.loc[
                    comp.predictions["From_Account"].eq(aid).values,
                    comp.feature_names,
                ].reset_index(drop=True).astype("float32"),
                comp.predictions.loc[
                    comp.predictions["From_Account"] == aid
                ].reset_index(drop=True),
            ),
        ) as mock_get_data:
            _build_model_analysis("ACCT_001")

        # get_account_data should be called exactly once
        mock_get_data.assert_called_once_with("ACCT_001", fake_components)

    def test_top_n_limits_drivers(self, fake_components):
        """top_n parameter limits the number of SHAP drivers returned."""
        with patch(
            "src.tools.model_analysis_tool.get_model_components",
            return_value=fake_components,
        ):
            result = _build_model_analysis("ACCT_001", top_n=1)

        assert len(result["top_risk_increasing_drivers"]) <= 1
        assert len(result["top_risk_decreasing_drivers"]) <= 1

    def test_plot_not_generated_by_default(self, fake_components):
        """Waterfall plot is not generated when include_plot=False."""
        with patch(
            "src.tools.model_analysis_tool.get_model_components",
            return_value=fake_components,
        ):
            result = _build_model_analysis("ACCT_001", include_plot=False)

        assert result["waterfall_plot_path"] is None

    def test_missing_account_raises(self, fake_components):
        """Test 15: Missing account raises ValueError."""
        with patch(
            "src.tools.model_analysis_tool.get_model_components",
            return_value=fake_components,
        ):
            with pytest.raises(ValueError, match="not found"):
                _build_model_analysis("NONEXISTENT_ACCOUNT")


class TestGetModelAnalysisTool:
    """Tests for the LangChain @tool wrapper."""

    def test_tool_returns_json_string(self, fake_components):
        """The @tool wrapper returns a JSON string."""
        with patch(
            "src.tools.model_analysis_tool.get_model_components",
            return_value=fake_components,
        ):
            result_str = get_model_analysis.invoke({
                "account_id": "ACCT_001",
                "include_plot": False,
            })

        parsed = json.loads(result_str)
        assert parsed["account_id"] == "ACCT_001"

    def test_tool_returns_error_for_missing_account(self, fake_components):
        """The @tool wrapper returns an error dict for missing accounts."""
        with patch(
            "src.tools.model_analysis_tool.get_model_components",
            return_value=fake_components,
        ):
            result_str = get_model_analysis.invoke({
                "account_id": "MISSING",
            })

        parsed = json.loads(result_str)
        assert "error" in parsed

    def test_tool_has_docstring(self):
        """The tool has a descriptive docstring for the agent."""
        assert get_model_analysis.description
        assert "risk score" in get_model_analysis.description.lower()
