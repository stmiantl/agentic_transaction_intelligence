"""Tests for the data analysis tools.

Covers:
- Dataset profiling (row/column counts, dtypes, target distribution, missing values)
- Numerical summary (overall and by target)
- Categorical summary (with and without target rate, max_categories limit)
- Correlation analysis (auto-detect, specific features, top_n limit)
- Target comparison (numerical and categorical features)
- Outlier analysis (IQR method, bounds, target rate among outliers)
- Visualization generation (all plot types, error cases, file output)
- Helper functions (parse, validate)
- Error handling (missing features, empty data, invalid inputs)
- Schema validation (DataAnalysisResult, DataInsight, PlotResult)
"""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from src.tools.data_analysis_tools import (
    _build_dataset_profile,
    _build_numeric_summary,
    _build_categorical_summary,
    _build_correlation_analysis,
    _build_target_comparison,
    _build_outlier_analysis,
    _build_visualization,
    _parse_feature_list,
    _validate_features,
    dataset_profile,
    numeric_summary,
    categorical_summary,
    correlation_analysis,
    target_comparison,
    outlier_analysis,
    generate_visualization,
    reset_run_id,
    TARGET_COLUMN,
)


@pytest.fixture
def analysis_dataset():
    """Create a DataFrame for testing data analysis tools."""
    rng = np.random.RandomState(42)
    n = 200

    return pd.DataFrame({
        "Timestamp": pd.date_range("2023-01-01", periods=n, freq="h"),
        "From_Account": rng.choice(["ACCT_A", "ACCT_B", "ACCT_C", "ACCT_D"], n),
        "To_Account": rng.choice(["ACCT_X", "ACCT_Y", "ACCT_Z"], n),
        "Amount_Paid": rng.exponential(5000, n).round(2),
        "Amount_Received": rng.exponential(5000, n).round(2),
        "Payment_Currency": rng.choice(["USD", "EUR", "GBP"], n),
        "Payment_Format": rng.choice(["Wire", "ACH", "Check"], n),
        "Is_Laundering": rng.choice([0, 0, 0, 0, 0, 0, 0, 0, 0, 1], n),
        "From_Bank": rng.choice([100, 200, 300], n),
        "To_Bank": rng.choice([400, 500, 600], n),
    })


@pytest.fixture
def empty_dataset():
    """Create an empty DataFrame with the expected columns."""
    return pd.DataFrame({
        "Timestamp": pd.Series(dtype="datetime64[ns]"),
        "From_Account": pd.Series(dtype="str"),
        "Amount_Paid": pd.Series(dtype="float64"),
        "Is_Laundering": pd.Series(dtype="int64"),
    })


@pytest.fixture(autouse=True)
def _reset_run():
    """Reset the run ID before each test."""
    reset_run_id()


# Helper tests


class TestParseFeatureList:
    """Tests for _parse_feature_list."""

    def test_comma_separated(self):
        assert _parse_feature_list("a, b, c") == ["a", "b", "c"]

    def test_single_feature(self):
        assert _parse_feature_list("amount") == ["amount"]

    def test_empty_string(self):
        assert _parse_feature_list("") == []

    def test_strips_whitespace(self):
        assert _parse_feature_list("  a , b ") == ["a", "b"]

    def test_ignores_empty_segments(self):
        assert _parse_feature_list("a,,b,") == ["a", "b"]


class TestValidateFeatures:
    """Tests for _validate_features."""

    def test_valid_features(self, analysis_dataset):
        result = _validate_features(analysis_dataset, ["Amount_Paid", "Amount_Received"])
        assert result == ["Amount_Paid", "Amount_Received"]

    def test_mixed_valid_invalid(self, analysis_dataset):
        result = _validate_features(analysis_dataset, ["Amount_Paid", "NONEXISTENT"])
        assert result == ["Amount_Paid"]

    def test_all_invalid_raises(self, analysis_dataset):
        with pytest.raises(ValueError, match="None of the requested features"):
            _validate_features(analysis_dataset, ["FAKE_1", "FAKE_2"])


# Dataset Profile


class TestDatasetProfile:
    """Tests for _build_dataset_profile."""

    def test_row_and_column_count(self, analysis_dataset):
        result = _build_dataset_profile(analysis_dataset)
        assert result["row_count"] == 200
        assert result["column_count"] == len(analysis_dataset.columns)

    def test_column_info(self, analysis_dataset):
        result = _build_dataset_profile(analysis_dataset)
        col_names = [c["name"] for c in result["columns"]]
        assert "Amount_Paid" in col_names
        assert "Is_Laundering" in col_names

    def test_numerical_columns_detected(self, analysis_dataset):
        result = _build_dataset_profile(analysis_dataset)
        assert "Amount_Paid" in result["numerical_columns"]
        assert "Amount_Received" in result["numerical_columns"]

    def test_categorical_columns_detected(self, analysis_dataset):
        result = _build_dataset_profile(analysis_dataset)
        assert "Payment_Currency" in result["categorical_columns"]
        assert "From_Account" in result["categorical_columns"]

    def test_datetime_columns_detected(self, analysis_dataset):
        result = _build_dataset_profile(analysis_dataset)
        assert "Timestamp" in result["datetime_columns"]

    def test_target_distribution(self, analysis_dataset):
        result = _build_dataset_profile(analysis_dataset)
        assert result["target_column"] == "Is_Laundering"
        assert "target_distribution" in result
        assert "target_positive_rate" in result
        assert 0 <= result["target_positive_rate"] <= 1

    def test_missing_values_counted(self, analysis_dataset):
        df = analysis_dataset.copy()
        df.loc[0:9, "Amount_Paid"] = np.nan
        result = _build_dataset_profile(df)
        paid_info = [c for c in result["columns"] if c["name"] == "Amount_Paid"][0]
        assert paid_info["missing_count"] == 10
        assert paid_info["missing_rate"] == 0.05

    def test_empty_dataset(self, empty_dataset):
        result = _build_dataset_profile(empty_dataset)
        assert result["row_count"] == 0
        assert result["column_count"] == len(empty_dataset.columns)

    def test_duplicate_count(self, analysis_dataset):
        result = _build_dataset_profile(analysis_dataset)
        assert "duplicate_rows" in result
        assert result["duplicate_rows"] >= 0

    def test_json_serializable(self, analysis_dataset):
        result = _build_dataset_profile(analysis_dataset)
        serialized = json.dumps(result, default=str)
        parsed = json.loads(serialized)
        assert parsed["row_count"] == 200


# Numeric Summary


class TestNumericSummary:
    """Tests for _build_numeric_summary."""

    def test_basic_statistics(self, analysis_dataset):
        result = _build_numeric_summary(analysis_dataset, ["Amount_Paid"])
        stats = result["overall"]["Amount_Paid"]
        for key in ["mean", "median", "std", "min", "max", "p25", "p75", "p95", "skewness"]:
            assert key in stats
        assert stats["count"] == 200

    def test_by_target(self, analysis_dataset):
        result = _build_numeric_summary(
            analysis_dataset, ["Amount_Paid"], by_target=True,
        )
        assert result["by_target"] is True
        assert "0" in result["groups"]
        assert "1" in result["groups"]

    def test_multiple_features(self, analysis_dataset):
        result = _build_numeric_summary(
            analysis_dataset, ["Amount_Paid", "Amount_Received"],
        )
        assert "Amount_Paid" in result["overall"]
        assert "Amount_Received" in result["overall"]

    def test_non_numeric_features_filtered(self, analysis_dataset):
        result = _build_numeric_summary(analysis_dataset, ["Payment_Currency"])
        assert "error" in result

    def test_invalid_features_raises(self, analysis_dataset):
        with pytest.raises(ValueError):
            _build_numeric_summary(analysis_dataset, ["NONEXISTENT"])

    def test_json_serializable(self, analysis_dataset):
        result = _build_numeric_summary(
            analysis_dataset, ["Amount_Paid", "Amount_Received"],
        )
        json.dumps(result, default=str)


# Categorical Summary


class TestCategoricalSummary:
    """Tests for _build_categorical_summary."""

    def test_basic_counts(self, analysis_dataset):
        result = _build_categorical_summary(analysis_dataset, ["Payment_Currency"])
        info = result["Payment_Currency"]
        assert info["unique_count"] == 3
        assert len(info["top_categories"]) == 3

    def test_by_target(self, analysis_dataset):
        result = _build_categorical_summary(
            analysis_dataset, ["Payment_Currency"], by_target=True,
        )
        for cat in result["Payment_Currency"]["top_categories"]:
            assert "target_rate" in cat

    def test_max_categories_limit(self, analysis_dataset):
        result = _build_categorical_summary(
            analysis_dataset, ["From_Account"], max_categories=2,
        )
        assert len(result["From_Account"]["top_categories"]) <= 2
        assert result["From_Account"]["truncated"] is True

    def test_invalid_features_raises(self, analysis_dataset):
        with pytest.raises(ValueError):
            _build_categorical_summary(analysis_dataset, ["NONEXISTENT"])

    def test_percentages_sum(self, analysis_dataset):
        result = _build_categorical_summary(analysis_dataset, ["Payment_Currency"])
        total_pct = sum(
            c["percentage"] for c in result["Payment_Currency"]["top_categories"]
        )
        assert abs(total_pct - 100.0) < 0.5

    def test_missing_count_included(self, analysis_dataset):
        df = analysis_dataset.copy()
        df.loc[0:4, "Payment_Currency"] = None
        result = _build_categorical_summary(df, ["Payment_Currency"])
        assert result["Payment_Currency"]["missing_count"] == 5


# Correlation Analysis


class TestCorrelationAnalysis:
    """Tests for _build_correlation_analysis."""

    def test_top_correlations(self, analysis_dataset):
        result = _build_correlation_analysis(
            analysis_dataset, ["Amount_Paid", "Amount_Received", "From_Bank"],
        )
        assert "top_correlations" in result
        assert result["n_features"] == 3

    def test_auto_detect_numeric(self, analysis_dataset):
        result = _build_correlation_analysis(analysis_dataset)
        assert result["n_features"] > 0

    def test_too_few_features_error(self, analysis_dataset):
        result = _build_correlation_analysis(analysis_dataset, ["Amount_Paid"])
        assert "error" in result

    def test_top_n_limit(self, analysis_dataset):
        result = _build_correlation_analysis(analysis_dataset, top_n=2)
        assert len(result["top_correlations"]) <= 2

    def test_correlation_values_in_range(self, analysis_dataset):
        result = _build_correlation_analysis(analysis_dataset)
        for pair in result["top_correlations"]:
            assert -1.0 <= pair["correlation"] <= 1.0
            assert 0.0 <= pair["abs_correlation"] <= 1.0

    def test_json_serializable(self, analysis_dataset):
        result = _build_correlation_analysis(analysis_dataset)
        json.dumps(result, default=str)


# Target Comparison


class TestTargetComparison:
    """Tests for _build_target_comparison."""

    def test_numerical_comparison(self, analysis_dataset):
        result = _build_target_comparison(analysis_dataset, ["Amount_Paid"])
        feat = result["features"]["Amount_Paid"]
        assert feat["type"] == "numerical"
        assert "positive" in feat
        assert "negative" in feat
        assert "mean" in feat["positive"]

    def test_categorical_comparison(self, analysis_dataset):
        result = _build_target_comparison(analysis_dataset, ["Payment_Currency"])
        feat = result["features"]["Payment_Currency"]
        assert feat["type"] == "categorical"
        assert "categories" in feat

    def test_class_counts(self, analysis_dataset):
        result = _build_target_comparison(analysis_dataset, ["Amount_Paid"])
        assert result["positive_count"] + result["negative_count"] == 200

    def test_no_target_column(self):
        df = pd.DataFrame({"a": [1, 2, 3]})
        result = _build_target_comparison(df, ["a"])
        assert "error" in result

    def test_invalid_features_raises(self, analysis_dataset):
        with pytest.raises(ValueError):
            _build_target_comparison(analysis_dataset, ["NONEXISTENT"])

    def test_mean_ratio_computed(self, analysis_dataset):
        result = _build_target_comparison(analysis_dataset, ["Amount_Paid"])
        feat = result["features"]["Amount_Paid"]
        assert "mean_difference" in feat

    def test_json_serializable(self, analysis_dataset):
        result = _build_target_comparison(
            analysis_dataset, ["Amount_Paid", "Payment_Currency"],
        )
        json.dumps(result, default=str)


# Outlier Analysis


class TestOutlierAnalysis:
    """Tests for _build_outlier_analysis."""

    def test_basic_outlier_detection(self, analysis_dataset):
        result = _build_outlier_analysis(analysis_dataset, ["Amount_Paid"])
        assert result["method"] == "IQR (1.5x interquartile range)"
        feat = result["features"]["Amount_Paid"]
        for key in ["q1", "q3", "iqr", "outlier_count", "outlier_rate"]:
            assert key in feat

    def test_outlier_bounds_correct(self, analysis_dataset):
        result = _build_outlier_analysis(analysis_dataset, ["Amount_Paid"])
        feat = result["features"]["Amount_Paid"]
        expected_lower = feat["q1"] - 1.5 * feat["iqr"]
        expected_upper = feat["q3"] + 1.5 * feat["iqr"]
        assert abs(feat["lower_bound"] - expected_lower) < 0.01
        assert abs(feat["upper_bound"] - expected_upper) < 0.01

    def test_non_numeric_features_error(self, analysis_dataset):
        result = _build_outlier_analysis(analysis_dataset, ["Payment_Currency"])
        assert "error" in result

    def test_invalid_features_raises(self, analysis_dataset):
        with pytest.raises(ValueError):
            _build_outlier_analysis(analysis_dataset, ["NONEXISTENT"])

    def test_outlier_target_rate(self, analysis_dataset):
        result = _build_outlier_analysis(analysis_dataset, ["Amount_Paid"])
        feat = result["features"]["Amount_Paid"]
        if feat["outlier_count"] > 0:
            assert "outlier_target_rate" in feat

    def test_json_serializable(self, analysis_dataset):
        result = _build_outlier_analysis(
            analysis_dataset, ["Amount_Paid", "Amount_Received"],
        )
        json.dumps(result, default=str)


# Visualization


class TestVisualization:
    """Tests for _build_visualization."""

    def test_histogram_created(self, analysis_dataset, tmp_path):
        with patch("src.tools.data_analysis_tools._get_output_dir", return_value=tmp_path):
            result = _build_visualization(analysis_dataset, "histogram", ["Amount_Paid"])
        assert "path" in result
        assert Path(result["path"]).exists()
        assert result["plot_type"] == "histogram"

    def test_target_distribution(self, analysis_dataset, tmp_path):
        with patch("src.tools.data_analysis_tools._get_output_dir", return_value=tmp_path):
            result = _build_visualization(analysis_dataset, "target_distribution", [])
        assert "path" in result
        assert Path(result["path"]).exists()

    def test_feature_by_target_numeric(self, analysis_dataset, tmp_path):
        with patch("src.tools.data_analysis_tools._get_output_dir", return_value=tmp_path):
            result = _build_visualization(
                analysis_dataset, "feature_by_target", ["Amount_Paid"],
            )
        assert "path" in result
        assert Path(result["path"]).exists()

    def test_feature_by_target_categorical(self, analysis_dataset, tmp_path):
        with patch("src.tools.data_analysis_tools._get_output_dir", return_value=tmp_path):
            result = _build_visualization(
                analysis_dataset, "feature_by_target", ["Payment_Currency"],
            )
        assert "path" in result
        assert Path(result["path"]).exists()

    def test_scatter_plot(self, analysis_dataset, tmp_path):
        with patch("src.tools.data_analysis_tools._get_output_dir", return_value=tmp_path):
            result = _build_visualization(
                analysis_dataset, "scatter", ["Amount_Paid", "Amount_Received"],
            )
        assert "path" in result
        assert Path(result["path"]).exists()

    def test_boxplot(self, analysis_dataset, tmp_path):
        with patch("src.tools.data_analysis_tools._get_output_dir", return_value=tmp_path):
            result = _build_visualization(
                analysis_dataset, "boxplot", ["Amount_Paid", "Amount_Received"],
            )
        assert "path" in result
        assert Path(result["path"]).exists()

    def test_bar_chart(self, analysis_dataset, tmp_path):
        with patch("src.tools.data_analysis_tools._get_output_dir", return_value=tmp_path):
            result = _build_visualization(
                analysis_dataset, "bar_chart", ["Payment_Currency"],
            )
        assert "path" in result
        assert Path(result["path"]).exists()

    def test_correlation_heatmap(self, analysis_dataset, tmp_path):
        with patch("src.tools.data_analysis_tools._get_output_dir", return_value=tmp_path):
            result = _build_visualization(
                analysis_dataset, "correlation_heatmap",
                ["Amount_Paid", "Amount_Received", "From_Bank"],
            )
        assert "path" in result
        assert Path(result["path"]).exists()

    def test_unsupported_plot_type(self, analysis_dataset):
        result = _build_visualization(analysis_dataset, "pie_chart", ["Amount_Paid"])
        assert "error" in result

    def test_scatter_requires_two_features(self, analysis_dataset, tmp_path):
        with patch("src.tools.data_analysis_tools._get_output_dir", return_value=tmp_path):
            result = _build_visualization(
                analysis_dataset, "scatter", ["Amount_Paid"],
            )
        assert "error" in result

    def test_invalid_features_raises(self, analysis_dataset, tmp_path):
        with patch("src.tools.data_analysis_tools._get_output_dir", return_value=tmp_path):
            with pytest.raises(ValueError):
                _build_visualization(
                    analysis_dataset, "histogram", ["NONEXISTENT"],
                )

    def test_output_path_contains_plot_type(self, analysis_dataset, tmp_path):
        with patch("src.tools.data_analysis_tools._get_output_dir", return_value=tmp_path):
            result = _build_visualization(analysis_dataset, "histogram", ["Amount_Paid"])
        assert "histogram" in result["path"]

    def test_json_serializable(self, analysis_dataset, tmp_path):
        with patch("src.tools.data_analysis_tools._get_output_dir", return_value=tmp_path):
            result = _build_visualization(analysis_dataset, "histogram", ["Amount_Paid"])
        json.dumps(result, default=str)


# LangChain tool wrapper tests


class TestToolWrappers:
    """Tests for the @tool wrappers (via .invoke)."""

    def _patch_dataset(self, analysis_dataset):
        from src.transactions.repository import TransactionRepository

        repo = TransactionRepository(transactions=analysis_dataset)
        return patch(
            "src.tools.data_analysis_tools.get_transaction_repository",
            return_value=repo,
        )

    def test_dataset_profile_tool(self, analysis_dataset):
        with self._patch_dataset(analysis_dataset):
            result_str = dataset_profile.invoke({})
        parsed = json.loads(result_str)
        assert parsed["row_count"] == 200

    def test_numeric_summary_tool(self, analysis_dataset):
        with self._patch_dataset(analysis_dataset):
            result_str = numeric_summary.invoke({
                "features": "Amount_Paid, Amount_Received",
            })
        parsed = json.loads(result_str)
        assert "overall" in parsed

    def test_categorical_summary_tool(self, analysis_dataset):
        with self._patch_dataset(analysis_dataset):
            result_str = categorical_summary.invoke({
                "features": "Payment_Currency",
            })
        parsed = json.loads(result_str)
        assert "Payment_Currency" in parsed

    def test_correlation_analysis_tool(self, analysis_dataset):
        with self._patch_dataset(analysis_dataset):
            result_str = correlation_analysis.invoke({})
        parsed = json.loads(result_str)
        assert "top_correlations" in parsed

    def test_target_comparison_tool(self, analysis_dataset):
        with self._patch_dataset(analysis_dataset):
            result_str = target_comparison.invoke({
                "features": "Amount_Paid",
            })
        parsed = json.loads(result_str)
        assert "features" in parsed

    def test_outlier_analysis_tool(self, analysis_dataset):
        with self._patch_dataset(analysis_dataset):
            result_str = outlier_analysis.invoke({
                "features": "Amount_Paid",
            })
        parsed = json.loads(result_str)
        assert "features" in parsed

    def test_tools_have_docstrings(self):
        for t in [
            dataset_profile, numeric_summary, categorical_summary,
            correlation_analysis, target_comparison, outlier_analysis,
            generate_visualization,
        ]:
            assert t.description, f"Tool {t.name} missing description"

    def test_tool_error_returns_json(self, analysis_dataset):
        """Tools return JSON error dicts instead of raising on bad input."""
        with self._patch_dataset(analysis_dataset):
            result_str = numeric_summary.invoke({
                "features": "NONEXISTENT_COLUMN",
            })
        parsed = json.loads(result_str)
        assert "error" in parsed


# Schema tests


class TestDataAnalysisSchema:
    """Tests for the DataAnalysisResult Pydantic schema."""

    def test_valid_result_parses(self):
        from src.schemas.data_analysis import DataAnalysisResult, DataInsight, PlotResult

        result = DataAnalysisResult(
            dataset_summary="200 rows, 10 columns, 10% fraud rate",
            key_insights=[
                DataInsight(
                    title="High fraud-amount disparity",
                    finding="Fraud transactions have 3x higher median amount",
                    evidence="Fraud median: 15000, Non-fraud median: 5000",
                    importance="high",
                )
            ],
            plots=[
                PlotResult(
                    title="Amount Distribution by Target",
                    path="outputs/data_analysis/test/amount_by_target.png",
                    description="Shows clear separation in amount distributions",
                )
            ],
            warnings=["Class imbalance: only 10% positive rate"],
            recommended_followups=["Investigate temporal patterns"],
        )
        assert result.dataset_summary
        assert len(result.key_insights) == 1
        assert len(result.plots) == 1

    def test_missing_required_field_rejected(self):
        from src.schemas.data_analysis import DataAnalysisResult

        with pytest.raises(Exception):
            DataAnalysisResult(key_insights=[])  # missing dataset_summary

    def test_defaults_for_optional_fields(self):
        from src.schemas.data_analysis import DataAnalysisResult

        result = DataAnalysisResult(
            dataset_summary="test",
            key_insights=[],
        )
        assert result.plots == []
        assert result.warnings == []
        assert result.recommended_followups == []

    def test_insight_requires_all_fields(self):
        from src.schemas.data_analysis import DataInsight

        with pytest.raises(Exception):
            DataInsight(title="test")  # missing finding, evidence, importance


class TestDataAnalysisAgentFactory:
    """Test the agent factory configuration."""

    def test_factory_requires_model(self):
        import os
        from src.agents.data_analysis_agent import create_data_analysis_agent

        env = os.environ.pop("LLM_MODEL", None)
        try:
            with pytest.raises(ValueError, match="No model provided"):
                create_data_analysis_agent(model=None)
        finally:
            if env is not None:
                os.environ["LLM_MODEL"] = env

    def test_factory_has_all_tools(self):
        from src.agents.data_analysis_agent import _DATA_ANALYSIS_TOOLS

        tool_names = [t.name for t in _DATA_ANALYSIS_TOOLS]
        expected = [
            "dataset_profile", "numeric_summary", "categorical_summary",
            "correlation_analysis", "target_comparison", "outlier_analysis",
            "generate_visualization",
        ]
        for name in expected:
            assert name in tool_names
