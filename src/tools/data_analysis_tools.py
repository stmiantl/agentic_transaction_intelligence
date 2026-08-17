"""Deterministic data analysis tools for the Data Analysis Agent.

Each tool performs a specific analysis on the transaction dataset and
returns a compact JSON summary.  The LLM agent decides which tools to
call and in what order, but all calculations are performed by these
deterministic Python functions.

Tools
-----
dataset_profile        High-level dataset overview
numeric_summary        Descriptive statistics for numerical features
categorical_summary    Value counts and distributions for categorical features
correlation_analysis   Pairwise correlations between numerical features
target_comparison      Compare features between target classes
outlier_analysis       Detect extreme values using the IQR method
generate_visualization Create and save matplotlib plots
"""

import json
import logging
import re
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from langchain_core.tools import tool

from src.transactions.repository import get_transaction_repository

logger = logging.getLogger(__name__)

# Target column in the interim transaction dataset
TARGET_COLUMN = "Is_Laundering"

# Module-level run ID for grouping outputs from a single analysis session
_run_id: str | None = None


def _get_run_id() -> str:
    """Get or create a run ID for the current analysis session."""
    global _run_id
    if _run_id is None:
        _run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    return _run_id


def reset_run_id() -> None:
    """Reset the run ID (called at the start of each new analysis)."""
    global _run_id
    _run_id = None


def _get_output_dir() -> Path:
    """Return the output directory for the current analysis session."""
    base_dir = Path(__file__).resolve().parents[2]
    output_dir = base_dir / "outputs" / "data_analysis" / _get_run_id()
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _get_dataset() -> pd.DataFrame:
    """Return the full transaction dataset from the repository singleton."""
    return get_transaction_repository().transactions


def _sanitize_filename(name: str) -> str:
    """Convert a string into a safe filename component."""
    return re.sub(r"[^\w\-]", "_", name.lower()).strip("_")[:80]


def _parse_feature_list(features: str) -> list[str]:
    """Parse a comma-separated feature string into a list."""
    return [f.strip() for f in features.split(",") if f.strip()]


def _validate_features(df: pd.DataFrame, feature_names: list[str]) -> list[str]:
    """Return only feature names that exist in the DataFrame.

    Raises
    ------
    ValueError
        If none of the requested features exist.
    """
    valid = [f for f in feature_names if f in df.columns]
    if not valid:
        available = ", ".join(sorted(df.columns.tolist()))
        raise ValueError(
            f"None of the requested features exist. "
            f"Available columns: {available}"
        )
    return valid


# Internal implementations


def _build_dataset_profile(df: pd.DataFrame) -> dict:
    """Compute a high-level profile of the dataset."""
    columns_info = []
    for col in df.columns:
        columns_info.append({
            "name": col,
            "dtype": str(df[col].dtype),
            "missing_count": int(df[col].isna().sum()),
            "missing_rate": round(float(df[col].isna().mean()), 4) if len(df) > 0 else 0.0,
        })

    numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "category", "str"]).columns.tolist()
    datetime_cols = df.select_dtypes(include=["datetime64"]).columns.tolist()

    profile = {
        "row_count": len(df),
        "column_count": len(df.columns),
        "columns": columns_info,
        "numerical_columns": numerical_cols,
        "categorical_columns": categorical_cols,
        "datetime_columns": datetime_cols,
        "duplicate_rows": int(df.duplicated().sum()),
        "memory_usage_mb": round(float(df.memory_usage(deep=True).sum()) / 1e6, 2),
    }

    if TARGET_COLUMN in df.columns:
        target = df[TARGET_COLUMN]
        vc = target.value_counts()
        total = len(target.dropna())
        profile["target_column"] = TARGET_COLUMN
        profile["target_distribution"] = {
            str(k): {"count": int(v), "rate": round(v / total, 4) if total > 0 else 0.0}
            for k, v in vc.items()
        }
        profile["target_positive_rate"] = (
            round(float(target.mean()), 4) if total > 0 else 0.0
        )

    return profile


def _build_numeric_summary(
    df: pd.DataFrame,
    feature_names: list[str],
    by_target: bool = False,
) -> dict:
    """Compute descriptive statistics for numerical features."""
    features = _validate_features(df, feature_names)

    numeric_features = [f for f in features if pd.api.types.is_numeric_dtype(df[f])]
    if not numeric_features:
        return {"error": "None of the requested features are numerical."}

    def _describe(data: pd.DataFrame, cols: list[str]) -> dict:
        result = {}
        for col in cols:
            series = data[col].dropna()
            if len(series) == 0:
                result[col] = {"count": 0, "all_missing": True}
                continue
            result[col] = {
                "count": int(len(series)),
                "mean": round(float(series.mean()), 4),
                "median": round(float(series.median()), 4),
                "std": round(float(series.std()), 4),
                "min": round(float(series.min()), 4),
                "max": round(float(series.max()), 4),
                "p25": round(float(series.quantile(0.25)), 4),
                "p75": round(float(series.quantile(0.75)), 4),
                "p95": round(float(series.quantile(0.95)), 4),
                "skewness": round(float(series.skew()), 4),
            }
        return result

    if by_target and TARGET_COLUMN in df.columns:
        groups = {}
        for label, group_df in df.groupby(TARGET_COLUMN):
            groups[str(label)] = _describe(group_df, numeric_features)
        return {
            "by_target": True,
            "target_column": TARGET_COLUMN,
            "groups": groups,
        }

    return {"by_target": False, "overall": _describe(df, numeric_features)}


def _build_categorical_summary(
    df: pd.DataFrame,
    feature_names: list[str],
    by_target: bool = False,
    max_categories: int = 20,
) -> dict:
    """Compute value counts and distributions for categorical features."""
    features = _validate_features(df, feature_names)

    result = {}
    for col in features:
        series = df[col].dropna()
        n_unique = int(series.nunique())
        vc = series.value_counts().head(max_categories)
        total = len(series)

        categories = []
        for val, count in vc.items():
            cat_info = {
                "value": str(val),
                "count": int(count),
                "percentage": round(count / total * 100, 2) if total > 0 else 0.0,
            }
            if by_target and TARGET_COLUMN in df.columns:
                mask = df[col] == val
                target_subset = df.loc[mask, TARGET_COLUMN].dropna()
                if len(target_subset) > 0:
                    cat_info["target_rate"] = round(float(target_subset.mean()), 4)
            categories.append(cat_info)

        col_result = {
            "unique_count": n_unique,
            "total_non_null": total,
            "missing_count": int(df[col].isna().sum()),
            "top_categories": categories,
        }
        if n_unique > max_categories:
            col_result["truncated"] = True
            col_result["showing"] = max_categories

        result[col] = col_result

    return result


def _build_correlation_analysis(
    df: pd.DataFrame,
    feature_names: list[str] | None = None,
    top_n: int = 20,
) -> dict:
    """Compute pairwise correlations between numerical features."""
    if feature_names:
        valid = _validate_features(df, feature_names)
        numeric_cols = [c for c in valid if pd.api.types.is_numeric_dtype(df[c])]
    else:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    if len(numeric_cols) < 2:
        return {"error": "Need at least 2 numerical features for correlation analysis."}

    corr_matrix = df[numeric_cols].corr()

    pairs = []
    for i, col_a in enumerate(numeric_cols):
        for j, col_b in enumerate(numeric_cols):
            if i < j:
                val = corr_matrix.loc[col_a, col_b]
                if not np.isnan(val):
                    pairs.append({
                        "feature_a": col_a,
                        "feature_b": col_b,
                        "correlation": round(float(val), 4),
                        "abs_correlation": round(abs(float(val)), 4),
                    })

    pairs.sort(key=lambda x: x["abs_correlation"], reverse=True)

    return {
        "n_features": len(numeric_cols),
        "total_pairs": len(pairs),
        "showing_top": min(top_n, len(pairs)),
        "top_correlations": pairs[:top_n],
    }


def _build_target_comparison(
    df: pd.DataFrame,
    feature_names: list[str],
) -> dict:
    """Compare feature distributions between target classes."""
    if TARGET_COLUMN not in df.columns:
        return {"error": f"Target column '{TARGET_COLUMN}' not found in dataset."}

    features = _validate_features(df, feature_names)
    pos = df[df[TARGET_COLUMN] == 1]
    neg = df[df[TARGET_COLUMN] == 0]

    result = {
        "target_column": TARGET_COLUMN,
        "positive_count": len(pos),
        "negative_count": len(neg),
        "features": {},
    }

    for col in features:
        col_result: dict = {}

        if pd.api.types.is_numeric_dtype(df[col]):
            pos_series = pos[col].dropna()
            neg_series = neg[col].dropna()

            col_result["type"] = "numerical"
            col_result["positive"] = {
                "count": len(pos_series),
                "mean": round(float(pos_series.mean()), 4) if len(pos_series) > 0 else None,
                "median": round(float(pos_series.median()), 4) if len(pos_series) > 0 else None,
                "std": round(float(pos_series.std()), 4) if len(pos_series) > 0 else None,
            }
            col_result["negative"] = {
                "count": len(neg_series),
                "mean": round(float(neg_series.mean()), 4) if len(neg_series) > 0 else None,
                "median": round(float(neg_series.median()), 4) if len(neg_series) > 0 else None,
                "std": round(float(neg_series.std()), 4) if len(neg_series) > 0 else None,
            }

            if len(pos_series) > 0 and len(neg_series) > 0:
                pos_mean = float(pos_series.mean())
                neg_mean = float(neg_series.mean())
                if neg_mean != 0:
                    col_result["mean_ratio"] = round(pos_mean / neg_mean, 4)
                col_result["mean_difference"] = round(pos_mean - neg_mean, 4)
        else:
            col_result["type"] = "categorical"
            vc = df[col].value_counts()
            top_vals = vc.head(15).index.tolist()

            categories = []
            for val in top_vals:
                mask = df[col] == val
                total = int(mask.sum())
                pos_count = int(pos[col].eq(val).sum())
                target_rate = round(pos_count / total, 4) if total > 0 else 0.0
                categories.append({
                    "value": str(val),
                    "total_count": total,
                    "positive_count": pos_count,
                    "target_rate": target_rate,
                })

            categories.sort(key=lambda x: x["target_rate"], reverse=True)
            col_result["categories"] = categories

        result["features"][col] = col_result

    return result


def _build_outlier_analysis(
    df: pd.DataFrame,
    feature_names: list[str],
) -> dict:
    """Detect outliers using the IQR method."""
    features = _validate_features(df, feature_names)
    numeric_features = [f for f in features if pd.api.types.is_numeric_dtype(df[f])]

    if not numeric_features:
        return {"error": "None of the requested features are numerical."}

    result = {"method": "IQR (1.5x interquartile range)", "features": {}}

    for col in numeric_features:
        series = df[col].dropna()
        if len(series) == 0:
            result["features"][col] = {"count": 0, "all_missing": True}
            continue

        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        outliers = series[(series < lower) | (series > upper)]

        col_result = {
            "q1": round(q1, 4),
            "q3": round(q3, 4),
            "iqr": round(iqr, 4),
            "lower_bound": round(lower, 4),
            "upper_bound": round(upper, 4),
            "outlier_count": int(len(outliers)),
            "outlier_rate": round(len(outliers) / len(series), 4),
            "total_non_null": int(len(series)),
        }

        if len(outliers) > 0:
            col_result["outlier_min"] = round(float(outliers.min()), 4)
            col_result["outlier_max"] = round(float(outliers.max()), 4)

            if TARGET_COLUMN in df.columns:
                outlier_mask = (df[col] < lower) | (df[col] > upper)
                outlier_target = df.loc[
                    outlier_mask & df[col].notna(), TARGET_COLUMN
                ]
                if len(outlier_target) > 0:
                    col_result["outlier_target_rate"] = round(
                        float(outlier_target.mean()), 4
                    )

        result["features"][col] = col_result

    return result


def _build_visualization(
    df: pd.DataFrame,
    plot_type: str,
    feature_names: list[str],
    title: str | None = None,
) -> dict:
    """Generate and save a matplotlib visualization."""
    supported = [
        "histogram", "boxplot", "bar_chart", "target_distribution",
        "feature_by_target", "scatter", "correlation_heatmap",
    ]

    if plot_type not in supported:
        return {"error": f"Unsupported plot type '{plot_type}'. Supported: {supported}"}

    if plot_type != "target_distribution":
        features = _validate_features(df, feature_names)
    else:
        features = []

    output_dir = _get_output_dir()
    feat_str = "_".join(_sanitize_filename(f) for f in features[:3])
    filename = (
        f"{_sanitize_filename(plot_type)}_{feat_str}.png"
        if feat_str
        else f"{_sanitize_filename(plot_type)}.png"
    )
    filepath = output_dir / filename

    fig, ax = plt.subplots(figsize=(10, 6))
    auto_title = ""

    if plot_type == "histogram":
        col = features[0]
        data = df[col].dropna()
        ax.hist(data, bins=50, edgecolor="black", alpha=0.7)
        ax.set_xlabel(col)
        ax.set_ylabel("Count")
        auto_title = f"Distribution of {col}"

    elif plot_type == "boxplot":
        data = df[features].select_dtypes(include=[np.number])
        if data.empty:
            plt.close(fig)
            return {"error": "No numerical features found for boxplot."}
        data.boxplot(ax=ax)
        ax.set_ylabel("Value")
        auto_title = f"Box Plot: {', '.join(features[:5])}"

    elif plot_type == "bar_chart":
        col = features[0]
        vc = df[col].value_counts().head(20)
        vc.plot(kind="barh", ax=ax, edgecolor="black")
        ax.set_xlabel("Count")
        ax.set_ylabel(col)
        auto_title = f"Top Categories: {col}"

    elif plot_type == "target_distribution":
        if TARGET_COLUMN not in df.columns:
            plt.close(fig)
            return {"error": f"Target column '{TARGET_COLUMN}' not found."}
        vc = df[TARGET_COLUMN].value_counts().sort_index()
        labels = [f"Class {k}" for k in vc.index]
        colors = ["#2ecc71", "#e74c3c"][:len(vc)]
        bars = ax.bar(labels, vc.values, color=colors, edgecolor="black")
        for bar, count in zip(bars, vc.values):
            ax.text(
                bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"{count:,}", ha="center", va="bottom",
            )
        ax.set_ylabel("Count")
        auto_title = f"Target Distribution ({TARGET_COLUMN})"

    elif plot_type == "feature_by_target":
        if TARGET_COLUMN not in df.columns:
            plt.close(fig)
            return {"error": f"Target column '{TARGET_COLUMN}' not found."}
        col = features[0]
        if pd.api.types.is_numeric_dtype(df[col]):
            neg = df[df[TARGET_COLUMN] == 0][col].dropna()
            pos = df[df[TARGET_COLUMN] == 1][col].dropna()
            ax.hist(neg, bins=50, alpha=0.5, label="Non-fraud (0)", color="#2ecc71")
            ax.hist(pos, bins=50, alpha=0.5, label="Fraud (1)", color="#e74c3c")
            ax.set_xlabel(col)
            ax.set_ylabel("Count")
            ax.legend()
        else:
            vc = df[col].value_counts().head(15)
            categories = vc.index.tolist()
            fraud_rates = []
            for cat in categories:
                mask = df[col] == cat
                rate = float(df.loc[mask, TARGET_COLUMN].mean())
                fraud_rates.append(rate)
            ax.barh(
                [str(c) for c in categories], fraud_rates,
                color="#e74c3c", edgecolor="black", alpha=0.7,
            )
            ax.set_xlabel(f"Fraud Rate ({TARGET_COLUMN})")
            ax.set_ylabel(col)
        auto_title = f"{col} by {TARGET_COLUMN}"

    elif plot_type == "scatter":
        if len(features) < 2:
            plt.close(fig)
            return {"error": "Scatter plot requires at least 2 features."}
        col_x, col_y = features[0], features[1]
        cols_needed = [col_x, col_y]
        if TARGET_COLUMN in df.columns:
            cols_needed.append(TARGET_COLUMN)
        plot_df = df[cols_needed].dropna(subset=[col_x, col_y])
        if len(plot_df) > 10_000:
            plot_df = plot_df.sample(10_000, random_state=42)
        if TARGET_COLUMN in plot_df.columns:
            colors = plot_df[TARGET_COLUMN].map({0: "#2ecc71", 1: "#e74c3c"})
            ax.scatter(plot_df[col_x], plot_df[col_y], c=colors, alpha=0.3, s=10)
        else:
            ax.scatter(plot_df[col_x], plot_df[col_y], alpha=0.3, s=10)
        ax.set_xlabel(col_x)
        ax.set_ylabel(col_y)
        auto_title = f"Scatter: {col_x} vs {col_y}"

    elif plot_type == "correlation_heatmap":
        numeric_features = [
            f for f in features if pd.api.types.is_numeric_dtype(df[f])
        ]
        if len(numeric_features) < 2:
            plt.close(fig)
            return {"error": "Need at least 2 numerical features for correlation heatmap."}
        # Recreate figure with appropriate size for the heatmap
        plt.close(fig)
        n = len(numeric_features)
        fig, ax = plt.subplots(
            figsize=(max(8, n), max(6, int(n * 0.8)))
        )
        corr = df[numeric_features].corr()
        im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(numeric_features, rotation=45, ha="right")
        ax.set_yticklabels(numeric_features)
        for i in range(n):
            for j in range(n):
                val = corr.values[i, j]
                color = "white" if abs(val) > 0.5 else "black"
                ax.text(
                    j, i, f"{val:.2f}",
                    ha="center", va="center", color=color, fontsize=8,
                )
        fig.colorbar(im, ax=ax)
        auto_title = "Correlation Heatmap"

    final_title = title or auto_title
    ax.set_title(final_title)
    plt.tight_layout()
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close(fig)

    logger.info("Generated plot: %s", filepath)

    return {
        "plot_type": plot_type,
        "features": features,
        "path": str(filepath),
        "description": final_title,
    }


# LangChain tool wrappers


@tool
def dataset_profile() -> str:
    """Get a high-level profile of the transaction dataset.

    Returns row count, column count, column details (name, dtype, missing
    values), numerical/categorical column lists, duplicate count, target
    distribution, and memory usage.

    Call this FIRST to understand the dataset before deciding which
    analyses to run.

    Returns:
        JSON string with the dataset profile.
    """
    try:
        logger.info("Profiling dataset...")
        df = _get_dataset()
        result = _build_dataset_profile(df)
        return json.dumps(result, default=str)
    except Exception as exc:
        logger.exception("Dataset profiling failed")
        return json.dumps({"error": f"Dataset profiling failed: {exc}"})


@tool
def numeric_summary(features: str, by_target: bool = False) -> str:
    """Compute descriptive statistics for numerical features.

    Returns count, mean, median, std, min, max, percentiles (25th, 75th,
    95th), and skewness for each requested feature.

    When by_target is True, statistics are computed separately for each
    target class (fraud vs. non-fraud).

    Args:
        features: Comma-separated list of numerical column names to summarize.
        by_target: If True, compute statistics separately for each target class.

    Returns:
        JSON string with descriptive statistics.
    """
    try:
        logger.info("Computing numeric summary for: %s", features)
        df = _get_dataset()
        feature_list = _parse_feature_list(features)
        result = _build_numeric_summary(df, feature_list, by_target)
        return json.dumps(result, default=str)
    except Exception as exc:
        logger.exception("Numeric summary failed")
        return json.dumps({"error": f"Numeric summary failed: {exc}"})


@tool
def categorical_summary(
    features: str,
    by_target: bool = False,
    max_categories: int = 20,
) -> str:
    """Compute value counts and distributions for categorical features.

    Returns unique count, top categories with counts and percentages.
    When by_target is True, includes the fraud rate for each category.

    High-cardinality columns are truncated to max_categories.

    Args:
        features: Comma-separated list of categorical column names.
        by_target: If True, include target rate for each category.
        max_categories: Maximum number of top categories to return per feature.

    Returns:
        JSON string with categorical distributions.
    """
    try:
        logger.info("Computing categorical summary for: %s", features)
        df = _get_dataset()
        feature_list = _parse_feature_list(features)
        result = _build_categorical_summary(df, feature_list, by_target, max_categories)
        return json.dumps(result, default=str)
    except Exception as exc:
        logger.exception("Categorical summary failed")
        return json.dumps({"error": f"Categorical summary failed: {exc}"})


@tool
def correlation_analysis(features: str = "", top_n: int = 20) -> str:
    """Compute pairwise correlations between numerical features.

    Returns the strongest correlations ranked by absolute value.
    Pass specific features to focus the analysis, or leave empty to
    use all numerical columns.

    Args:
        features: Comma-separated list of numerical column names.
                  Empty string uses all numerical columns.
        top_n: Number of top correlation pairs to return.

    Returns:
        JSON string with ranked correlation pairs.
    """
    try:
        logger.info("Computing correlations...")
        df = _get_dataset()
        feature_list = _parse_feature_list(features) if features.strip() else None
        result = _build_correlation_analysis(df, feature_list, top_n)
        return json.dumps(result, default=str)
    except Exception as exc:
        logger.exception("Correlation analysis failed")
        return json.dumps({"error": f"Correlation analysis failed: {exc}"})


@tool
def target_comparison(features: str) -> str:
    """Compare feature distributions between fraud and non-fraud records.

    For numerical features: computes mean, median, std for each target class
    plus the mean ratio and mean difference.

    For categorical features: computes target rate for each category value.

    This is often the most informative analysis for fraud detection.

    Args:
        features: Comma-separated list of column names to compare.

    Returns:
        JSON string with per-class statistics.
    """
    try:
        logger.info("Running target comparison for: %s", features)
        df = _get_dataset()
        feature_list = _parse_feature_list(features)
        result = _build_target_comparison(df, feature_list)
        return json.dumps(result, default=str)
    except Exception as exc:
        logger.exception("Target comparison failed")
        return json.dumps({"error": f"Target comparison failed: {exc}"})


@tool
def outlier_analysis(features: str) -> str:
    """Identify potential outliers using the IQR (interquartile range) method.

    For each feature, computes Q1, Q3, IQR, and flags values below
    Q1 - 1.5*IQR or above Q3 + 1.5*IQR as outliers.

    Also reports whether outliers are disproportionately associated with
    the fraud target.

    Args:
        features: Comma-separated list of numerical column names to analyze.

    Returns:
        JSON string with outlier statistics per feature.
    """
    try:
        logger.info("Running outlier analysis for: %s", features)
        df = _get_dataset()
        feature_list = _parse_feature_list(features)
        result = _build_outlier_analysis(df, feature_list)
        return json.dumps(result, default=str)
    except Exception as exc:
        logger.exception("Outlier analysis failed")
        return json.dumps({"error": f"Outlier analysis failed: {exc}"})


@tool
def generate_visualization(
    plot_type: str,
    features: str = "",
    title: str = "",
    reason: str = "",
) -> str:
    """Generate and save a visualization to disk.

    Supported plot types:
    - histogram: Distribution of a single numerical feature.
    - boxplot: Box plots for one or more numerical features.
    - bar_chart: Top categories for a categorical feature.
    - target_distribution: Class balance of the target variable.
    - feature_by_target: Feature distribution split by target class.
    - scatter: Scatter plot of two features (sampled if large dataset).
    - correlation_heatmap: Heatmap of correlations between numerical features.

    Only generate a plot when it materially helps explain an important finding.

    Args:
        plot_type: One of the supported plot types listed above.
        features: Comma-separated list of column names for the plot.
                  Required for all types except target_distribution.
        title: Optional custom title for the plot.
        reason: Brief explanation of why this plot is being generated.

    Returns:
        JSON string with plot metadata including the saved file path.
    """
    try:
        logger.info("Generating %s visualization...", plot_type)
        df = _get_dataset()
        feature_list = _parse_feature_list(features) if features.strip() else []
        result = _build_visualization(df, plot_type, feature_list, title or None)
        if reason:
            result["reason"] = reason
        return json.dumps(result, default=str)
    except Exception as exc:
        logger.exception("Visualization failed")
        return json.dumps({"error": f"Visualization failed: {exc}"})
