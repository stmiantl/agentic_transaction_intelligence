"""Pydantic schemas for model analysis tool output."""

from pydantic import BaseModel, Field


class ShapDriver(BaseModel):
    """A single SHAP feature contribution."""

    feature: str = Field(description="Feature name from the model")
    feature_value: float = Field(description="Actual value of the feature for this transaction")
    shap_value: float = Field(description="SHAP contribution value (positive = increased risk)")
    direction: str = Field(description="'increased_risk' or 'decreased_risk'")


class ModelAnalysisResult(BaseModel):
    """Structured output from the model analysis tool.

    Contains the risk score, classification, and local SHAP explanation
    for a single account's highest-risk transaction.
    """

    account_id: str = Field(description="The From_Account identifier")
    risk_score: float = Field(description="Maximum predicted probability across account transactions")
    mean_score: float = Field(description="Mean predicted probability across account transactions")
    predicted_class: int = Field(description="1 if risk_score >= threshold, else 0")
    decision_threshold: float = Field(description="Score threshold calibrated at 95% recall")
    risk_level: str = Field(description="'high', 'medium', or 'low'")
    n_transactions: int = Field(description="Number of transactions in the account's feature set")
    model_version: str = Field(description="Model algorithm name from metadata")
    score_source: str = Field(description="'pre_computed' or 'model_scored'")
    base_value: float = Field(description="SHAP base value (average model output)")
    top_risk_increasing_drivers: list[ShapDriver] = Field(
        description="Top features increasing this account's risk score"
    )
    top_risk_decreasing_drivers: list[ShapDriver] = Field(
        description="Top features decreasing this account's risk score"
    )
    waterfall_plot_path: str | None = Field(
        default=None,
        description="Path to saved SHAP waterfall PNG, if requested",
    )
