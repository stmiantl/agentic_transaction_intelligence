"""Pydantic schema for the Investigation Agent's structured output."""

from pydantic import BaseModel, Field


class EvidenceReference(BaseModel):
    """A traceable reference back to tool output."""

    source: str = Field(
        description="Tool that produced this evidence: 'model_analysis' or 'transaction_data'"
    )
    field: str = Field(description="Specific field or path in the tool output")
    value: str = Field(description="The actual value being cited (as a string)")


class RiskIndicator(BaseModel):
    """A single risk-relevant observation grounded in tool evidence."""

    indicator: str = Field(description="Description of the risk indicator")
    evidence: list[EvidenceReference] = Field(
        description="References to the tool outputs supporting this indicator"
    )


class InvestigationReport(BaseModel):
    """Structured investigation report produced by the Investigation Agent.

    Every factual claim must be traceable to tool output via evidence_references.
    SHAP values are model attributions, not causal proof of laundering.
    """

    account_id: str = Field(description="The account under investigation")
    executive_summary: str = Field(
        description=(
            "Brief overview of findings. Must not claim fraud is proven. "
            "Should state the risk level and key observations."
        )
    )
    model_assessment: str = Field(
        description=(
            "Narrative describing the model's risk score, threshold, and "
            "what SHAP attributions suggest. Must clarify that SHAP shows "
            "model attribution, not causal proof."
        )
    )
    risk_score: float = Field(description="Exact risk_score from the model analysis tool")
    model_limitations: str = Field(
        description="Explicit acknowledgment of model limitations and what the score cannot prove"
    )
    supporting_indicators: list[RiskIndicator] = Field(
        description="Evidence that increases concern, each grounded in tool output"
    )
    mitigating_indicators: list[RiskIndicator] = Field(
        description="Evidence that decreases concern or provides alternative explanations"
    )
    transaction_observations: list[str] = Field(
        description="Key factual observations about the account's transaction patterns"
    )
    relevant_typologies: list[str] = Field(
        description=(
            "AML typologies that the evidence is consistent with "
            "(e.g. 'layering', 'structuring'). Does not prove the typology applies."
        )
    )
    recommended_next_steps: list[str] = Field(
        description=(
            "Actions for a human investigator — never autonomous enforcement. "
            "E.g. 'Review counterparty accounts', 'Request source-of-funds documentation'."
        )
    )
    evidence_references: list[EvidenceReference] = Field(
        description="All evidence citations used throughout this report"
    )
    uncertainty_statement: str = Field(
        description=(
            "Explicit statement of what is unknown, unavailable, or uncertain. "
            "Must mention any evidence gaps."
        )
    )
    draft_narrative: str = Field(
        description=(
            "Full narrative combining all sections into a human-readable "
            "investigation summary suitable for a case file."
        )
    )
