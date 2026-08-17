"""Pydantic schema for the Case Review Agent's structured output."""

from typing import Literal

from pydantic import BaseModel, Field


class CaseReviewReport(BaseModel):
    """Structured review of an investigation draft against original tool evidence.

    The review agent compares the draft report against the raw tool outputs
    and flags any grounding issues.
    """

    review_status: Literal["approved", "revision_required"] = Field(
        description="'approved' if no material issues remain, 'revision_required' otherwise"
    )
    grounding_score: float = Field(
        description=(
            "0.0 to 1.0 estimate of how well-grounded the draft is. "
            "1.0 = every claim is fully supported by tool evidence."
        )
    )
    unsupported_claims: list[str] = Field(
        default_factory=list,
        description="Statements in the draft that have no supporting evidence in tool outputs",
    )
    incorrect_values: list[str] = Field(
        default_factory=list,
        description="Numbers, scores, dates, or amounts that differ from the tool outputs",
    )
    shap_interpretation_issues: list[str] = Field(
        default_factory=list,
        description=(
            "Cases where SHAP values were misinterpreted — e.g. wrong direction, "
            "presented as causal proof, or confused with feature importance"
        ),
    )
    missing_evidence: list[str] = Field(
        default_factory=list,
        description="Important evidence from tool outputs that the draft failed to mention",
    )
    missing_mitigating_information: list[str] = Field(
        default_factory=list,
        description="Mitigating evidence available in tool outputs but omitted from the draft",
    )
    required_corrections: list[str] = Field(
        default_factory=list,
        description="Specific corrections the Investigation Agent must make before approval",
    )
    reviewer_summary: str = Field(
        description="Brief overall assessment of the draft's quality and grounding"
    )
