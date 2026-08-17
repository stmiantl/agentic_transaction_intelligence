"""Pydantic schemas for the Data Analysis Agent's structured output."""

from pydantic import BaseModel, Field


class DataInsight(BaseModel):
    """A single data analysis insight grounded in tool evidence."""

    title: str = Field(description="Short descriptive title for this insight")
    finding: str = Field(
        description="The factual finding, stated precisely with tool-derived statistics"
    )
    evidence: str = Field(
        description="Specific statistics or values from tool outputs that support this finding"
    )
    importance: str = Field(
        description=(
            "'high', 'medium', or 'low' — relevance to fraud detection "
            "and modeling"
        )
    )


class PlotResult(BaseModel):
    """Metadata for a generated visualization."""

    path: str = Field(description="File path where the plot image was saved")
    description: str = Field(
        description="What the visualization shows and why it was generated"
    )
    title: str = Field(
        default="",
        description="Descriptive title for the visualization (optional)",
    )


class DataAnalysisResult(BaseModel):
    """Structured output from the Data Analysis Agent.

    Every factual claim must be grounded in statistics returned by
    analysis tools.  Interpretations must be clearly separated from
    observed facts.
    """

    dataset_summary: str = Field(
        description=(
            "Brief overview of the dataset: row count, column count, "
            "target distribution, and notable characteristics"
        )
    )
    key_insights: list[DataInsight] = Field(
        description=(
            "The most important findings from the analysis, ordered by "
            "relevance to fraud detection.  Each must cite tool evidence."
        )
    )
    plots: list[PlotResult] = Field(
        default_factory=list,
        description="Generated visualizations with file paths and descriptions",
    )
    warnings: list[str] = Field(
        default_factory=list,
        description=(
            "Data quality issues, limitations, or caveats the analyst "
            "should be aware of"
        ),
    )
    recommended_followups: list[str] = Field(
        default_factory=list,
        description=(
            "Suggested further analyses or investigations based on "
            "the findings"
        ),
    )
