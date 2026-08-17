"""Pydantic schemas for the FinCEN RAG Agent's structured output."""

from pydantic import BaseModel, Field


class FinCENSource(BaseModel):
    """A citation to a specific FinCEN report."""

    title: str = Field(description="Title of the FinCEN report")
    topic: str = Field(description="FinCEN topic category (e.g. 'Ransomware', 'Human Smuggling')")
    date: str = Field(description="Publication date of the report, if available")
    url: str = Field(description="URL of the source PDF")
    relevance: str = Field(
        default="",
        description="Brief explanation of why this source is relevant to the query",
    )


class FinCENInsight(BaseModel):
    """A single insight derived from FinCEN publications."""

    heading: str = Field(description="Short descriptive heading for this insight")
    content: str = Field(
        description=(
            "The insight itself, grounded in FinCEN report content. "
            "Must cite specific findings, statistics, or typologies from the reports."
        )
    )
    sources: list[FinCENSource] = Field(
        description="FinCEN reports that support this insight"
    )


class FinCENRAGResult(BaseModel):
    """Structured output from the FinCEN RAG Agent.

    Every claim must be traceable to a specific FinCEN publication.
    The agent provides external regulatory context — it does NOT
    analyze case-specific transaction data or model outputs.
    """

    query_summary: str = Field(
        description=(
            "Brief restatement of the user's question or the context "
            "being researched"
        )
    )
    insights: list[FinCENInsight] = Field(
        description=(
            "Key findings from FinCEN publications relevant to the query. "
            "Each must cite specific source documents."
        )
    )
    typologies: list[str] = Field(
        default_factory=list,
        description=(
            "AML/fraud typologies identified in FinCEN reports that may be "
            "relevant (e.g. 'business email compromise', 'funnel accounts', "
            "'trade-based money laundering')"
        ),
    )
    red_flags: list[str] = Field(
        default_factory=list,
        description=(
            "Specific red flag indicators mentioned in FinCEN reports "
            "that could apply to the query context"
        ),
    )
    sources: list[FinCENSource] = Field(
        description="All FinCEN reports consulted, with relevance explanations"
    )
    limitations: str = Field(
        description=(
            "What the FinCEN knowledge base does NOT cover. Acknowledge "
            "gaps in coverage, outdated information, or topics where no "
            "relevant reports were found."
        )
    )
