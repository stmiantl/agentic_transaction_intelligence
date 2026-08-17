"""Pydantic schema for the chat routing decision."""

from typing import Literal

from pydantic import BaseModel, Field


class ChatRoute(BaseModel):
    """Routing decision for a user chat message.

    The router LLM examines the user's question and determines which
    specialist agents are needed to answer it.
    """

    agents: list[
        Literal[
            "investigation",
            "data_analysis",
            "fincen_intelligence",
        ]
    ] = Field(
        description=(
            "Which specialist agents are needed to answer this question. "
            "Empty list means no specialist is needed — answer directly."
        )
    )
    requires_account_id: bool = Field(
        description=(
            "True if answering this question requires a specific account ID "
            "(e.g. account investigation, SHAP explanation)."
        )
    )
    rationale: str = Field(
        description=(
            "Brief internal reasoning for the routing decision. "
            "Not shown to the end user."
        )
    )
