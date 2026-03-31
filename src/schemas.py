from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ToolChatResponse(BaseModel):
    answer: str = Field(description="The final answer shown to the user.")
    tools_used: list[str] = Field(default_factory=list, description="Tool names used during this turn.")
    confidence: Literal["low", "medium", "high"] = Field(
        description="How confident the assistant is in the answer."
    )
    follow_up_question: str | None = Field(
        default=None,
        description="A short follow-up question when more detail would improve the answer.",
    )


class RequirementSummary(BaseModel):
    user_goal: str = Field(description="The main thing the user wants accomplished.")
    constraints: list[str] = Field(default_factory=list, description="Constraints or boundaries mentioned by the user.")
    missing_information: list[str] = Field(
        default_factory=list,
        description="Important missing details that would improve the answer.",
    )


class KnowledgeSummary(BaseModel):
    retrieved_points: list[str] = Field(description="Key grounded points retrieved from the RAG knowledge base.")
    cited_documents: list[str] = Field(description="Document filenames used to support the answer.")
    caveats: list[str] = Field(default_factory=list, description="Uncertainties, assumptions, or limitations.")


class FinalLabResponse(BaseModel):
    summary: str = Field(description="The final student-facing answer.")
    recommended_actions: list[str] = Field(description="Concrete next actions or steps.")
    evidence_sources: list[str] = Field(description="Documents or subagents used in the final answer.")
    delegated_agents: list[str] = Field(description="Specialist agents the orchestrator used as tools during the process.")


class RetrievalHit(BaseModel):
    title: str
    source: str
    score: float
    excerpt: str
