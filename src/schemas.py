"""
Pydantic schemas shared across every node in the TarkaAI graph.

Every node consumes and produces one of these typed models instead of
free-form strings/dicts. This is what lets the synthesis node reliably
emit structured JSON (for flowcharts / citation lists) instead of
hoping the LLM's prose can be parsed downstream.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class SourceType(str, Enum):
    WEB = "web"
    ACADEMIC = "academic"
    NEWS = "news"


class SubQuestion(BaseModel):
    """One decomposed unit of the original research question."""

    id: str = Field(..., description="Short stable id, e.g. 'q1'")
    text: str = Field(..., description="The sub-question in natural language")
    rationale: str = Field(
        ..., description="Why this sub-question matters to the parent query"
    )


class ResearchPlan(BaseModel):
    """Output of the decomposition node."""

    original_query: str
    sub_questions: list[SubQuestion]


class RetrievedDoc(BaseModel):
    """A single piece of evidence pulled back for a sub-question."""

    sub_question_id: str
    source_type: SourceType
    title: str
    url: str
    snippet: str = Field(..., description="Relevant excerpt, not the full document")


class RetrievalResult(BaseModel):
    sub_question_id: str
    docs: list[RetrievedDoc]


class Critique(BaseModel):
    """Output of the critique node — judges retrieval quality, not the topic."""

    sub_question_id: str
    is_sufficient: bool
    missing_aspects: list[str] = Field(default_factory=list)
    confidence: float = Field(..., ge=0.0, le=1.0)


class Decision(BaseModel):
    """Output of the decision node — routes the graph."""

    action: Literal["retry_retrieval", "proceed_to_synthesis"]
    sub_question_id: str | None = None
    reason: str


class Citation(BaseModel):
    title: str
    url: str
    source_type: SourceType


class FlowchartNode(BaseModel):
    id: str
    label: str


class FlowchartEdge(BaseModel):
    source: str
    target: str
    label: str | None = None


class SynthesisOutput(BaseModel):
    """Final structured output of the whole pipeline."""

    query: str
    summary: str
    key_findings: list[str]
    citations: list[Citation]
    flowchart_nodes: list[FlowchartNode]
    flowchart_edges: list[FlowchartEdge]


class EvalScore(BaseModel):
    """Per-query score produced by eval.py against a ground-truth answer key."""

    query: str
    citation_precision: float = Field(..., ge=0.0, le=1.0)
    expected_keywords_covered: float = Field(..., ge=0.0, le=1.0)
    sufficient_on_first_pass: bool
    retries_needed: int
