"""Node 1: Decompose the original query into sub-questions."""

from __future__ import annotations

from src.llm import call_llm_json
from src.schemas import ResearchPlan, SubQuestion

SYSTEM_PROMPT = """You are a research planning agent. Given a research question,
break it into 2-4 focused, independently-answerable sub-questions that together
cover the original question. Return JSON: {"sub_questions": [{"id": "q1", "text": "...", "rationale": "..."}]}"""


def decompose(query: str, dummy_response: dict | None = None) -> ResearchPlan:
    result = call_llm_json(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=f"Research question: {query}",
        dummy_response=dummy_response,
    )
    sub_questions = [SubQuestion(**sq) for sq in result["sub_questions"]]
    return ResearchPlan(original_query=query, sub_questions=sub_questions)
