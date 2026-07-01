"""Node 4: Decide whether to retry retrieval or proceed to synthesis.

This is a deterministic routing node (no LLM call) — it's the piece that
actually makes the graph a graph rather than a fixed pipeline: it can loop
back to retrieval if critique flags insufficient evidence.
"""

from __future__ import annotations

from src.schemas import Critique, Decision

MAX_RETRIES_PER_SUBQ = 2


def decide(critique_result: Critique, retry_count: int) -> Decision:
    if critique_result.is_sufficient or retry_count >= MAX_RETRIES_PER_SUBQ:
        return Decision(
            action="proceed_to_synthesis",
            sub_question_id=critique_result.sub_question_id,
            reason="sufficient evidence" if critique_result.is_sufficient else "max retries reached",
        )
    return Decision(
        action="retry_retrieval",
        sub_question_id=critique_result.sub_question_id,
        reason=f"insufficient evidence, missing: {', '.join(critique_result.missing_aspects)}",
    )
