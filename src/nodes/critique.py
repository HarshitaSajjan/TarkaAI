"""Node 3: Critique the retrieved evidence — is it actually sufficient?"""

from __future__ import annotations

from src.llm import call_llm_json
from src.schemas import Critique, RetrievalResult, SubQuestion

SYSTEM_PROMPT = """You are a strict research critic. Given a sub-question and the
evidence retrieved for it, judge whether the evidence is sufficient to answer the
sub-question. Be skeptical of thin or off-topic evidence.
Return JSON: {"is_sufficient": bool, "missing_aspects": [str], "confidence": float between 0 and 1}"""


def critique(
    sub_question: SubQuestion, retrieval: RetrievalResult, dummy_response: dict | None = None
) -> Critique:
    evidence_text = "\n".join(f"- {d.title}: {d.snippet}" for d in retrieval.docs) or "(no evidence retrieved)"
    result = call_llm_json(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=f"Sub-question: {sub_question.text}\n\nEvidence:\n{evidence_text}",
        dummy_response=dummy_response,
    )
    return Critique(sub_question_id=sub_question.id, **result)
