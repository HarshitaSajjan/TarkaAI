"""Node 5: Synthesize all sub-question evidence into one structured answer."""

from __future__ import annotations

from src.llm import call_llm_json
from src.schemas import Citation, FlowchartEdge, FlowchartNode, RetrievalResult, SynthesisOutput

SYSTEM_PROMPT = """You are a research synthesis agent. Given the original query and
evidence gathered across multiple sub-questions, write a concise summary, list key
findings, and propose a small flowchart (nodes + edges) representing how the
sub-questions relate to the final answer.
Return JSON: {"summary": str, "key_findings": [str], "flowchart_nodes": [{"id": str, "label": str}],
"flowchart_edges": [{"source": str, "target": str, "label": str|null}]}"""


def synthesize(
    query: str, retrievals: list[RetrievalResult], dummy_response: dict | None = None
) -> SynthesisOutput:
    evidence_blocks = []
    citations: list[Citation] = []
    for r in retrievals:
        for d in r.docs:
            evidence_blocks.append(f"[{r.sub_question_id}] {d.title}: {d.snippet}")
            citations.append(Citation(title=d.title, url=d.url, source_type=d.source_type))

    result = call_llm_json(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=f"Original query: {query}\n\nEvidence:\n" + "\n".join(evidence_blocks),
        dummy_response=dummy_response,
    )

    return SynthesisOutput(
        query=query,
        summary=result["summary"],
        key_findings=result["key_findings"],
        citations=citations,
        flowchart_nodes=[FlowchartNode(**n) for n in result["flowchart_nodes"]],
        flowchart_edges=[FlowchartEdge(**e) for e in result["flowchart_edges"]],
    )
