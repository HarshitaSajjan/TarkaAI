"""
End-to-end test of the full graph using the dummy LLM provider and offline
retrieval fixtures — no network access and no API key required.

Run with:  python -m pytest tests/ -v
"""

import json
import os
from pathlib import Path

os.environ["LLM_PROVIDER"] = "dummy"

from src.graph import build_graph  # noqa: E402
from src.schemas import SynthesisOutput  # noqa: E402

FIXTURE_PATH = Path(__file__).parent.parent / "examples" / "sample_queries.json"


def test_full_pipeline_runs_offline():
    with open(FIXTURE_PATH) as f:
        dataset = json.load(f)

    item = dataset[0]
    graph = build_graph()
    state = graph.invoke({"query": item["query"], "fixtures": item["fixtures"]})

    assert "final_output" in state
    output = state["final_output"]
    assert isinstance(output, SynthesisOutput)
    assert output.query == item["query"]
    assert len(output.key_findings) > 0
    assert len(output.citations) > 0
    assert len(output.flowchart_nodes) > 0


def test_retry_loop_triggers_on_insufficient_critique():
    """If critique says insufficient, decide() should route back to retrieve."""
    from src.schemas import Critique
    from src.nodes.decide import decide

    insufficient = Critique(
        sub_question_id="q1", is_sufficient=False, missing_aspects=["recent benchmarks"], confidence=0.3
    )
    decision = decide(insufficient, retry_count=0)
    assert decision.action == "retry_retrieval"

    decision_after_max_retries = decide(insufficient, retry_count=2)
    assert decision_after_max_retries.action == "proceed_to_synthesis"


def test_eval_scoring_logic():
    from src.eval import score_output

    output = SynthesisOutput(
        query="test",
        summary="retrieval and grounding reduce hallucination",
        key_findings=["retrieval grounding helps"],
        citations=[{"title": "x", "url": "https://arxiv.org/abs/123", "source_type": "academic"}],
        flowchart_nodes=[{"id": "n1", "label": "Query"}],
        flowchart_edges=[],
    )
    answer_key = {
        "expected_keywords": ["retrieval", "grounding"],
        "expected_citation_domains": ["arxiv.org"],
    }
    score = score_output(output, answer_key, retries_needed=0)
    assert score.citation_precision == 1.0
    assert score.expected_keywords_covered == 1.0
    assert score.sufficient_on_first_pass is True
