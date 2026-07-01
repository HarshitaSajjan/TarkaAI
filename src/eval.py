"""
Eval harness: runs the graph against a set of queries with known answer keys
and scores the output. This is what the resume bullet "designed an eval layer
comparing agent outputs against ground-truth queries" actually refers to —
without this file, that claim has no code behind it.

Usage:
    python -m src.eval examples/sample_queries.json
"""

from __future__ import annotations

import json
import sys

from src.graph import build_graph
from src.schemas import EvalScore, SynthesisOutput


def score_output(output: SynthesisOutput, answer_key: dict, retries_needed: int) -> EvalScore:
    expected_keywords = set(k.lower() for k in answer_key.get("expected_keywords", []))
    expected_domains = set(answer_key.get("expected_citation_domains", []))

    findings_text = " ".join(output.key_findings).lower() + " " + output.summary.lower()
    covered = sum(1 for kw in expected_keywords if kw in findings_text)
    keyword_coverage = covered / len(expected_keywords) if expected_keywords else 1.0

    if expected_domains and output.citations:
        relevant = sum(
            1 for c in output.citations if any(dom in c.url for dom in expected_domains)
        )
        citation_precision = relevant / len(output.citations)
    else:
        citation_precision = 1.0 if not expected_domains else 0.0

    return EvalScore(
        query=output.query,
        citation_precision=round(citation_precision, 2),
        expected_keywords_covered=round(keyword_coverage, 2),
        sufficient_on_first_pass=retries_needed == 0,
        retries_needed=retries_needed,
    )


def run_eval(dataset_path: str) -> list[EvalScore]:
    with open(dataset_path) as f:
        dataset = json.load(f)

    graph = build_graph()
    scores = []

    for item in dataset:
        query = item["query"]
        fixtures = item.get("fixtures", {})  # offline fixtures for reproducible CI runs
        state = graph.invoke({"query": query, "fixtures": fixtures})
        total_retries = sum(state["retry_counts"].values())
        score = score_output(state["final_output"], item["answer_key"], total_retries)
        scores.append(score)

    return scores


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "examples/sample_queries.json"
    results = run_eval(path)
    for r in results:
        print(json.dumps(r.model_dump(), indent=2))

    avg_kw = sum(r.expected_keywords_covered for r in results) / len(results)
    avg_precision = sum(r.citation_precision for r in results) / len(results)
    print(f"\nAverage keyword coverage: {avg_kw:.2f}")
    print(f"Average citation precision: {avg_precision:.2f}")
