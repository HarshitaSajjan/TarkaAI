"""
The actual graph: wires decompose -> (retrieve -> critique -> decide)* -> synthesize
using LangGraph, with a real conditional loop-back edge for retries.

State flows through a single TypedDict (GraphState) per LangGraph convention.
"""

from __future__ import annotations

from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from src.nodes.critique import critique as critique_fn
from src.nodes.decide import decide as decide_fn
from src.nodes.decompose import decompose as decompose_fn
from src.nodes.retrieve import retrieve as retrieve_fn
from src.nodes.synthesize import synthesize as synthesize_fn
from src.schemas import RetrievalResult, SynthesisOutput


class GraphState(TypedDict, total=False):
    query: str
    plan: Any  # ResearchPlan
    pending_subq_ids: list[str]
    retrievals: dict[str, RetrievalResult]
    retry_counts: dict[str, int]
    current_subq_id: str | None
    final_output: SynthesisOutput
    fixtures: dict  # test-only: dummy LLM responses + offline docs, keyed by node
    _last_critique: Any
    _last_decision: Any


def node_decompose(state: GraphState) -> GraphState:
    fixtures = state.get("fixtures", {})
    plan = decompose_fn(state["query"], dummy_response=fixtures.get("decompose"))
    return {
        "plan": plan,
        "pending_subq_ids": [sq.id for sq in plan.sub_questions],
        "retrievals": {},
        "retry_counts": {sq.id: 0 for sq in plan.sub_questions},
    }


def node_retrieve(state: GraphState) -> GraphState:
    subq_id = state["pending_subq_ids"][0]
    subq = next(sq for sq in state["plan"].sub_questions if sq.id == subq_id)
    fixtures = state.get("fixtures", {})
    offline_docs = fixtures.get("retrieve", {}).get(subq_id)
    result = retrieve_fn(subq, offline_docs=offline_docs)
    retrievals = dict(state["retrievals"])
    retrievals[subq_id] = result
    return {"retrievals": retrievals, "current_subq_id": subq_id}


def node_critique(state: GraphState) -> GraphState:
    subq_id = state["current_subq_id"]
    subq = next(sq for sq in state["plan"].sub_questions if sq.id == subq_id)
    fixtures = state.get("fixtures", {})
    dummy = fixtures.get("critique", {}).get(subq_id)
    result = critique_fn(subq, state["retrievals"][subq_id], dummy_response=dummy)
    return {"_last_critique": result}  # type: ignore[typeddict-item]


def node_decide(state: GraphState) -> GraphState:
    last_critique = state["_last_critique"]  # type: ignore[typeddict-item]
    subq_id = last_critique.sub_question_id
    retry_counts = dict(state["retry_counts"])
    decision = decide_fn(last_critique, retry_counts[subq_id])

    if decision.action == "retry_retrieval":
        retry_counts[subq_id] += 1
        return {"retry_counts": retry_counts, "_last_decision": decision}  # type: ignore[typeddict-item]

    pending = [qid for qid in state["pending_subq_ids"] if qid != subq_id]
    return {"pending_subq_ids": pending, "_last_decision": decision}  # type: ignore[typeddict-item]


def node_synthesize(state: GraphState) -> GraphState:
    fixtures = state.get("fixtures", {})
    output = synthesize_fn(
        state["query"], list(state["retrievals"].values()), dummy_response=fixtures.get("synthesize")
    )
    return {"final_output": output}


def route_after_decide(state: GraphState) -> str:
    decision = state["_last_decision"]  # type: ignore[typeddict-item]
    if decision.action == "retry_retrieval":
        return "retrieve"
    if state["pending_subq_ids"]:
        return "retrieve"
    return "synthesize"


def build_graph():
    graph = StateGraph(GraphState)
    graph.add_node("decompose", node_decompose)
    graph.add_node("retrieve", node_retrieve)
    graph.add_node("critique", node_critique)
    graph.add_node("decide", node_decide)
    graph.add_node("synthesize", node_synthesize)

    graph.set_entry_point("decompose")
    graph.add_edge("decompose", "retrieve")
    graph.add_edge("retrieve", "critique")
    graph.add_edge("critique", "decide")
    graph.add_conditional_edges(
        "decide", route_after_decide, {"retrieve": "retrieve", "synthesize": "synthesize"}
    )
    graph.add_edge("synthesize", END)

    return graph.compile()
