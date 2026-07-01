"""
CLI entry point.

Usage:
    export LLM_PROVIDER=anthropic
    export ANTHROPIC_API_KEY=sk-...
    python run.py "What are the main approaches to reducing hallucination in LLMs?"

With no API key set, this will fail fast with a clear error — it does NOT
silently fall back to the dummy provider, since that would produce fake
output for a real query. Use LLM_PROVIDER=dummy explicitly if you want that.
"""

from __future__ import annotations

import json
import os
import sys

from src.graph import build_graph


def main():
    if len(sys.argv) < 2:
        print("Usage: python run.py \"<your research question>\"")
        sys.exit(1)

    query = sys.argv[1]
    provider = os.environ.get("LLM_PROVIDER", "")
    if not provider:
        print("Set LLM_PROVIDER=anthropic|openai|dummy before running. See .env.example.")
        sys.exit(1)

    graph = build_graph()
    state = graph.invoke({"query": query, "fixtures": {}})

    output = state["final_output"]
    print(json.dumps(output.model_dump(), indent=2))


if __name__ == "__main__":
    main()
