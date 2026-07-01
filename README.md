# TarkaAI — Autonomous Multi-Agent Research Framework

A multi-node research pipeline built on **LangChain + LangGraph**, where independent
agents decompose a question, retrieve evidence, critique their own retrieval, decide
whether to retry, and synthesize a structured, cited answer — instead of one LLM call
guessing at everything in one shot.

## Why this exists

Most "AI research assistant" demos are a single LLM call with web search bolted on,
which means the model has no way to notice when its own retrieval was thin, and no way
to retry. TarkaAI separates **retrieval** from **judgment of retrieval quality**, so the
graph can loop back and try again before ever reaching synthesis.

## Architecture

```
        ┌─────────────┐
        │  Decompose  │   query -> 2-4 sub-questions
        └──────┬──────┘
               │
        ┌──────▼──────┐
   ┌───▶│  Retrieve   │   arXiv (academic) + Wikipedia (web) per sub-question
   │    └──────┬──────┘
   │    ┌──────▼──────┐
   │    │  Critique   │   is the evidence actually sufficient?
   │    └──────┬──────┘
   │    ┌──────▼──────┐
   └────┤   Decide    │   retry_retrieval  OR  proceed_to_synthesis
        └──────┬──────┘
               │ (all sub-questions resolved)
        ┌──────▼──────┐
        │ Synthesize  │   summary + key findings + citations + flowchart JSON
        └─────────────┘
```

- **Decompose, Critique, Synthesize** call an LLM (Anthropic or OpenAI, swappable via env var).
- **Decide** is deterministic routing logic — no LLM call, no randomness, fully testable.
- **Retrieve** hits real public APIs: arXiv's export API and Wikipedia's search API, no key required.
- Every hop between nodes is a **Pydantic model** (`src/schemas.py`), not a free-form string —
  this is what makes the final output reliably valid JSON instead of "JSON most of the time."

## Eval layer

`src/eval.py` runs the graph against `examples/sample_queries.json` — a small set of
queries with hand-written answer keys (expected keywords, expected citation domains) —
and scores each run on keyword coverage and citation precision. This is the harness the
resume bullet "designed an eval layer comparing agent outputs against ground-truth
queries" refers to; it's also what catches regressions if you change a prompt and
accidentally make retrieval worse.

```bash
python -m src.eval examples/sample_queries.json
```

## Running it

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in ANTHROPIC_API_KEY or OPENAI_API_KEY
export $(cat .env | xargs)

python run.py "What are the main approaches to reducing hallucination in LLMs?"
```

## Running the tests (no API key needed)

The full graph — including the retry loop — runs offline against a dummy LLM provider
and fixture data, so CI doesn't need a paid API key to verify the pipeline still works:

```bash
python -m pytest tests/ -v
```

## Project structure

```
src/
  schemas.py       # Pydantic models passed between every node
  llm.py           # provider-agnostic LLM call (anthropic / openai / dummy)
  graph.py          # LangGraph wiring + the retry loop
  eval.py           # eval harness against ground-truth answer keys
  nodes/
    decompose.py
    retrieve.py
    critique.py
    decide.py        # deterministic routing, no LLM
    synthesize.py
  tools/
    arxiv_tool.py
    web_search_tool.py
examples/
  sample_queries.json  # eval dataset with offline fixtures
tests/
  test_pipeline.py     # end-to-end offline test
run.py                 # CLI entry point
```

## What's next

- Swap Wikipedia for a real web-search API (Tavily / Serper) for broader non-academic coverage
- Add a `confidence`-weighted re-ranking step before synthesis
- Render `flowchart_nodes` / `flowchart_edges` output directly as a Mermaid diagram
