"""
Thin LLM wrapper so every node calls one interface, regardless of provider.

Set LLM_PROVIDER=anthropic|openai|dummy in your environment.
'dummy' requires no API key and no network — it returns deterministic,
schema-shaped fake responses so the graph can be unit-tested end-to-end
offline (see tests/test_pipeline.py).
"""

from __future__ import annotations

import json
import os
from typing import Any


class LLMError(RuntimeError):
    pass


def _get_provider() -> str:
    return os.environ.get("LLM_PROVIDER", "dummy").lower()


def call_llm_json(system_prompt: str, user_prompt: str, dummy_response: dict[str, Any] | None = None) -> dict[str, Any]:
    """
    Calls the configured LLM and returns a parsed JSON dict.
    Raises LLMError if the response isn't valid JSON.
    """
    provider = _get_provider()

    if provider == "dummy":
        if dummy_response is None:
            raise LLMError("dummy provider requires a dummy_response fixture")
        return dummy_response

    if provider == "anthropic":
        from anthropic import Anthropic

        client = Anthropic()  # reads ANTHROPIC_API_KEY from env
        resp = client.messages.create(
            model=os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-6"),
            max_tokens=2000,
            system=system_prompt + "\n\nRespond with ONLY valid JSON, no markdown fences, no preamble.",
            messages=[{"role": "user", "content": user_prompt}],
        )
        text = "".join(block.text for block in resp.content if block.type == "text")
        return _parse_json(text)

    if provider == "openai":
        from openai import OpenAI

        client = OpenAI()  # reads OPENAI_API_KEY from env
        resp = client.chat.completions.create(
            model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
            messages=[
                {"role": "system", "content": system_prompt + "\n\nRespond with ONLY valid JSON."},
                {"role": "user", "content": user_prompt},
            ],
        )
        text = resp.choices[0].message.content
        return _parse_json(text)

    raise LLMError(f"Unknown LLM_PROVIDER: {provider}")


def _parse_json(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:]
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        raise LLMError(f"LLM did not return valid JSON: {e}\nRaw text: {text[:500]}") from e
