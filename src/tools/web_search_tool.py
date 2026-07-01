"""
Wikipedia retrieval tool — hits the public Wikipedia REST API (no key required).
"""

from __future__ import annotations

import requests

from src.schemas import RetrievedDoc, SourceType

SEARCH_API = "https://en.wikipedia.org/w/api.php"


def search_wikipedia(query: str, sub_question_id: str, max_results: int = 3) -> list[RetrievedDoc]:
    params = {
        "action": "query",
        "list": "search",
        "srsearch": query,
        "format": "json",
        "srlimit": max_results,
    }
    resp = requests.get(SEARCH_API, params=params, timeout=10)
    resp.raise_for_status()
    data = resp.json()

    docs: list[RetrievedDoc] = []
    for item in data.get("query", {}).get("search", []):
        title = item.get("title", "")
        snippet = item.get("snippet", "").replace('<span class="searchmatch">', "").replace("</span>", "")
        page_id = item.get("pageid")
        url = f"https://en.wikipedia.org/?curid={page_id}"
        docs.append(
            RetrievedDoc(
                sub_question_id=sub_question_id,
                source_type=SourceType.WEB,
                title=title,
                url=url,
                snippet=snippet[:400],
            )
        )
    return docs
