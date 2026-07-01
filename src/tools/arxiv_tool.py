"""
arXiv retrieval tool — hits the public arXiv API (no key required).
http://export.arxiv.org/api/query
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

import requests

from src.schemas import RetrievedDoc, SourceType

ARXIV_API = "http://export.arxiv.org/api/query"
ATOM_NS = "{http://www.w3.org/2005/Atom}"


def search_arxiv(query: str, sub_question_id: str, max_results: int = 3) -> list[RetrievedDoc]:
    params = {"search_query": f"all:{query}", "start": 0, "max_results": max_results}
    resp = requests.get(ARXIV_API, params=params, timeout=10)
    resp.raise_for_status()

    root = ET.fromstring(resp.text)
    docs: list[RetrievedDoc] = []
    for entry in root.findall(f"{ATOM_NS}entry"):
        title_el = entry.find(f"{ATOM_NS}title")
        summary_el = entry.find(f"{ATOM_NS}summary")
        link_el = entry.find(f"{ATOM_NS}id")

        title = (title_el.text or "").strip().replace("\n", " ") if title_el is not None else ""
        summary = (summary_el.text or "").strip().replace("\n", " ") if summary_el is not None else ""
        url = (link_el.text or "").strip() if link_el is not None else ""

        docs.append(
            RetrievedDoc(
                sub_question_id=sub_question_id,
                source_type=SourceType.ACADEMIC,
                title=title,
                url=url,
                snippet=summary[:400],
            )
        )
    return docs
