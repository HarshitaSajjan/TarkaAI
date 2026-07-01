"""Node 2: Retrieve evidence for a sub-question across web + academic sources."""

from __future__ import annotations

from src.schemas import RetrievalResult, RetrievedDoc, SubQuestion
from src.tools.arxiv_tool import search_arxiv
from src.tools.web_search_tool import search_wikipedia


def retrieve(sub_question: SubQuestion, offline_docs: list[RetrievedDoc] | None = None) -> RetrievalResult:
    """
    Pulls docs from arXiv (academic) and Wikipedia (web).
    Pass offline_docs to bypass network calls during tests.
    """
    if offline_docs is not None:
        return RetrievalResult(sub_question_id=sub_question.id, docs=offline_docs)

    docs: list[RetrievedDoc] = []
    docs.extend(search_arxiv(sub_question.text, sub_question.id, max_results=2))
    docs.extend(search_wikipedia(sub_question.text, sub_question.id, max_results=2))
    return RetrievalResult(sub_question_id=sub_question.id, docs=docs)
