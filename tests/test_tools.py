"""Tests for research tools (arXiv & Semantic Scholar)."""

from paper_agent.tools.arxiv_tool import search_arxiv
from paper_agent.tools.semantic_scholar_tool import search_semantic_scholar


def test_arxiv_search_returns_results():
    results = search_arxiv("attention is all you need", max_results=2)
    assert len(results) > 0
    paper = results[0]
    assert "title" in paper
    assert "authors" in paper
    assert "abstract" in paper
    assert "arxiv_id" in paper
    assert "url" in paper


def test_arxiv_search_empty_query():
    results = search_arxiv("xyznonexistentquery12345", max_results=1)
    assert isinstance(results, list)


def test_semantic_scholar_returns_results():
    results = search_semantic_scholar("transformer neural network", max_results=2)
    assert len(results) > 0
    paper = results[0]
    assert "title" in paper
    assert "authors" in paper
    assert "paper_id" in paper
