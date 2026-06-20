"""Semantic Scholar API search tool."""

from __future__ import annotations

import logging

import httpx

logger = logging.getLogger(__name__)

S2_API = "https://api.semanticscholar.org/graph/v1/paper/search"


def search_semantic_scholar(query: str, max_results: int = 5) -> list[dict]:
    """Search Semantic Scholar for papers matching the query."""
    params = {
        "query": query,
        "limit": max_results,
        "fields": "title,authors,abstract,year,citationCount,url,externalIds",
    }

    try:
        resp = httpx.get(S2_API, params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()
    except httpx.HTTPError as e:
        logger.warning("Semantic Scholar API request failed: %s", e)
        return []

    results = []
    for paper in data.get("data", []):
        authors = [a.get("name", "") for a in paper.get("authors", [])]
        results.append({
            "paper_id": paper.get("paperId", ""),
            "title": paper.get("title", ""),
            "authors": authors,
            "abstract": paper.get("abstract", ""),
            "year": paper.get("year"),
            "citation_count": paper.get("citationCount", 0),
            "url": paper.get("url", ""),
            "doi": paper.get("externalIds", {}).get("DOI", ""),
        })

    return results
