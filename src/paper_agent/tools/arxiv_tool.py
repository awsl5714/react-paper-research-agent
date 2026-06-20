"""arXiv API search tool."""

from __future__ import annotations

import logging
from xml.etree import ElementTree

import httpx

logger = logging.getLogger(__name__)

ARXIV_API = "https://export.arxiv.org/api/query"


def search_arxiv(query: str, max_results: int = 5) -> list[dict]:
    """Search arXiv for papers matching the query."""
    params = {
        "search_query": f"all:{query}",
        "start": 0,
        "max_results": max_results,
        "sortBy": "relevance",
        "sortOrder": "descending",
    }

    try:
        resp = httpx.get(ARXIV_API, params=params, timeout=30)
        resp.raise_for_status()
    except httpx.HTTPError as e:
        logger.warning("arXiv API request failed: %s", e)
        return []

    ns = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
    root = ElementTree.fromstring(resp.text)
    entries = root.findall("atom:entry", ns)

    results = []
    for entry in entries:
        arxiv_id = entry.findtext("atom:id", "", ns).split("/abs/")[-1]
        title = entry.findtext("atom:title", "", ns).strip().replace("\n", " ")
        summary = entry.findtext("atom:summary", "", ns).strip()
        published = entry.findtext("atom:published", "", ns)[:10]
        authors = [
            a.findtext("atom:name", "", ns) for a in entry.findall("atom:author", ns)
        ]
        categories = [
            c.get("term", "") for c in entry.findall("atom:category", ns)
        ]

        results.append({
            "arxiv_id": arxiv_id,
            "title": title,
            "authors": authors,
            "abstract": summary,
            "published": published,
            "categories": categories,
            "url": f"https://arxiv.org/abs/{arxiv_id}",
        })

    return results
