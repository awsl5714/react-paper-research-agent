"""Tests for agent state and deduplication logic."""

import re

from paper_agent.state import AgentState, PaperInfo


def test_agent_state_defaults():
    state = AgentState(research_question="test question")
    assert state.research_question == "test question"
    assert state.iteration == 0
    assert state.collected_papers == []
    assert state.should_stop is False
    assert state.papers_summarized == 0


def test_paper_info_creation():
    p = PaperInfo(
        title="Test Paper",
        authors=["Author A", "Author B"],
        abstract="Test abstract",
        year=2024,
        url="https://arxiv.org/abs/2401.00001",
        source="arXiv",
    )
    assert p.title == "Test Paper"
    assert len(p.authors) == 2


def test_title_normalization_for_dedup():
    def normalize(title: str) -> str:
        return re.sub(r"\s+", " ", title.lower().strip())

    assert normalize("Attention Is All  You Need") == normalize("attention is all you need")
    assert normalize("A  Paper\n  Title") == normalize("a paper title")
    assert normalize("  spaces  ") == "spaces"


def test_dedup_logic():
    def normalize(title: str) -> str:
        return re.sub(r"\s+", " ", title.lower().strip())

    existing = [
        PaperInfo(title="Paper One", source="arXiv"),
        PaperInfo(title="Paper Two", source="arXiv"),
    ]
    new = [
        PaperInfo(title="paper  one", source="S2"),  # duplicate
        PaperInfo(title="Paper Three", source="S2"),  # unique
    ]

    existing_titles = {normalize(p.title) for p in existing}
    unique = []
    for p in new:
        key = normalize(p.title)
        if key not in existing_titles:
            unique.append(p)
            existing_titles.add(key)

    assert len(unique) == 1
    assert unique[0].title == "Paper Three"
