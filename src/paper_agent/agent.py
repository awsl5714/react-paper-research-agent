"""ReAct agent with LangGraph state machine."""

from __future__ import annotations

import json
import logging
from typing import Literal

from langgraph.graph import END, StateGraph

from .config import AgentConfig
from .llm import call_llm
from .state import AgentState, PaperInfo
from .tools.arxiv_tool import search_arxiv
from .tools.semantic_scholar_tool import search_semantic_scholar

logger = logging.getLogger(__name__)

REACT_SYSTEM = """You are a research assistant that helps users survey academic papers on a given topic.

You follow the ReAct (Reasoning + Acting) framework:
1. **Thought**: Reason about what information you need next
2. **Action**: Choose a tool to use
3. **Observation**: Process the tool's results

Available tools:
- search_arxiv(query): Search arXiv for papers
- search_semantic_scholar(query): Search Semantic Scholar for papers
- summarize_paper(title, abstract): Generate a summary of a paper
- write_report: Compile findings into a markdown report

Respond in JSON format:
{
    "thought": "your reasoning",
    "action": "tool_name",
    "action_input": "input for the tool"
}

When you have collected enough papers (at least 5-8) and summarized them, use "write_report" action.
If you need to stop, set action to "finish"."""


def create_agent(config: AgentConfig | None = None) -> StateGraph:
    """Create the ReAct agent graph."""
    if config is None:
        config = AgentConfig()

    def plan_node(state: AgentState) -> dict:
        """Generate initial research plan."""
        prompt = (
            f"Create a brief research plan for the following question:\n\n"
            f"{state.research_question}\n\n"
            f"List 3-5 search queries to use for finding relevant papers. "
            f"Output as a numbered list of search queries, nothing else."
        )
        plan = call_llm(config, "You are a research planning assistant.", prompt)
        return {"plan": plan, "current_action": "search"}

    def reason_node(state: AgentState) -> dict:
        """ReAct reasoning step: decide next action."""
        collected_info = ""
        if state.collected_papers:
            papers_list = "\n".join(
                f"- {p.title} ({p.year}) [{p.source}]"
                for p in state.collected_papers
            )
            collected_info = f"\n\nPapers collected so far ({len(state.collected_papers)}):\n{papers_list}"

        summaries_info = ""
        if state.summaries:
            summaries_info = f"\n\nSummaries written: {len(state.summaries)}"

        prompt = (
            f"Research question: {state.research_question}\n"
            f"Research plan:\n{state.plan}\n"
            f"Current iteration: {state.iteration + 1}/{config.max_iterations}"
            f"{collected_info}{summaries_info}\n\n"
            f"What should we do next? Respond in JSON format with thought, action, action_input."
        )

        response = call_llm(config, REACT_SYSTEM, prompt)

        try:
            start = response.find("{")
            end = response.rfind("}") + 1
            if start >= 0 and end > start:
                parsed = json.loads(response[start:end])
            else:
                parsed = {"thought": response, "action": "finish", "action_input": ""}
        except json.JSONDecodeError:
            parsed = {"thought": response, "action": "finish", "action_input": ""}

        action = parsed.get("action", "finish")
        logger.info("Thought: %s", parsed.get("thought", ""))
        logger.info("Action: %s", action)

        action_input = parsed.get("action_input", "")

        return {
            "current_action": action,
            "action_input": action_input,
            "iteration": state.iteration + 1,
        }

    def search_arxiv_node(state: AgentState) -> dict:
        """Search arXiv for papers."""
        query = state.action_input if state.action_input else state.research_question

        results = search_arxiv(query, max_results=config.arxiv_max_results)
        new_papers = [
            PaperInfo(
                title=r["title"],
                authors=r["authors"],
                abstract=r["abstract"],
                year=r["published"][:4] if r["published"] else None,
                url=r["url"],
                source="arXiv",
            )
            for r in results
        ]
        deduplicated = _deduplicate_papers(state.collected_papers, new_papers)
        return {"collected_papers": state.collected_papers + deduplicated}

    def _normalize_title(title: str) -> str:
        """Normalize title for deduplication: lowercase, collapse whitespace."""
        import re as _re
        return _re.sub(r"\s+", " ", title.lower().strip())

    def _deduplicate_papers(
        existing: list[PaperInfo], new: list[PaperInfo]
    ) -> list[PaperInfo]:
        """Deduplicate papers by normalized title."""
        existing_titles = {_normalize_title(p.title) for p in existing}
        unique = []
        for p in new:
            key = _normalize_title(p.title)
            if key not in existing_titles:
                unique.append(p)
                existing_titles.add(key)
        return unique

    def search_s2_node(state: AgentState) -> dict:
        """Search Semantic Scholar for papers."""
        query = state.action_input if state.action_input else state.research_question
        results = search_semantic_scholar(query, max_results=config.semantic_scholar_max_results)
        new_papers = [
            PaperInfo(
                title=r["title"],
                authors=r["authors"],
                abstract=r.get("abstract", "") or "",
                year=r.get("year"),
                url=r["url"],
                source="Semantic Scholar",
            )
            for r in results
        ]
        deduplicated = _deduplicate_papers(state.collected_papers, new_papers)
        return {"collected_papers": state.collected_papers + deduplicated}

    def summarize_node(state: AgentState) -> dict:
        """Summarize collected papers."""
        unsummarized = state.collected_papers[state.papers_summarized:]
        if not unsummarized:
            return {}

        batch = unsummarized[:3]
        papers_text = "\n\n".join(
            f"Title: {p.title}\nAuthors: {', '.join(p.authors)}\n"
            f"Year: {p.year}\nAbstract: {p.abstract}"
            for p in batch
        )

        prompt = (
            f"Summarize each of the following papers in 2-3 sentences, "
            f"focusing on their key contributions and methods:\n\n{papers_text}"
        )
        summary = call_llm(
            config,
            "You are an academic paper summarization assistant.",
            prompt,
        )
        return {
            "summaries": state.summaries + [summary],
            "papers_summarized": state.papers_summarized + len(batch),
        }

    def report_node(state: AgentState) -> dict:
        """Generate the final markdown report."""
        papers_section = "\n\n".join(
            f"### {i+1}. {p.title}\n"
            f"- **Authors:** {', '.join(p.authors)}\n"
            f"- **Year:** {p.year}\n"
            f"- **Source:** [{p.source}]({p.url})\n"
            f"- **Abstract:** {p.abstract[:300]}..."
            for i, p in enumerate(state.collected_papers)
        )

        summaries_text = "\n\n".join(state.summaries) if state.summaries else "No summaries generated."

        prompt = (
            f"Write a comprehensive literature review in Markdown format on the topic:\n\n"
            f"**{state.research_question}**\n\n"
            f"Based on these papers:\n{papers_section}\n\n"
            f"Paper summaries:\n{summaries_text}\n\n"
            f"Structure:\n"
            f"1. # Introduction\n"
            f"2. # Key Themes\n"
            f"3. # Methodology Overview\n"
            f"4. # Research Gaps\n"
            f"5. # Conclusion\n"
            f"6. # References\n\n"
            f"Cite using [Author, Year] format. Write in the same language as the question."
        )

        report = call_llm(
            config,
            "You are an academic literature review writer.",
            prompt,
        )
        return {"final_report": report, "should_stop": True}

    def route_action(state: AgentState) -> Literal[
        "search_arxiv", "search_s2", "summarize", "report", "reason", "__end__"
    ]:
        """Route to the next node based on the current action."""
        if state.should_stop or state.iteration >= config.max_iterations:
            if state.final_report:
                return "__end__"
            return "report"

        action = state.current_action
        if action == "search_arxiv":
            return "search_arxiv"
        elif action == "search_semantic_scholar":
            return "search_s2"
        elif action == "summarize_paper":
            return "summarize"
        elif action == "write_report":
            return "report"
        elif action == "finish":
            if not state.final_report:
                return "report"
            return "__end__"
        return "reason"

    graph = StateGraph(AgentState)

    graph.add_node("plan", plan_node)
    graph.add_node("reason", reason_node)
    graph.add_node("search_arxiv", search_arxiv_node)
    graph.add_node("search_s2", search_s2_node)
    graph.add_node("summarize", summarize_node)
    graph.add_node("report", report_node)

    graph.set_entry_point("plan")
    graph.add_edge("plan", "search_arxiv")
    graph.add_edge("search_arxiv", "search_s2")
    graph.add_edge("search_s2", "reason")
    graph.add_conditional_edges("reason", route_action)
    graph.add_edge("summarize", "reason")
    graph.add_edge("report", END)

    return graph.compile()
