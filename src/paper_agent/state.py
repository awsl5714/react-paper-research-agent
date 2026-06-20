"""Agent state definition for LangGraph."""

from __future__ import annotations

from typing import Annotated

from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field
from langchain_core.messages import BaseMessage


class PaperInfo(BaseModel):
    title: str = ""
    authors: list[str] = Field(default_factory=list)
    abstract: str = ""
    year: str | int | None = None
    url: str = ""
    source: str = ""


class AgentState(BaseModel):
    """State for the ReAct research agent."""

    research_question: str = ""
    messages: Annotated[list[BaseMessage], add_messages] = Field(default_factory=list)
    plan: str = ""
    collected_papers: list[PaperInfo] = Field(default_factory=list)
    summaries: list[str] = Field(default_factory=list)
    current_action: str = ""
    action_input: str = ""
    iteration: int = 0
    papers_summarized: int = 0
    should_stop: bool = False
    final_report: str = ""
