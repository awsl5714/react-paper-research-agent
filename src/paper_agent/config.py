"""Configuration for the ReAct Paper Research Agent."""

import os
from enum import Enum
from pydantic import BaseModel, Field


class Provider(str, Enum):
    CLAUDE = "claude"
    DEEPSEEK = "deepseek"


class AgentConfig(BaseModel):
    provider: Provider = Field(
        default_factory=lambda: Provider(os.environ.get("AGENT_PROVIDER", "claude"))
    )
    claude_model: str = Field(default="claude-sonnet-4-20250514")
    deepseek_model: str = Field(default="deepseek-chat")
    deepseek_api_key: str = Field(
        default_factory=lambda: os.environ.get("DEEPSEEK_API_KEY", "")
    )
    max_iterations: int = Field(default=10, description="Maximum ReAct loop iterations")
    arxiv_max_results: int = Field(default=5)
    semantic_scholar_max_results: int = Field(default=5)
    output_dir: str = Field(default="./output")
