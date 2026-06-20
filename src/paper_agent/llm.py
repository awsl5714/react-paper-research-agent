"""Multi-provider LLM abstraction supporting Claude and DeepSeek."""

from __future__ import annotations

import anthropic
import openai

from .config import AgentConfig, Provider


def call_llm(config: AgentConfig, system: str, user: str) -> str:
    """Call the configured LLM provider and return the text response."""
    if config.provider == Provider.CLAUDE:
        return _call_claude(config.claude_model, system, user)
    elif config.provider == Provider.DEEPSEEK:
        return _call_deepseek(config.deepseek_model, config.deepseek_api_key, system, user)
    raise ValueError(f"Unknown provider: {config.provider}")


def _call_claude(model: str, system: str, user: str) -> str:
    client = anthropic.Anthropic()
    response = client.messages.create(
        model=model,
        max_tokens=4096,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    return response.content[0].text


def _call_deepseek(model: str, api_key: str, system: str, user: str) -> str:
    client = openai.OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        max_tokens=4096,
    )
    return response.choices[0].message.content or ""
