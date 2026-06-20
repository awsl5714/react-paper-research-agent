# ReAct Paper Research Agent

A multi-step reasoning research assistant built with LangGraph that automatically plans, searches, summarizes, and generates literature review reports.

## Features

- **ReAct Framework**: Thought → Action → Observation loop for structured research
- **Multi-Source Search**: arXiv API + Semantic Scholar API
- **LangGraph State Machine**: Controlled execution with planning, search, summarize, and report nodes
- **Dual Provider**: Switch between Claude (Anthropic) and DeepSeek
- **Markdown Reports**: Generates structured literature review with citations
- **Configurable**: Max iterations, provider selection, output directory

## Architecture

```
                    ┌─────────┐
                    │  Plan   │
                    └────┬────┘
                         │
               ┌─────────▼─────────┐
               │   Search arXiv    │
               └─────────┬─────────┘
                         │
            ┌────────────▼────────────┐
            │ Search Semantic Scholar │
            └────────────┬────────────┘
                         │
                  ┌──────▼──────┐
            ┌────►│   Reason    │◄────┐
            │     └──────┬──────┘     │
            │            │            │
            │     ┌──────▼──────┐     │
            │     │   Route     │     │
            │     └──┬───┬───┬──┘     │
            │        │   │   │        │
    ┌───────▼──┐  ┌──▼─┐ │ ┌─▼──────┐│
    │Summarize │  │arXiv│ │ │   S2   ││
    └───────┬──┘  └──┬─┘ │ └─┬──────┘│
            │        │   │   │        │
            └────────┘   │   └────────┘
                         │
                  ┌──────▼──────┐
                  │   Report    │
                  └──────┬──────┘
                         │
                      ┌──▼──┐
                      │ END │
                      └─────┘
```

## Quick Start

### Prerequisites

- Python 3.10+
- API key for at least one provider:
  - [Anthropic API key](https://console.anthropic.com/) (for Claude)
  - [DeepSeek API key](https://platform.deepseek.com/) (for DeepSeek)

### Installation

```bash
git clone https://github.com/awsl5714/react-paper-research-agent.git
cd react-paper-research-agent
pip install -e .
```

### Configuration

```bash
cp .env.example .env
# Edit .env and add your API keys
export ANTHROPIC_API_KEY=your-key
export DEEPSEEK_API_KEY=your-key  # optional
```

### Usage

```bash
# Using Claude (default)
paper-agent "What are the recent advances in vision-language models?"

# Using DeepSeek
paper-agent "大语言模型的推理能力研究进展" --provider deepseek

# With verbose logging
paper-agent "Retrieval-Augmented Generation techniques" -v --max-iterations 15

# Custom output directory
paper-agent "Diffusion models for image generation" --output ./reports
```

### Output

The agent generates a Markdown report in the output directory:

```markdown
# Literature Review: [Your Topic]

## Introduction
...

## Key Themes
...

## Methodology Overview
...

## Research Gaps
...

## Conclusion
...

## References
[Author, Year] - Title ...
```

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Agent Framework | [LangGraph](https://github.com/langchain-ai/langgraph) |
| LLM (Option 1) | Claude via [Anthropic SDK](https://github.com/anthropics/anthropic-sdk-python) |
| LLM (Option 2) | DeepSeek via [OpenAI SDK](https://github.com/openai/openai-python) |
| Paper Search | [arXiv API](https://arxiv.org/help/api/), [Semantic Scholar API](https://api.semanticscholar.org/) |
| Validation | Pydantic v2 |

## Project Structure

```
src/paper_agent/
├── agent.py           # LangGraph state machine & ReAct nodes
├── cli.py             # CLI interface
├── config.py          # Configuration with provider switching
├── llm.py             # Multi-provider LLM abstraction
├── state.py           # Agent state definition
└── tools/
    ├── arxiv_tool.py           # arXiv API search
    └── semantic_scholar_tool.py # Semantic Scholar API search
```

## License

MIT
