"""CLI interface for the ReAct Paper Research Agent."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from .agent import create_agent
from .config import AgentConfig, Provider
from .state import AgentState


def main():
    parser = argparse.ArgumentParser(description="ReAct Paper Research Agent")
    parser.add_argument("question", help="Research question to investigate")
    parser.add_argument(
        "--provider",
        choices=["claude", "deepseek"],
        default="claude",
        help="LLM provider (default: claude)",
    )
    parser.add_argument("--max-iterations", type=int, default=10, help="Max ReAct iterations")
    parser.add_argument("--output", default="./output", help="Output directory")
    parser.add_argument("--verbose", "-v", action="store_true", help="Enable verbose logging")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    config = AgentConfig(
        provider=Provider(args.provider),
        max_iterations=args.max_iterations,
        output_dir=args.output,
    )

    agent = create_agent(config)
    initial_state = AgentState(research_question=args.question)

    print(f"Researching: {args.question}")
    print(f"Provider: {config.provider.value}")
    print("-" * 60)

    final_state = agent.invoke(initial_state.model_dump())

    report = final_state.get("final_report", "")
    if not report:
        print("No report generated.")
        return

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    slug = args.question[:50].replace(" ", "_").replace("/", "_")
    output_path = output_dir / f"{slug}_report.md"
    output_path.write_text(report, encoding="utf-8")

    print(f"\nReport saved to: {output_path}")
    print("\n" + "=" * 60)
    print(report[:500] + "..." if len(report) > 500 else report)


if __name__ == "__main__":
    main()
