from __future__ import annotations

import argparse

from src.lab_cases.agentic_system import run_agentic_lab
from src.lab_cases.basic_chatbot import run_basic_chatbot
from src.lab_cases.tool_chatbot import run_tool_chatbot


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one of the AI Data Factory teaching labs.")
    parser.add_argument(
        "--case",
        choices=["basic", "tools", "agentic"],
        help="Which lab case to run.",
    )
    args = parser.parse_args()

    if args.case == "agentic":
        run_agentic_lab()
    elif args.case == "tools":
        run_tool_chatbot()
    else:
        run_basic_chatbot()


if __name__ == "__main__":
    main()