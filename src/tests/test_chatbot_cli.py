from __future__ import annotations

from unittest.mock import patch

from src import chatbot


def test_cli_routes_basic_case() -> None:
    with patch("sys.argv", ["chatbot.py", "--case", "basic"]):
        with patch("src.chatbot.run_basic_chatbot") as run_basic:
            chatbot.main()

    run_basic.assert_called_once_with()


def test_cli_routes_tools_case() -> None:
    with patch("sys.argv", ["chatbot.py", "--case", "tools"]):
        with patch("src.chatbot.run_tool_chatbot") as run_tools:
            chatbot.main()

    run_tools.assert_called_once_with()


def test_cli_routes_agentic_case() -> None:
    with patch("sys.argv", ["chatbot.py", "--case", "agentic"]):
        with patch("src.chatbot.run_agentic_lab") as run_agentic:
            chatbot.main()

    run_agentic.assert_called_once_with()