from __future__ import annotations

import pytest

from src.instructions import INSTRUCTIONS, get_instruction


def test_get_instruction_returns_expected_prompt() -> None:
    prompt = get_instruction("basic_chatbot")

    assert "Lab 1 assistant" in prompt
    assert prompt == INSTRUCTIONS["basic_chatbot"]


def test_get_instruction_raises_for_unknown_name() -> None:
    with pytest.raises(ValueError, match="Unknown instruction set"):
        get_instruction("missing_prompt")