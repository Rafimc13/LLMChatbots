from __future__ import annotations

from src.lab_cases.tool_chatbot import ToolEnabledChatbot
from src.openai_wrapper import ToolRunResult
from src.schemas import ToolChatResponse
from src.tools.course_tools import LocalTool


class FakeToolWrapper:
    def __init__(self) -> None:
        self.tool_loop_messages: list[dict[str, str]] | None = None
        self.structured_messages: list[dict[str, str]] | None = None

    def build_messages(
        self,
        system_prompt: str,
        conversation: list[dict[str, str]] | None = None,
        user_message: str | None = None,
    ) -> list[dict[str, str]]:
        messages = [{"role": "system", "content": system_prompt}]
        if conversation:
            messages.extend(conversation)
        if user_message is not None:
            messages.append({"role": "user", "content": user_message})
        return messages

    def run_tool_loop(self, messages: list[dict[str, str]], tools: list[LocalTool]) -> ToolRunResult:
        self.tool_loop_messages = messages
        return ToolRunResult(
            final_text="Tool grounded answer",
            messages=messages + [{"role": "assistant", "content": "Tool grounded answer"}],
            tools_used=["lookup_dataset"],
        )

    def generate_structured_output(self, messages: list[dict[str, str]], output_schema: type[ToolChatResponse]) -> ToolChatResponse:
        self.structured_messages = messages
        return output_schema(
            answer="Structured answer",
            tools_used=[],
            confidence="high",
            follow_up_question=None,
        )


def test_tool_chatbot_returns_structured_answer_and_tool_usage() -> None:
    wrapper = FakeToolWrapper()
    tools = [
        LocalTool(
            name="lookup_dataset",
            description="desc",
            parameters={"type": "object", "properties": {}, "required": [], "additionalProperties": False},
            handler=lambda: "unused",
        )
    ]
    chatbot = ToolEnabledChatbot(wrapper=wrapper, system_prompt="Tool prompt", tools=tools)

    response = chatbot.ask("Tell me about the support dataset")

    assert response.answer == "Structured answer"
    assert response.tools_used == ["lookup_dataset"]
    assert response.confidence == "high"
    assert chatbot.history == [
        {"role": "user", "content": "Tell me about the support dataset"},
        {"role": "assistant", "content": "Structured answer"},
    ]
    assert wrapper.tool_loop_messages == [
        {"role": "system", "content": "Tool prompt"},
        {"role": "user", "content": "Tell me about the support dataset"},
    ]
    assert wrapper.structured_messages is not None