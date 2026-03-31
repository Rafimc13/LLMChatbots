from __future__ import annotations

from src.instructions import get_instruction
from src.openai_wrapper import OpenAIWrapper
from src.schemas import ToolChatResponse
from src.tools import build_course_tools
from src.tools.course_tools import LocalTool


class ToolEnabledChatbot:
    def __init__(
        self,
        wrapper: OpenAIWrapper | None = None,
        system_prompt: str | None = None,
        tools: list[LocalTool] | None = None,
    ) -> None:
        self.wrapper = wrapper or OpenAIWrapper()
        self.system_prompt = system_prompt or get_instruction("tool_chatbot")
        self.history: list[dict[str, str]] = []
        self.tools = tools or build_course_tools()

    def ask(self, user_message: str) -> ToolChatResponse:
        base_messages = self.wrapper.build_messages(
            system_prompt=self.system_prompt,
            conversation=self.history,
            user_message=user_message,
        )
        tool_result = self.wrapper.run_tool_loop(messages=base_messages, tools=self.tools)
        structured = self.wrapper.generate_structured_output(
            messages=tool_result.messages
            + [
                {
                    "role": "system",
                    "content": (
                        "Create the final student response. Include the final answer, the tools used in this turn, "
                        "confidence, and a follow-up question only if it is necessary."
                    ),
                }
            ],
            output_schema=ToolChatResponse,
        )
        self.history.extend(
            [
                {"role": "user", "content": user_message},
                {"role": "assistant", "content": structured.answer},
            ]
        )
        return structured.model_copy(update={"tools_used": tool_result.tools_used})


def run_tool_chatbot() -> None:
    chatbot = ToolEnabledChatbot()
    print("Running tool-based chatbot. Type 'exit' to stop.")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() == "exit":
            break
        response = chatbot.ask(user_input)
        print(f"Assistant: {response.answer}")
        print(f"Tools used: {response.tools_used or ['none']}")
        print(f"Confidence: {response.confidence}")
        if response.follow_up_question:
            print(f"Follow-up: {response.follow_up_question}")


if __name__ == "__main__":
    run_tool_chatbot()
