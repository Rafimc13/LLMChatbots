from __future__ import annotations

from src.instructions import get_instruction
from src.openai_wrapper import OpenAIWrapper


class BasicChatbot:
    def __init__(self, wrapper: OpenAIWrapper | None = None, system_prompt: str | None = None) -> None:
        self.wrapper = wrapper or OpenAIWrapper()
        self.system_prompt = system_prompt or get_instruction("basic_chatbot")
        self.history: list[dict[str, str]] = []

    def ask(self, user_message: str) -> str:
        messages = self.wrapper.build_messages(
            system_prompt=self.system_prompt,
            conversation=self.history,
            user_message=user_message,
        )
        answer = self.wrapper.generate_text(messages)
        self.history.extend(
            [
                {"role": "user", "content": user_message},
                {"role": "assistant", "content": answer},
            ]
        )
        return answer


def run_basic_chatbot() -> None:
    chatbot = BasicChatbot()
    print("Running basic chatbot. Type 'exit' to stop.")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() == "exit":
            break
        print(f"Assistant: {chatbot.ask(user_input)}")


if __name__ == "__main__":
    run_basic_chatbot()
