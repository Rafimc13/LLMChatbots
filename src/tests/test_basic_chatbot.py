from __future__ import annotations

from src.lab_cases.basic_chatbot import BasicChatbot


class FakeWrapper:
    def __init__(self) -> None:
        self.last_messages: list[dict[str, str]] | None = None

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
        self.last_messages = messages
        return messages

    def generate_text(self, messages: list[dict[str, str]]) -> str:
        self.last_messages = messages
        return "Synthetic answer"


def test_basic_chatbot_appends_history_after_each_turn() -> None:
    wrapper = FakeWrapper()
    chatbot = BasicChatbot(wrapper=wrapper, system_prompt="Test prompt")

    answer = chatbot.ask("Hello there")

    assert answer == "Synthetic answer"
    assert wrapper.last_messages == [
        {"role": "system", "content": "Test prompt"},
        {"role": "user", "content": "Hello there"},
    ]
    assert chatbot.history == [
        {"role": "user", "content": "Hello there"},
        {"role": "assistant", "content": "Synthetic answer"},
    ]


def test_basic_chatbot_reuses_existing_history_on_follow_up() -> None:
    wrapper = FakeWrapper()
    chatbot = BasicChatbot(wrapper=wrapper, system_prompt="Prompt")
    chatbot.history = [
        {"role": "user", "content": "First question"},
        {"role": "assistant", "content": "First answer"},
    ]

    chatbot.ask("Follow-up")

    assert wrapper.last_messages == [
        {"role": "system", "content": "Prompt"},
        {"role": "user", "content": "First question"},
        {"role": "assistant", "content": "First answer"},
        {"role": "user", "content": "Follow-up"},
    ]