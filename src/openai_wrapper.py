from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, TypeVar, cast

import numpy as np
import openai
import tiktoken
from openai.types.chat import (
    ChatCompletionAssistantMessageParam,
    ChatCompletionMessageParam,
    ChatCompletionSystemMessageParam,
    ChatCompletionToolMessageParam,
    ChatCompletionToolUnionParam,
    ChatCompletionUserMessageParam,
)
from pydantic import BaseModel

from src.config import Settings, get_settings
from src.tools.course_tools import LocalTool


SchemaT = TypeVar("SchemaT", bound=BaseModel)


@dataclass(slots=True)
class ToolRunResult:
    final_text: str
    messages: list[ChatCompletionMessageParam]
    tools_used: list[str]


class OpenAIWrapper:
    """Shared helper around the OpenAI Python SDK for teaching examples."""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self._client: openai.OpenAI | None = None
        self._tokenizer: Any | None = None

    @property
    def is_configured(self) -> bool:
        return bool(self.settings.api_key)

    @property
    def client(self) -> openai.OpenAI:
        if self._client is None:
            self._client = openai.OpenAI(
                api_key=self.settings.api_key,
                organization=self.settings.organization,
            )
        return self._client

    @property
    def tokenizer(self) -> Any:
        if self._tokenizer is None:
            self._tokenizer = tiktoken.encoding_for_model(self.settings.embedding_model)
        return self._tokenizer

    def _require_api_key(self) -> None:
        if not self.is_configured:
            raise RuntimeError("OPENAI_API_KEY is not set. Add it to .env or secrets.env before running this lab.")

    def build_messages(
        self,
        system_prompt: str,
        conversation: list[ChatCompletionMessageParam] | None = None,
        user_message: str | None = None,
    ) -> list[ChatCompletionMessageParam]:
        messages: list[ChatCompletionMessageParam] = [
            ChatCompletionSystemMessageParam(role="system", content=system_prompt)
        ]
        if conversation:
            messages.extend(conversation)
        if user_message is not None:
            messages.append(ChatCompletionUserMessageParam(role="user", content=user_message))
        return messages

    def generate_text(
        self,
        messages: list[ChatCompletionMessageParam],
        model: str | None = None,
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> str:
        self._require_api_key()
        response = self.client.chat.completions.create(
            model=model or self.settings.chat_model,
            messages=messages,
            temperature=temperature,
            max_completion_tokens=max_tokens or self.settings.max_completion_tokens,
        )
        return response.choices[0].message.content or ""

    def generate_structured_output(
        self,
        messages: list[ChatCompletionMessageParam],
        output_schema: type[SchemaT],
        model: str | None = None,
        temperature: float = 0.1,
        max_tokens: int | None = None,
    ) -> SchemaT:
        self._require_api_key()
        schema_json = json.dumps(output_schema.model_json_schema(), ensure_ascii=False)
        schema_prompt = (
            "Return only valid JSON that matches this schema exactly. "
            "Do not wrap the JSON in markdown fences. "
            f"Schema: {schema_json}"
        )
        structured_messages: list[ChatCompletionMessageParam] = [
            *messages,
            ChatCompletionSystemMessageParam(role="system", content=schema_prompt),
        ]
        response = self.client.chat.completions.create(
            model=model or self.settings.tool_model,
            messages=structured_messages,
            temperature=temperature,
            max_completion_tokens=max_tokens or self.settings.max_completion_tokens,
            response_format={"type": "json_object"},
        )
        raw_json = response.choices[0].message.content or "{}"
        return output_schema.model_validate_json(raw_json)

    def tokenize_text(self, text: str, max_token_length: int = 8000) -> str:
        tokens = self.tokenizer.encode(text)
        if len(tokens) > max_token_length:
            tokens = tokens[:max_token_length]
        return self.tokenizer.decode(tokens)

    def get_embeddings(
        self,
        texts: list[str],
        model: str | None = None,
        max_token_length: int = 8000,
    ) -> np.ndarray:
        self._require_api_key()
        vectors: list[list[float]] = []
        for text in texts:
            limited_text = self.tokenize_text(text=text, max_token_length=max_token_length)
            response = self.client.embeddings.create(
                model=model or self.settings.embedding_model,
                input=limited_text,
            )
            vectors.append(response.data[0].embedding)
        return np.array(vectors)

    def run_tool_loop(
        self,
        messages: list[ChatCompletionMessageParam],
        tools: list[LocalTool],
        model: str | None = None,
        temperature: float = 0.1,
        max_steps: int = 5,
    ) -> ToolRunResult:
        self._require_api_key()
        tool_map = {tool.name: tool for tool in tools}
        # LocalTool uses a generic JSON-schema mapping; the SDK expects its
        # TypedDict representation of that same function-tool payload.
        openai_tools = cast(
            list[ChatCompletionToolUnionParam], [tool.to_openai_tool() for tool in tools]
        )
        working_messages: list[ChatCompletionMessageParam] = [*messages]
        tools_used: list[str] = []

        for _ in range(max_steps):
            response = self.client.chat.completions.create(
                model=model or self.settings.tool_model,
                messages=working_messages,
                tools=openai_tools,
                tool_choice="auto",
                temperature=temperature,
                max_completion_tokens=self.settings.max_completion_tokens,
            )
            assistant_message = response.choices[0].message
            assistant_payload: ChatCompletionAssistantMessageParam = {
                "role": "assistant",
                "content": assistant_message.content or "",
            }
            if assistant_message.tool_calls:
                # SDK response tool calls serialize to the request payload shape.
                assistant_payload["tool_calls"] = cast(
                    Any, [tool_call.model_dump() for tool_call in assistant_message.tool_calls]
                )
            working_messages.append(assistant_payload)

            if not assistant_message.tool_calls:
                return ToolRunResult(
                    final_text=assistant_message.content or "",
                    messages=working_messages,
                    tools_used=tools_used,
                )

            for tool_call in assistant_message.tool_calls:
                if tool_call.type != "function":
                    raise RuntimeError(f"Unsupported tool call type: {tool_call.type}")
                arguments = json.loads(tool_call.function.arguments)
                tool = tool_map[tool_call.function.name]
                tool_result = tool.handler(**arguments)
                tools_used.append(tool.name)
                working_messages.append(
                    ChatCompletionToolMessageParam(
                        role="tool",
                        tool_call_id=tool_call.id,
                        content=tool_result,
                    )
                )

        raise RuntimeError("Tool loop exceeded the maximum number of steps.")


class OpenaiLLM(OpenAIWrapper):
    """Backward-compatible alias for the previous project wrapper name."""
