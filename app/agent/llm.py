from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from tenacity import retry, stop_after_attempt, wait_exponential

from app.config import get_settings

settings = get_settings()


# ---- tool calling, provider-neutral ----------------------------------------------------------
@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ToolTurn:
    """One assistant turn: free text, and the tool calls the model wants made (empty = it is done)."""

    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)


# The planning loop keeps its history in a small provider-neutral shape and each provider
# converts it on the way out:
#   {"role": "user", "content": str}
#   {"role": "assistant", "content": str, "tool_calls": [ToolCall, ...]}
#   {"role": "tool", "tool_call_id": str, "name": str, "content": str}
Message = dict[str, Any]


class ChatProvider(ABC):
    @abstractmethod
    def complete(self, system: str, user: str, max_tokens: int = 1024, temperature: float = 0.1) -> str: ...

    @abstractmethod
    def complete_with_tools(self, system: str, messages: list[Message], tools: list, max_tokens: int = 1024,
                            temperature: float = 0.0) -> ToolTurn: ...


# ---- OpenAI: function calling ---------------------------------------------------------------
def to_openai_messages(system: str, messages: list[Message]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = [{"role": "system", "content": system}]
    for m in messages:
        if m["role"] == "assistant":
            entry: dict[str, Any] = {"role": "assistant", "content": m.get("content") or None}
            calls = m.get("tool_calls") or []
            if calls:
                entry["tool_calls"] = [
                    {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": json.dumps(c.arguments)}} for c in calls
                ]
            out.append(entry)
        elif m["role"] == "tool":
            out.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]})
        else:
            out.append({"role": "user", "content": m["content"]})
    return out


def to_openai_tools(tools: list) -> list[dict[str, Any]]:
    return [{"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.parameters}} for t in tools]


def parse_openai_response(message) -> ToolTurn:
    calls = []
    for tc in getattr(message, "tool_calls", None) or []:
        raw = tc.function.arguments or "{}"
        try:
            args = json.loads(raw)
        except json.JSONDecodeError:
            args = {"_malformed_arguments": raw}       # the tool layer turns this into an error the model can read
        calls.append(ToolCall(id=tc.id, name=tc.function.name, arguments=args if isinstance(args, dict) else {"value": args}))
    return ToolTurn(text=message.content or "", tool_calls=calls)


class OpenAIChatProvider(ChatProvider):
    def __init__(self):
        from openai import OpenAI

        self.client = OpenAI(api_key=settings.openai_api_key)
        self.model = settings.openai_chat_model

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=15))
    def complete(self, system: str, user: str, max_tokens: int = 1024, temperature: float = 0.1) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return resp.choices[0].message.content or ""

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=15))
    def complete_with_tools(self, system: str, messages: list[Message], tools: list, max_tokens: int = 1024,
                            temperature: float = 0.0) -> ToolTurn:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=to_openai_messages(system, messages),
            tools=to_openai_tools(tools),
            tool_choice="auto",
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return parse_openai_response(resp.choices[0].message)


# ---- Bedrock (Anthropic models): tool use ----------------------------------------------------
def to_anthropic_messages(messages: list[Message]) -> list[dict[str, Any]]:
    """Anthropic wants tool results as ``tool_result`` blocks inside a *user* message, and consecutive results
    for one assistant turn merged into a single message."""
    out: list[dict[str, Any]] = []
    for m in messages:
        if m["role"] == "assistant":
            blocks: list[dict[str, Any]] = []
            if m.get("content"):
                blocks.append({"type": "text", "text": m["content"]})
            for c in m.get("tool_calls") or []:
                blocks.append({"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments})
            out.append({"role": "assistant", "content": blocks or [{"type": "text", "text": "(no content)"}]})
        elif m["role"] == "tool":
            block = {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]}
            if out and out[-1]["role"] == "user" and out[-1]["content"] and out[-1]["content"][0].get("type") == "tool_result":
                out[-1]["content"].append(block)
            else:
                out.append({"role": "user", "content": [block]})
        else:
            out.append({"role": "user", "content": [{"type": "text", "text": m["content"]}]})
    return out


def to_anthropic_tools(tools: list) -> list[dict[str, Any]]:
    return [{"name": t.name, "description": t.description, "input_schema": t.parameters} for t in tools]


def parse_anthropic_response(payload: dict[str, Any]) -> ToolTurn:
    text, calls = [], []
    for block in payload.get("content", []):
        if block.get("type") == "text":
            text.append(block.get("text", ""))
        elif block.get("type") == "tool_use":
            inp = block.get("input") or {}
            calls.append(ToolCall(id=block["id"], name=block["name"], arguments=inp if isinstance(inp, dict) else {"value": inp}))
    return ToolTurn(text="".join(text), tool_calls=calls)


class BedrockChatProvider(ChatProvider):
    def __init__(self):
        import boto3

        self.client = boto3.client("bedrock-runtime", region_name=settings.aws_region)
        self.model_id = settings.bedrock_chat_model_id

    def _invoke(self, body: dict[str, Any]) -> dict[str, Any]:
        response = self.client.invoke_model(
            modelId=self.model_id, body=json.dumps(body), contentType="application/json", accept="application/json"
        )
        return json.loads(response["body"].read())

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=15))
    def complete(self, system: str, user: str, max_tokens: int = 1024, temperature: float = 0.1) -> str:
        # Anthropic-on-Bedrock message format
        payload = self._invoke(
            {
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": max_tokens,
                "temperature": temperature,
                "system": system,
                "messages": [{"role": "user", "content": user}],
            }
        )
        return "".join(block["text"] for block in payload.get("content", []) if block["type"] == "text")

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=15))
    def complete_with_tools(self, system: str, messages: list[Message], tools: list, max_tokens: int = 1024,
                            temperature: float = 0.0) -> ToolTurn:
        payload = self._invoke(
            {
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": max_tokens,
                "temperature": temperature,
                "system": system,
                "tools": to_anthropic_tools(tools),
                "tool_choice": {"type": "auto"},
                "messages": to_anthropic_messages(messages),
            }
        )
        return parse_anthropic_response(payload)


def get_chat_provider() -> ChatProvider:
    if settings.llm_provider == "bedrock":
        return BedrockChatProvider()
    return OpenAIChatProvider()
