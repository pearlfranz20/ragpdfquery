"""
The provider adapters for tool calling: the neutral message history converts to OpenAI function calling and to
Anthropic (Bedrock) tool use correctly, and the responses parse back into ToolTurns. Clients are faked; no network.
"""
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agent.llm import (  # noqa: E402
    BedrockChatProvider,
    OpenAIChatProvider,
    ToolCall,
    parse_anthropic_response,
    parse_openai_response,
    to_anthropic_messages,
    to_anthropic_tools,
    to_openai_messages,
    to_openai_tools,
)
from app.agent.tools import ToolSpec  # noqa: E402

SPECS = [ToolSpec(name="search_corpus", description="Search the corpus.",
                  parameters={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]})]

HISTORY = [
    {"role": "user", "content": "Question: notice period?"},
    {"role": "assistant", "content": "", "tool_calls": [ToolCall("c1", "search_corpus", {"query": "notice"}),
                                                        ToolCall("c2", "search_corpus", {"query": "termination"})]},
    {"role": "tool", "tool_call_id": "c1", "name": "search_corpus", "content": "[1] vendor.pdf p.4 ..."},
    {"role": "tool", "tool_call_id": "c2", "name": "search_corpus", "content": "No passages found"},
]


# ---- OpenAI ---------------------------------------------------------------------------------
def test_openai_messages_and_tools():
    msgs = to_openai_messages("sys", HISTORY)
    assert msgs[0] == {"role": "system", "content": "sys"}
    assistant = msgs[2]
    assert assistant["content"] is None and len(assistant["tool_calls"]) == 2
    assert assistant["tool_calls"][0]["type"] == "function"
    assert json.loads(assistant["tool_calls"][0]["function"]["arguments"]) == {"query": "notice"}
    assert msgs[3] == {"role": "tool", "tool_call_id": "c1", "content": "[1] vendor.pdf p.4 ..."}
    tools = to_openai_tools(SPECS)
    assert tools[0]["function"]["name"] == "search_corpus" and tools[0]["function"]["parameters"]["required"] == ["query"]


def test_openai_response_parsing_including_malformed_arguments():
    message = SimpleNamespace(content=None, tool_calls=[
        SimpleNamespace(id="c1", function=SimpleNamespace(name="search_corpus", arguments='{"query": "notice", "top_k": 3}')),
        SimpleNamespace(id="c2", function=SimpleNamespace(name="search_corpus", arguments='{"query": ')),
    ])
    turn = parse_openai_response(message)
    assert turn.text == "" and [c.name for c in turn.tool_calls] == ["search_corpus", "search_corpus"]
    assert turn.tool_calls[0].arguments == {"query": "notice", "top_k": 3}
    assert "_malformed_arguments" in turn.tool_calls[1].arguments
    assert parse_openai_response(SimpleNamespace(content="done", tool_calls=None)).tool_calls == []


def test_openai_provider_sends_tools_and_auto_choice():
    captured = {}

    class FakeCompletions:
        def create(self, **kwargs):
            captured.update(kwargs)
            msg = SimpleNamespace(content=None, tool_calls=[SimpleNamespace(id="x", function=SimpleNamespace(name="search_corpus", arguments='{"query": "q"}'))])
            return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

    provider = OpenAIChatProvider.__new__(OpenAIChatProvider)
    provider.client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    provider.model = "gpt-test"
    turn = provider.complete_with_tools("sys", HISTORY[:1], SPECS, max_tokens=50)
    assert captured["tool_choice"] == "auto" and captured["tools"][0]["function"]["name"] == "search_corpus"
    assert captured["model"] == "gpt-test" and captured["max_tokens"] == 50
    assert turn.tool_calls[0].arguments == {"query": "q"}


# ---- Anthropic on Bedrock ---------------------------------------------------------------------
def test_anthropic_messages_merge_tool_results_into_one_user_turn():
    msgs = to_anthropic_messages(HISTORY)
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
    assert msgs[0]["content"] == [{"type": "text", "text": "Question: notice period?"}]
    uses = [b for b in msgs[1]["content"] if b["type"] == "tool_use"]
    assert [u["id"] for u in uses] == ["c1", "c2"] and uses[0]["input"] == {"query": "notice"}
    results = msgs[2]["content"]
    assert [r["type"] for r in results] == ["tool_result", "tool_result"] and results[1]["tool_use_id"] == "c2"
    tools = to_anthropic_tools(SPECS)
    assert tools[0]["input_schema"]["required"] == ["query"] and "description" in tools[0]


def test_anthropic_response_parsing():
    payload = {"content": [{"type": "text", "text": "Looking that up. "},
                           {"type": "tool_use", "id": "t1", "name": "list_documents", "input": {"language": "es"}}]}
    turn = parse_anthropic_response(payload)
    assert turn.text == "Looking that up. " and turn.tool_calls == [ToolCall("t1", "list_documents", {"language": "es"})]
    assert parse_anthropic_response({"content": [{"type": "text", "text": "done"}]}).tool_calls == []


def test_bedrock_provider_sends_tools_and_parses_tool_use():
    captured = {}

    class FakeClient:
        def invoke_model(self, **kwargs):
            captured.update(kwargs)
            body = {"content": [{"type": "tool_use", "id": "t1", "name": "search_corpus", "input": {"query": "q"}}]}
            return {"body": io.BytesIO(json.dumps(body).encode())}

    provider = BedrockChatProvider.__new__(BedrockChatProvider)
    provider.client = FakeClient()
    provider.model_id = "anthropic.test"
    turn = provider.complete_with_tools("sys", HISTORY, SPECS)
    sent = json.loads(captured["body"])
    assert sent["tools"][0]["name"] == "search_corpus" and sent["tool_choice"] == {"type": "auto"}
    assert sent["system"] == "sys" and [m["role"] for m in sent["messages"]] == ["user", "assistant", "user"]
    assert turn.tool_calls[0] == ToolCall("t1", "search_corpus", {"query": "q"})
