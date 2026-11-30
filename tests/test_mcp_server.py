"""
The MCP server exposes the agent's tools (same definitions, same validation) and a full-answer tool to MCP clients.
Exercised in-process through FastMCP's list/call API with the data access faked; no database, no network.
"""
import asyncio
import json
import sys
import uuid
from contextlib import contextmanager
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import mcp_server  # noqa: E402
from app.agent import tools as tools_mod  # noqa: E402
from app.retrieval.vector_store import RetrievedChunk  # noqa: E402

DOC_A = uuid.uuid4()
CHUNKS = [RetrievedChunk(chunk_id=uuid.uuid4(), document_id=DOC_A, filename="vendor.pdf", page_number=4,
                         text="Either party may terminate with 30 days notice.", similarity=0.91)]


class FakeDoc:
    id, filename, num_pages, primary_language = DOC_A, "vendor-agreement-2023.pdf", 12, "en"


class FakeChunkRow:
    def __init__(self, page):
        self.id, self.document_id, self.page_number, self.chunk_index, self.text = uuid.uuid4(), DOC_A, page, 0, f"Page {page}."


class FakeEmbedder:
    def embed(self, texts):
        return [[0.0, 0.1] for _ in texts]


@pytest.fixture(autouse=True)
def fakes(monkeypatch):
    @contextmanager
    def fake_scope():
        yield None

    monkeypatch.setattr(mcp_server, "session_scope", fake_scope)
    monkeypatch.setattr(mcp_server, "_embedder", lambda: FakeEmbedder())
    monkeypatch.setattr(tools_mod, "_search", lambda db, e, query, top_k, ids: CHUNKS if "terminat" in query.lower() else [])
    monkeypatch.setattr(tools_mod, "_fetch_documents", lambda db, fc, lang, limit: [FakeDoc()] if not lang or lang == "en" else [])
    monkeypatch.setattr(tools_mod, "_fetch_pages", lambda db, doc, p0, p1: [(FakeChunkRow(p), "vendor.pdf") for p in range(p0, p1 + 1)])
    monkeypatch.setattr(mcp_server, "answer_question", lambda db, question, top_k=None, document_ids=None: {
        "generation": "30 days [1].", "language": "en", "citations": [{"filename": "vendor.pdf", "page_number": 4}],
        "faithfulness_score": 0.9, "retried": False, "tool_trace": [{"round": 1, "tool": "search_corpus", "arguments": {"query": question}, "chunks": 1}],
    })


def _text(parts) -> str:
    return "".join(getattr(p, "text", "") or getattr(p, "content", "") for p in parts)


def test_tools_are_listed_with_schemas():
    tools = {t.name: t for t in asyncio.run(mcp_server.mcp.list_tools())}
    assert set(tools) == {"search_corpus", "list_documents", "get_document_pages", "ask"}
    assert "query" in tools["search_corpus"].inputSchema["properties"]
    assert tools["get_document_pages"].inputSchema["required"] == ["document_id", "page_from"]
    assert all(t.description for t in tools.values())


def test_search_and_pages_run_the_shared_tools():
    out = _text(asyncio.run(mcp_server.mcp.call_tool("search_corpus", {"query": "termination notice", "top_k": 3})))
    assert "vendor.pdf p.4" in out and "30 days" in out
    out = _text(asyncio.run(mcp_server.mcp.call_tool("get_document_pages", {"document_id": str(DOC_A), "page_from": 2, "page_to": 3})))
    assert "Page 2." in out and "Page 3." in out
    out = _text(asyncio.run(mcp_server.mcp.call_tool("list_documents", {"language": "es"})))
    assert "No completed documents" in out


def test_invalid_arguments_are_reported_not_raised():
    out = _text(asyncio.run(mcp_server.mcp.call_tool("search_corpus", {"query": "termination", "top_k": 999})))
    assert out.startswith("error: invalid arguments") and "top_k" in out


def test_ask_returns_a_cited_answer_as_json():
    out = json.loads(_text(asyncio.run(mcp_server.mcp.call_tool("ask", {"question": "notice period?"}))))
    assert out["answer"] == "30 days [1]." and out["citations"][0]["filename"] == "vendor.pdf"
    assert out["tool_trace"][0]["tool"] == "search_corpus" and out["faithfulness_score"] == 0.9


def test_documents_resource():
    uris = {str(r.uri) for r in asyncio.run(mcp_server.mcp.list_resources())}
    assert "corpus://documents" in uris
    body = _text(asyncio.run(mcp_server.mcp.read_resource("corpus://documents")))
    assert "vendor-agreement-2023.pdf" in body and "12 pages" in body
