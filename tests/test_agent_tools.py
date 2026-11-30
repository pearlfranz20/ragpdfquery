"""
The planning loop and its tools, driven end to end with a scripted chat provider and fake data access.
No database, no network: the tool layer's query functions are swapped for in-memory fakes.
"""
import sys
import uuid
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.agent import graph as graph_mod  # noqa: E402
from app.agent import tools as tools_mod  # noqa: E402
from app.agent.graph import answer_question  # noqa: E402
from app.agent.llm import ToolCall, ToolTurn  # noqa: E402
from app.agent.tools import CorpusTools, ToolResult  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.retrieval.vector_store import RetrievedChunk  # noqa: E402

settings = get_settings()

DOC_A, DOC_B = uuid.uuid4(), uuid.uuid4()


def _chunk(doc: uuid.UUID, page: int, text: str, similarity: float = 0.9) -> RetrievedChunk:
    return RetrievedChunk(chunk_id=uuid.uuid4(), document_id=doc, filename="vendor.pdf" if doc == DOC_A else "policy.pdf",
                          page_number=page, text=text, similarity=similarity)


CORPUS = {
    "termination": [_chunk(DOC_A, 4, "Either party may terminate the agreement with 30 days written notice.")],
    "payment": [_chunk(DOC_A, 7, "Invoices are payable net 30."), _chunk(DOC_B, 2, "Expenses are reimbursed within 60 days.")],
}


class FakeDoc:
    def __init__(self, id_, filename, pages, lang):
        self.id, self.filename, self.num_pages, self.primary_language = id_, filename, pages, lang


DOCS = [FakeDoc(DOC_A, "vendor-agreement-2023.pdf", 12, "en"), FakeDoc(DOC_B, "politica-de-gastos.pdf", 5, "es")]


class FakeChunkRow:
    def __init__(self, doc, page, index):
        self.id, self.document_id, self.page_number, self.chunk_index = uuid.uuid4(), doc, page, index
        self.text = f"Page {page} text of the vendor agreement."


class FakeEmbedder:
    def embed(self, texts):
        return [[0.1, 0.2, 0.3] for _ in texts]


class FakeChat:
    """Scripted planner turns; grading says yes; generation returns a cited answer."""

    def __init__(self, turns=None, fail_planner=False):
        self.turns = list(turns or [])
        self.fail_planner = fail_planner
        self.planner_calls: list[list[dict]] = []

    def complete_with_tools(self, system, messages, tools, max_tokens=1024, temperature=0.0):
        if self.fail_planner:
            raise RuntimeError("provider down")
        self.planner_calls.append([dict(m) for m in messages])
        assert {t.name for t in tools} == {"search_corpus", "list_documents", "get_document_pages"}
        return self.turns.pop(0) if self.turns else ToolTurn(text="done")

    def complete(self, system, user, max_tokens=1024, temperature=0.1):
        if "relevance grader" in system:
            return "yes"
        return "The notice period is 30 days [1]."


@pytest.fixture(autouse=True)
def fakes(monkeypatch):
    def fake_search(db, embedder, query, top_k, document_ids):
        hits = [c for key, chunks in CORPUS.items() if key in query.lower() for c in chunks]
        if document_ids:
            hits = [c for c in hits if c.document_id in set(document_ids)]
        return hits[:top_k]

    def fake_docs(db, filename_contains, language, limit):
        out = [d for d in DOCS if (not filename_contains or filename_contains.lower() in d.filename.lower())
               and (not language or d.primary_language == language.lower())]
        return out[:limit]

    def fake_pages(db, document_id, page_from, page_to):
        if document_id != DOC_A:
            return []
        return [(FakeChunkRow(DOC_A, p, 0), "vendor-agreement-2023.pdf") for p in range(page_from, min(page_to, 12) + 1)]

    monkeypatch.setattr(tools_mod, "_search", fake_search)
    monkeypatch.setattr(tools_mod, "_fetch_documents", fake_docs)
    monkeypatch.setattr(tools_mod, "_fetch_pages", fake_pages)
    monkeypatch.setattr(graph_mod, "get_embedding_provider", lambda: FakeEmbedder())
    monkeypatch.setattr(graph_mod, "similarity_search", lambda db, vec, top_k=None, document_ids=None: CORPUS["termination"] + CORPUS["payment"])
    monkeypatch.setattr(settings, "enable_inline_faithfulness_check", False)
    monkeypatch.setattr(settings, "enable_tool_calling", True)
    monkeypatch.setattr(settings, "tool_max_rounds", 3)
    monkeypatch.setattr(settings, "tool_max_calls_per_round", 2)


def _use_chat(monkeypatch, chat: FakeChat) -> FakeChat:
    monkeypatch.setattr(graph_mod, "get_chat_provider", lambda: chat)
    return chat


# ---- the tools on their own -----------------------------------------------------------------
def test_tool_specs_are_json_schemas():
    specs = {s.name: s for s in CorpusTools(None, FakeEmbedder()).specs()}
    assert set(specs) == {"search_corpus", "list_documents", "get_document_pages"}
    assert "query" in specs["search_corpus"].parameters["properties"]
    assert specs["search_corpus"].parameters["properties"]["top_k"]["maximum"] == settings.tool_max_top_k
    assert "document_id" in specs["get_document_pages"].parameters["required"]
    assert all(s.description for s in specs.values())


def test_search_tool_returns_text_and_chunks():
    tools = CorpusTools(None, FakeEmbedder())
    result = tools.run("search_corpus", {"query": "termination notice", "top_k": 3})
    assert isinstance(result, ToolResult) and result.error is None
    assert len(result.chunks) == 1 and "vendor.pdf p.4" in result.text and "30 days" in result.text


def test_list_documents_and_pages():
    tools = CorpusTools(None, FakeEmbedder())
    listed = tools.run("list_documents", {"language": "es"})
    assert "politica-de-gastos.pdf" in listed.text and "vendor" not in listed.text
    pages = tools.run("get_document_pages", {"document_id": str(DOC_A), "page_from": 3, "page_to": 4})
    assert [c.page_number for c in pages.chunks] == [3, 4] and "Page 3 text" in pages.text
    missing = tools.run("get_document_pages", {"document_id": str(DOC_B), "page_from": 1})
    assert missing.chunks == [] and "No text stored" in missing.text


def test_invalid_arguments_come_back_as_errors_not_exceptions():
    tools = CorpusTools(None, FakeEmbedder())
    too_many = tools.run("search_corpus", {"query": "payment", "top_k": 500})
    assert too_many.error and "top_k" in too_many.text and too_many.chunks == []
    bad_id = tools.run("get_document_pages", {"document_id": "not-a-uuid", "page_from": 1})
    assert bad_id.error and "document_id" in bad_id.text
    unknown = tools.run("delete_everything", {})
    assert unknown.error == "unknown tool"


def test_page_range_is_capped():
    tools = CorpusTools(None, FakeEmbedder())
    result = tools.run("get_document_pages", {"document_id": str(DOC_A), "page_from": 1, "page_to": 50})
    assert len(result.chunks) == settings.tool_max_pages


# ---- the planning loop inside the graph -----------------------------------------------------
def test_planner_runs_tools_merges_results_and_dedups(monkeypatch):
    chat = _use_chat(monkeypatch, FakeChat([
        ToolTurn(tool_calls=[ToolCall("c1", "search_corpus", {"query": "termination notice", "top_k": 3}),
                             ToolCall("c2", "search_corpus", {"query": "payment terms"})]),
        ToolTurn(tool_calls=[ToolCall("c3", "search_corpus", {"query": "termination notice"})]),   # a repeat
        ToolTurn(text="That covers it."),
    ]))
    result = answer_question(None, "What is the notice period, and what are the payment terms?")
    assert len(result["retrieved"]) == 3                       # 1 + 2 unique chunks; the repeated search added nothing
    assert len(result["tool_trace"]) == 3 and result["tool_rounds"] == 2
    assert result["tool_trace"][0]["chunks"] == 1 and result["tool_trace"][2]["chunks"] == 1
    assert result["generation"].startswith("The notice period") and len(result["citations"]) == 3
    # the model saw each tool's output before its next turn
    second_call = chat.planner_calls[1]
    assert [m["role"] for m in second_call] == ["user", "assistant", "tool", "tool"]
    assert second_call[2]["tool_call_id"] == "c1" and "30 days" in second_call[2]["content"]
    assert len(chat.planner_calls) == 3


def test_round_budget_stops_an_eager_planner(monkeypatch):
    eager = [ToolTurn(tool_calls=[ToolCall(f"c{i}{j}", "search_corpus", {"query": "payment"}) for j in range(3)]) for i in range(10)]
    chat = _use_chat(monkeypatch, FakeChat(eager))
    result = answer_question(None, "payment terms?")
    assert len(chat.planner_calls) == settings.tool_max_rounds
    assert len(result["tool_trace"]) == settings.tool_max_rounds * settings.tool_max_calls_per_round   # 3 asked, 2 run per round
    assert result["generation"] and result["retrieved"]


def test_planner_answering_without_tools_falls_back_to_plain_retrieval(monkeypatch):
    chat = _use_chat(monkeypatch, FakeChat([ToolTurn(text="No search needed.")]))
    result = answer_question(None, "termination?")
    assert result["tool_trace"] == [] and len(result["retrieved"]) == 3        # the single-shot retriever ran
    assert len(chat.planner_calls) == 1 and result["generation"]


def test_planner_failure_never_blocks_the_answer(monkeypatch):
    _use_chat(monkeypatch, FakeChat(fail_planner=True))
    result = answer_question(None, "termination?")
    assert result["tool_trace"] == [] and result["retrieved"] and result["generation"]


def test_tool_calling_can_be_switched_off(monkeypatch):
    monkeypatch.setattr(settings, "enable_tool_calling", False)
    chat = _use_chat(monkeypatch, FakeChat([ToolTurn(tool_calls=[ToolCall("c1", "search_corpus", {"query": "payment"})])]))
    result = answer_question(None, "payment terms?")
    assert chat.planner_calls == [] and result.get("tool_trace", []) == [] and result["generation"]


def test_caller_scope_is_applied_to_tool_searches(monkeypatch):
    _use_chat(monkeypatch, FakeChat([ToolTurn(tool_calls=[ToolCall("c1", "search_corpus", {"query": "payment"})]), ToolTurn(text="done")]))
    result = answer_question(None, "payment terms?", document_ids=[DOC_B])
    assert result["tool_trace"][0]["arguments"]["document_ids"] == [str(DOC_B)]
    assert [c.document_id for c in result["retrieved"]] == [DOC_B]


def test_tool_errors_are_handed_back_to_the_model(monkeypatch):
    chat = _use_chat(monkeypatch, FakeChat([
        ToolTurn(tool_calls=[ToolCall("c1", "search_corpus", {"query": "payment", "top_k": 999})]),
        ToolTurn(tool_calls=[ToolCall("c2", "search_corpus", {"query": "payment", "top_k": 5})]),
        ToolTurn(text="done"),
    ]))
    result = answer_question(None, "payment terms?")
    assert result["tool_trace"][0]["error"] and result["tool_trace"][1]["error"] is None
    assert chat.planner_calls[1][-1]["content"].startswith("error: invalid arguments")
    assert len(result["retrieved"]) == 2
