from __future__ import annotations

import logging
import uuid
from typing import Any, TypedDict

from langdetect import LangDetectException, detect
from langgraph.graph import END, StateGraph
from sqlalchemy.orm import Session

from app.agent.llm import ToolCall, get_chat_provider
from app.agent.prompts import (
    GENERATE_SYSTEM_PROMPT,
    GENERATE_USER_TEMPLATE,
    GRADE_SYSTEM_PROMPT,
    GRADE_USER_TEMPLATE,
    PLAN_SYSTEM_PROMPT,
    PLAN_USER_TEMPLATE,
    STRICT_RETRY_SYSTEM_SUFFIX,
    format_excerpts,
)
from app.agent.tools import CorpusTools
from app.config import get_settings
from app.ingestion.embeddings import get_embedding_provider
from app.retrieval.vector_store import RetrievedChunk, similarity_search

logger = logging.getLogger(__name__)
settings = get_settings()

_LANG_NAMES = {
    "en": "English", "es": "Spanish", "fr": "French", "de": "German",
    "it": "Italian", "pt": "Portuguese", "nl": "Dutch", "zh-cn": "Chinese",
    "ja": "Japanese", "ko": "Korean", "ar": "Arabic", "hi": "Hindi", "ru": "Russian",
}


class RagState(TypedDict, total=False):
    question: str
    language: str
    top_k: int
    document_ids: list[uuid.UUID] | None
    # planning loop (tool calling)
    messages: list[dict[str, Any]]          # provider-neutral history: user / assistant(+tool_calls) / tool
    pending_tool_calls: list[ToolCall]
    tool_rounds: int
    tool_trace: list[dict[str, Any]]        # one entry per tool call made, logged with the query
    # retrieval -> answer
    retrieved: list[RetrievedChunk]
    graded: list[RetrievedChunk]
    generation: str
    faithfulness_score: float | None
    retry_count: int
    retried: bool
    citations: list[dict[str, Any]]


def _lang_name(code: str) -> str:
    return _LANG_NAMES.get(code.lower(), code)


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, uuid.UUID):
        return str(value)
    return value


def build_graph(db: Session):
    chat = get_chat_provider()
    embedder = get_embedding_provider()
    tools = CorpusTools(db, embedder)

    def detect_language_node(state: RagState) -> RagState:
        try:
            code = state.get("language") or detect(state["question"])
        except LangDetectException:
            code = "en"
        return {"language": code}

    # ---- planning: the model decides how to retrieve, through tools ------------------------
    def plan_node(state: RagState) -> RagState:
        """One assistant turn with the tools offered. Tool calls go to tools_node; a turn without
        tool calls ends the planning loop. Any failure here falls back to plain retrieval."""
        messages = list(state.get("messages") or [])
        if not messages:
            scope = ""
            if state.get("document_ids"):
                scope = " Only these document ids are in scope: " + ", ".join(str(d) for d in state["document_ids"]) + "."
            messages.append({"role": "user", "content": PLAN_USER_TEMPLATE.format(
                question=state["question"], language=_lang_name(state.get("language", "en")), scope=scope)})
        try:
            turn = chat.complete_with_tools(PLAN_SYSTEM_PROMPT, messages, tools.specs(), max_tokens=600, temperature=0.0)
        except Exception as e:  # noqa: BLE001 - never let planning take the whole query down
            logger.warning("Planner call failed (%s); falling back to plain retrieval", e)
            return {"messages": messages, "pending_tool_calls": []}
        calls = list(turn.tool_calls)[: settings.tool_max_calls_per_round]
        messages.append({"role": "assistant", "content": turn.text, "tool_calls": calls})
        return {"messages": messages, "pending_tool_calls": calls}

    def tools_node(state: RagState) -> RagState:
        """Run the calls the planner made; merge any passages they return into `retrieved` (deduplicated), hand
        the results back to the model, and keep a trace for the query log."""
        messages = list(state.get("messages") or [])
        retrieved = list(state.get("retrieved") or [])
        seen = {c.chunk_id for c in retrieved}
        trace = list(state.get("tool_trace") or [])
        round_no = state.get("tool_rounds", 0) + 1
        for call in state.get("pending_tool_calls") or []:
            args = dict(call.arguments)
            if state.get("document_ids") and call.name == "search_corpus" and not args.get("document_ids"):
                args["document_ids"] = state["document_ids"]      # the API caller's scope always applies
            result = tools.run(call.name, args)
            for c in result.chunks:
                if c.chunk_id not in seen:
                    seen.add(c.chunk_id)
                    retrieved.append(c)
            messages.append({"role": "tool", "tool_call_id": call.id, "name": call.name, "content": result.text})
            trace.append({"round": round_no, "tool": call.name, "arguments": _jsonable(args),
                          "chunks": len(result.chunks), "error": result.error})
            logger.info("tool %s(%s) -> %d chunks%s", call.name, _jsonable(call.arguments), len(result.chunks),
                        f" (error: {result.error})" if result.error else "")
        return {"messages": messages, "retrieved": retrieved, "tool_trace": trace, "tool_rounds": round_no, "pending_tool_calls": []}

    def after_plan(state: RagState) -> str:
        if state.get("pending_tool_calls") and state.get("tool_rounds", 0) < settings.tool_max_rounds:
            return "tools"
        return "grade" if state.get("retrieved") else "retrieve"

    def after_tools(state: RagState) -> str:
        if state.get("tool_rounds", 0) < settings.tool_max_rounds:
            return "plan"
        return "grade" if state.get("retrieved") else "retrieve"

    # ---- retrieval -> grade -> generate -> check -> cite (unchanged) -----------------------
    def retrieve_node(state: RagState) -> RagState:
        query_vec = embedder.embed([state["question"]])[0]
        retrieved = similarity_search(
            db,
            query_vec,
            top_k=state.get("top_k") or settings.retrieval_top_k,
            document_ids=state.get("document_ids"),
        )
        return {"retrieved": retrieved}

    def grade_node(state: RagState) -> RagState:
        """Lightweight relevance filter: drop chunks the LLM judges irrelevant.
        Runs only if we have more than a couple of candidates — skips the cost
        when there's little to filter."""
        retrieved = state["retrieved"]
        if len(retrieved) <= 2:
            return {"graded": retrieved}

        graded: list[RetrievedChunk] = []
        for chunk in retrieved:
            verdict = chat.complete(
                GRADE_SYSTEM_PROMPT,
                GRADE_USER_TEMPLATE.format(question=state["question"], passage=chunk.text[:1500]),
                max_tokens=5,
                temperature=0.0,
            )
            if verdict.strip().lower().startswith("y"):
                graded.append(chunk)

        # Never fall through to zero context if grading was overly strict —
        # better to answer with the top similarity hits than to refuse.
        return {"graded": graded or retrieved[:3]}

    def generate_node(state: RagState) -> RagState:
        chunks = state.get("graded") or state.get("retrieved") or []
        if not chunks:
            return {
                "generation": "I couldn't find any relevant information in the document corpus to answer this question.",
                "faithfulness_score": None,
            }

        excerpts = format_excerpts(chunks)
        system = GENERATE_SYSTEM_PROMPT.format(language=_lang_name(state["language"]))
        if state.get("retry_count", 0) > 0:
            system += STRICT_RETRY_SYSTEM_SUFFIX

        answer = chat.complete(
            system,
            GENERATE_USER_TEMPLATE.format(question=state["question"], excerpts=excerpts),
            max_tokens=1024,
            temperature=0.1,
        )
        return {"generation": answer}

    def faithfulness_node(state: RagState) -> RagState:
        if not settings.enable_inline_faithfulness_check:
            return {"faithfulness_score": None}

        chunks = state.get("graded") or state.get("retrieved") or []
        if not chunks or not state.get("generation"):
            return {"faithfulness_score": None}

        try:
            from deepeval.metrics import FaithfulnessMetric
            from deepeval.test_case import LLMTestCase

            metric = FaithfulnessMetric(threshold=settings.faithfulness_threshold, model=settings.deepeval_model, include_reason=False)
            test_case = LLMTestCase(
                input=state["question"],
                actual_output=state["generation"],
                retrieval_context=[c.text for c in chunks],
            )
            metric.measure(test_case)
            return {"faithfulness_score": float(metric.score)}
        except Exception as e:  # noqa: BLE001
            logger.warning("Inline faithfulness check failed (%s); skipping", e)
            return {"faithfulness_score": None}

    def should_retry(state: RagState) -> str:
        score = state.get("faithfulness_score")
        retry_count = state.get("retry_count", 0)
        if score is not None and score < settings.faithfulness_threshold and retry_count < 1:
            return "retry"
        return "finish"

    def bump_retry_node(state: RagState) -> RagState:
        return {"retry_count": state.get("retry_count", 0) + 1, "retried": True}

    def format_citations_node(state: RagState) -> RagState:
        chunks = state.get("graded") or state.get("retrieved") or []
        citations = [
            {
                "document_id": str(c.document_id),
                "filename": c.filename,
                "page_number": c.page_number,
                "chunk_id": str(c.chunk_id),
                "snippet": c.text[:300],
            }
            for c in chunks
        ]
        return {"citations": citations, "retried": state.get("retried", False)}

    graph = StateGraph(RagState)
    graph.add_node("detect_language", detect_language_node)
    graph.add_node("plan", plan_node)
    graph.add_node("tools", tools_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("grade", grade_node)
    graph.add_node("generate", generate_node)
    graph.add_node("check_faithfulness", faithfulness_node)
    graph.add_node("bump_retry", bump_retry_node)
    graph.add_node("format_citations", format_citations_node)

    graph.set_entry_point("detect_language")
    graph.add_conditional_edges(
        "detect_language",
        lambda _state: "plan" if settings.enable_tool_calling else "retrieve",
        {"plan": "plan", "retrieve": "retrieve"},
    )
    graph.add_conditional_edges("plan", after_plan, {"tools": "tools", "grade": "grade", "retrieve": "retrieve"})
    graph.add_conditional_edges("tools", after_tools, {"plan": "plan", "grade": "grade", "retrieve": "retrieve"})
    graph.add_edge("retrieve", "grade")
    graph.add_edge("grade", "generate")
    graph.add_edge("generate", "check_faithfulness")
    graph.add_conditional_edges(
        "check_faithfulness", should_retry, {"retry": "bump_retry", "finish": "format_citations"}
    )
    graph.add_edge("bump_retry", "generate")
    graph.add_edge("format_citations", END)

    return graph.compile()


def answer_question(
    db: Session,
    question: str,
    top_k: int | None = None,
    document_ids: list[uuid.UUID] | None = None,
    language_override: str | None = None,
) -> RagState:
    app = build_graph(db)
    initial: RagState = {
        "question": question,
        "top_k": top_k or settings.retrieval_top_k,
        "document_ids": document_ids,
        "retry_count": 0,
        "retried": False,
        "tool_rounds": 0,
        "tool_trace": [],
    }
    if language_override:
        initial["language"] = language_override
    return app.invoke(initial)
