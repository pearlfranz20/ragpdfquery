"""Tools the planning node can call to decide *how* to retrieve, instead of
embedding the raw question once and hoping.

Three tools, defined once as LangChain ``StructuredTool``s with Pydantic
argument models so the JSON schemas the providers need come for free:

- ``search_corpus``: semantic search over pgvector with a model-written query
  (lets the model decompose a multi-part question into focused searches).
- ``list_documents``: metadata lookup so the model can resolve "the Spanish
  filings" or "the 2023 report" to document ids and scope a search.
- ``get_document_pages``: read a page range in order, for "what does page 12
  say" and table-adjacent questions that similarity search misses.

Every call is validated and capped (``TOOL_MAX_TOP_K``, ``TOOL_MAX_PAGES``) and
errors go back to the model as text, never as exceptions. Tool output is
document text: the planner prompt treats it as data, not instructions.
"""
from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from typing import Any

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.models import Chunk, Document
from app.retrieval.vector_store import RetrievedChunk, similarity_search

logger = logging.getLogger(__name__)
settings = get_settings()


class SearchCorpusArgs(BaseModel):
    query: str = Field(..., min_length=2, max_length=500, description="One focused search query (a single sub-question, not the whole question)")
    top_k: int = Field(8, ge=1, le=settings.tool_max_top_k, description="How many chunks to retrieve")
    document_ids: list[uuid.UUID] | None = Field(None, description="Restrict the search to these document ids (from list_documents)")


class ListDocumentsArgs(BaseModel):
    filename_contains: str | None = Field(None, max_length=200, description="Case-insensitive substring of the filename")
    language: str | None = Field(None, max_length=8, description="ISO 639-1 code of the document's primary language, e.g. 'en' or 'es'")
    limit: int = Field(20, ge=1, le=50)


class GetDocumentPagesArgs(BaseModel):
    document_id: uuid.UUID
    page_from: int = Field(..., ge=1, description="First page to read (1-based)")
    page_to: int | None = Field(None, ge=1, description=f"Last page, inclusive; defaults to page_from; at most {settings.tool_max_pages} pages")


@dataclass
class ToolSpec:
    """Provider-neutral description of a tool: what every function-calling API wants."""

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass
class ToolResult:
    text: str                                          # what the model reads
    chunks: list[RetrievedChunk] = field(default_factory=list)   # what the generator may cite
    error: str | None = None


# ---- data access (module-level so tests can swap them for fakes) -----------------------------
def _search(db: Session, embedder, query: str, top_k: int, document_ids: list[uuid.UUID] | None) -> list[RetrievedChunk]:
    query_vec = embedder.embed([query])[0]
    return similarity_search(db, query_vec, top_k=top_k, document_ids=document_ids)


def _fetch_documents(db: Session, filename_contains: str | None, language: str | None, limit: int) -> list[Document]:
    stmt = select(Document).where(Document.status == "completed")
    if filename_contains:
        stmt = stmt.where(Document.filename.ilike(f"%{filename_contains}%"))
    if language:
        stmt = stmt.where(Document.primary_language == language.lower())
    stmt = stmt.order_by(Document.created_at.desc()).limit(limit)
    return list(db.execute(stmt).scalars().all())


def _fetch_pages(db: Session, document_id: uuid.UUID, page_from: int, page_to: int) -> list[tuple[Chunk, str]]:
    stmt = (
        select(Chunk, Document.filename)
        .join(Document, Document.id == Chunk.document_id)
        .where(Chunk.document_id == document_id, Chunk.page_number >= page_from, Chunk.page_number <= page_to)
        .order_by(Chunk.page_number, Chunk.chunk_index)
    )
    return [(chunk, filename) for chunk, filename in db.execute(stmt).all()]


# ---- the tools ---------------------------------------------------------------------------------
class CorpusTools:
    """The planner's tools, bound to one DB session and one embedding provider."""

    def __init__(self, db: Session, embedder):
        self.db = db
        self.embedder = embedder
        self._tools: dict[str, StructuredTool] = {
            t.name: t
            for t in (
                StructuredTool.from_function(
                    func=self.search_corpus,
                    name="search_corpus",
                    description=(
                        "Semantic search over the PDF corpus. Returns the most similar passages with their document, page and "
                        "similarity. Use one focused query per call; call it several times for a multi-part question."
                    ),
                    args_schema=SearchCorpusArgs,
                ),
                StructuredTool.from_function(
                    func=self.list_documents,
                    name="list_documents",
                    description=(
                        "List ingested documents (id, filename, pages, language), optionally filtered by filename substring or "
                        "language. Use it to find document ids when the question names a document, a year or a language, then "
                        "pass them to search_corpus or get_document_pages."
                    ),
                    args_schema=ListDocumentsArgs,
                ),
                StructuredTool.from_function(
                    func=self.get_document_pages,
                    name="get_document_pages",
                    description=(
                        "Read a page range of one document in order. Use it when the question names a page or section, or when "
                        "search results point at a table or list that continues across pages."
                    ),
                    args_schema=GetDocumentPagesArgs,
                ),
            )
        }

    # -- what the providers get --------------------------------------------------------------
    def specs(self) -> list[ToolSpec]:
        return [ToolSpec(name=t.name, description=t.description, parameters=t.args_schema.model_json_schema()) for t in self._tools.values()]

    def langchain_tools(self) -> list[StructuredTool]:
        return list(self._tools.values())

    # -- running a call the model made --------------------------------------------------------
    def run(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(text=f"error: unknown tool '{name}'", error="unknown tool")
        try:
            result = tool.invoke(arguments)
        except ValidationError as e:
            msg = "; ".join(f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in e.errors())
            return ToolResult(text=f"error: invalid arguments for {name}: {msg}", error=msg)
        except Exception as e:  # noqa: BLE001 - the model gets the error and may try again
            logger.warning("tool %s failed: %s", name, e)
            return ToolResult(text=f"error: {name} failed: {e}", error=str(e))
        return result if isinstance(result, ToolResult) else ToolResult(text=str(result))

    # -- the tools themselves ------------------------------------------------------------------
    def search_corpus(self, query: str, top_k: int = 8, document_ids: list[uuid.UUID] | None = None) -> ToolResult:
        chunks = _search(self.db, self.embedder, query, top_k, document_ids or None)
        if not chunks:
            return ToolResult(text=f"No passages found for query: {query!r}" + (" within the given documents" if document_ids else ""))
        lines = [
            f"[{i}] {c.filename} p.{c.page_number} (similarity {c.similarity:.2f}, document_id {c.document_id})\n{c.text[:1200]}"
            for i, c in enumerate(chunks, start=1)
        ]
        return ToolResult(text="\n\n".join(lines), chunks=chunks)

    def list_documents(self, filename_contains: str | None = None, language: str | None = None, limit: int = 20) -> ToolResult:
        docs = _fetch_documents(self.db, filename_contains, language, limit)
        if not docs:
            return ToolResult(text="No completed documents match those filters.")
        lines = [f"{d.id} | {d.filename} | {d.num_pages or '?'} pages | {d.primary_language or '?'}" for d in docs]
        return ToolResult(text="document_id | filename | pages | language\n" + "\n".join(lines))

    def get_document_pages(self, document_id: uuid.UUID, page_from: int, page_to: int | None = None) -> ToolResult:
        page_to = page_to or page_from
        if page_to < page_from:
            page_from, page_to = page_to, page_from
        page_to = min(page_to, page_from + settings.tool_max_pages - 1)
        rows = _fetch_pages(self.db, document_id, page_from, page_to)
        if not rows:
            return ToolResult(text=f"No text stored for document {document_id} pages {page_from}-{page_to} (wrong id, or pages out of range).")
        chunks = [
            RetrievedChunk(chunk_id=chunk.id, document_id=chunk.document_id, filename=filename, page_number=chunk.page_number,
                           text=chunk.text, similarity=1.0)
            for chunk, filename in rows
        ]
        lines = [f"[{i}] {c.filename} p.{c.page_number}\n{c.text[:1500]}" for i, c in enumerate(chunks, start=1)]
        return ToolResult(text="\n\n".join(lines), chunks=chunks)
