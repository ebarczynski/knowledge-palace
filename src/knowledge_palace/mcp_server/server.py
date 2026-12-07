"""MCP (Model Context Protocol) server exposing the knowledge base to agents.

Transport is stdio: JSON-RPC goes over stdout, so everything meant for human
eyes (status lines, tracebacks) must go to stderr. The tools share one
``SearchEngine`` with the REST and GraphQL API.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
from typing import Any

from mcp.server import Server
from mcp.server.lowlevel import NotificationOptions
from mcp.server.models import InitializationOptions
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool

from .. import __version__
from ..config import Config
from ..db import close_db, create_tables, init_db
from ..search.engine import (
    MAX_QUERY_CHARS,
    MAX_SIMILAR_CHARS,
    InvalidQueryError,
    PassageWindow,
    SearchEngine,
    SearchResults,
)

logger = logging.getLogger(__name__)

#: Characters of each chunk that ``search``/``similar`` return unless told otherwise.
#: 0 returns whole chunks (~512 tokens / ~2,200 chars median); clipping to 500
#: chars hid 82% of retrieved answers in passage-level evaluation.
DEFAULT_MAX_CHARS = 0
#: Upper bound for the ``max_chars`` argument.
MAX_OUTPUT_CHARS = 20_000
#: Maximum neighboring chunks fetched on each side by ``read_passage``.
MAX_PASSAGE_WINDOW = 5

# What ``score`` means per mode; it is not comparable across modes.
_SCORE_LABEL = {"semantic": "cosine", "similar": "cosine", "keyword": "text rank", "hybrid": "rrf"}

_OBJECT = "object"
_WORD_RE = re.compile(r"[a-z0-9][a-z0-9'\u2019\-]+")
_CLIP_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "into", "about", "what", "when",
    "where", "which", "how", "does", "have", "been", "were", "will", "would", "could", "should",
    "your", "their", "there", "these", "those", "between", "within", "without", "using",
})


def _int(description: str, minimum: int, maximum: int) -> dict[str, Any]:
    return {"type": "integer", "description": description, "minimum": minimum, "maximum": maximum}


def _text(description: str, max_length: int, minimum: int = 1) -> dict[str, Any]:
    return {"type": "string", "description": description, "minLength": minimum, "maxLength": max_length}


def _enum(description: str, values: list[str]) -> dict[str, Any]:
    return {"type": "string", "enum": values, "description": description}


_AUTHOR = _text("Filter by author name (case-insensitive substring)", MAX_QUERY_CHARS)
_SOURCE = _enum("Filter by source type", ["calibre", "file"])
_TRUNCATION = ("Max characters of each hit's text to return (default 0 = whole chunk). "
               "Pass a positive number to show a query-centered excerpt.")
_IDS_NOTE = ("Each hit comes with its chunk id and document id and a provenance line "
             "(format, chunk index, file name). Use read_passage to inspect neighboring chunks.")

CONTEXT_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": _OBJECT,
    "properties": {
        "query": {"type": "string"},
        "total": {"type": "integer"},
        "mode": {"type": "string", "enum": ["context"]},
        "results": {
            "type": "array",
            "items": {
                "type": _OBJECT,
                "properties": {
                    "text": {"type": "string"},
                    "title": {"type": "string"},
                    "author": {"type": "string"},
                    "source": {"type": "string"},
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "score": {"type": "number"},
                    "provenance": {"type": _OBJECT},
                },
                "required": ["text", "title", "source", "score"],
            },
        },
    },
    "required": ["query", "total", "mode", "results"],
}

# Tool definitions. Every schema is closed (additionalProperties: false) and
# bounded, so out-of-range limits and misspelled arguments are rejected before
# any code runs.
TOOLS = [
    Tool(
        name="search",
        description=(
            "Search the Knowledge Palace - your personal knowledge base of books, articles, "
            "and notes. Supports semantic, keyword, and hybrid search (default: hybrid). "
            "Returns readable text with whole passages by default, one block per hit with "
            "its score, ids, and provenance. "
            + _IDS_NOTE
        ),
        inputSchema={
            "type": _OBJECT,
            "properties": {
                "query": _text("Search query text", MAX_QUERY_CHARS),
                "mode": _enum("Search mode (default: hybrid)", ["semantic", "keyword", "hybrid"]),
                "limit": _int("Max results (default: 10)", 1, 100),
                "source": _SOURCE,
                "author": _AUTHOR,
                "max_chars": _int(_TRUNCATION, 0, MAX_OUTPUT_CHARS),
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    ),
    Tool(
        name="similar",
        description=(
            "Find content in Knowledge Palace that is semantically similar to the given "
            "text. Useful for finding related passages or checking if a problem was already "
            "solved. " + _IDS_NOTE
        ),
        inputSchema={
            "type": _OBJECT,
            "properties": {
                "text": _text("Text to find similar content for", MAX_SIMILAR_CHARS),
                "threshold": {"type": "number", "description": "Minimum cosine similarity, 0-1 (default: 0.7)",
                              "minimum": 0, "maximum": 1},
                "limit": _int("Max results (default: 5)", 1, 50),
                "max_chars": _int(_TRUNCATION, 0, MAX_OUTPUT_CHARS),
            },
            "required": ["text"],
            "additionalProperties": False,
        },
    ),
    Tool(
        name="ask",
        description=(
            "Retrieve passages from your personal knowledge base that help answer a "
            "question (hybrid search). No answer is generated: you read the passages."
        ),
        inputSchema={
            "type": _OBJECT,
            "properties": {
                "question": _text("The question to find passages for", MAX_QUERY_CHARS),
                "limit": _int("Max passages (default: 5)", 1, 50),
            },
            "required": ["question"],
            "additionalProperties": False,
        },
    ),
    Tool(
        name="context",
        description=(
            "Gather broad, de-duplicated context for a task in one call. Expands the "
            "query into synonym/paraphrase variants, runs each across keyword + "
            "semantic + hybrid search, and fuses results via Reciprocal Rank Fusion. "
            "Returns structured JSON: {query, total, mode, results: [{text, title, source, "
            "score, author?, tags?, provenance?}...]} — built for programmatic grounding "
            "(decision engines, RAG pipelines), not for prose answers."
        ),
        inputSchema={
            "type": _OBJECT,
            "properties": {
                "query": _text("The task or topic to gather context for", MAX_QUERY_CHARS),
                "limit": _int("Max fused results (default: 10)", 1, 50),
                "max_variants": _int("Cap on query variants including the original, to bound "
                                     "retrieval cost (default: 6)", 1, 12),
                "source": _SOURCE,
                "author": _AUTHOR,
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        outputSchema=CONTEXT_OUTPUT_SCHEMA,
    ),
    Tool(
        name="read_passage",
        description=(
            "Read a chunk and its immediate neighboring chunks from a document "
            "(chunk_index - window through chunk_index + window). Use after search/ask "
            "when you need surrounding paragraphs, code examples, or caveats before "
            "relying on a passage."
        ),
        inputSchema={
            "type": _OBJECT,
            "properties": {
                "document_id": _text("Document UUID returned by search/similar/context", 64),
                "chunk_index": _int("0-based chunk index from the hit's provenance", 0, 1_000_000),
                "window": _int(
                    "Neighboring chunks to include on each side (default: 1, max: 5)", 0, MAX_PASSAGE_WINDOW
                ),
            },
            "required": ["document_id", "chunk_index"],
            "additionalProperties": False,
        },
    ),
]


def format_results(results: SearchResults, max_chars: int = DEFAULT_MAX_CHARS) -> str:
    """Format search results as readable text, with ids and provenance per hit."""
    if not results.results:
        return "No results found."

    label = _SCORE_LABEL.get(results.mode, "score")
    lines = [f"Found {results.total} results ({results.mode} search, {label} score):\n"]
    for i, r in enumerate(results.results, 1):
        lines.append(f"--- Result {i} ({label}: {r.score:.3f}) ---")
        lines.append(f"Chunk: {r.chunk_id}")
        lines.append(f"Document: {r.document_id}")
        lines.append(f"Title: {r.title}")
        if r.author:
            lines.append(f"Author: {r.author}")
        lines.append(f"Source: {r.source}")
        if r.tags:
            lines.append(f"Tags: {', '.join(r.tags)}")
        if r.provenance:
            lines.append(f"Provenance: {_provenance(r.provenance)}")
        lines.append(f"\n{_clip(r.content, max_chars, query=results.query)}\n")
    return "\n".join(lines)


def format_passage_window(window: PassageWindow | None) -> str:
    """Format contiguous document chunks returned by ``read_passage``."""
    if window is None or not window.chunks:
        return "Passage not found for the given document_id and chunk_index."

    start_idx = window.chunks[0].chunk_index
    end_idx = window.chunks[-1].chunk_index
    header = [
        f"Title: {window.title}",
        f"Document: {window.document_id}",
    ]
    if window.author:
        header.append(f"Author: {window.author}")
    header.append(f"Source: {window.source}")
    if window.file_path:
        header.append(f"File: {window.file_path.rsplit('/', 1)[-1]}")
    header.append(f"Chunks: {start_idx}..{end_idx} (target: {window.target_chunk_index})\n")

    lines = header
    for chunk in window.chunks:
        marker = " [target]" if chunk.chunk_index == window.target_chunk_index else ""
        lines.append(f"--- Chunk {chunk.chunk_index}{marker} (id: {chunk.chunk_id}) ---")
        lines.append(chunk.content)
        lines.append("")
    return "\n".join(lines)


def _provenance(prov: dict) -> str:
    parts = []
    if prov.get("format"):
        parts.append(str(prov["format"]))
    if prov.get("chunk_index") is not None:
        parts.append(f"chunk {prov['chunk_index']}")
    if prov.get("page_count") is not None:
        parts.append(f"{prov['page_count']} pages")
    if prov.get("file_path"):
        # the file name, not the full path
        parts.append(str(prov["file_path"]).rsplit("/", 1)[-1])
    if prov.get("calibre_id") is not None:
        parts.append(f"calibre {prov['calibre_id']}")
    return " · ".join(parts)


def _query_terms(text: str) -> set[str]:
    terms: set[str] = set()
    for token in _WORD_RE.findall(text.lower()):
        cleaned = token.strip("'\u2019-")
        if len(cleaned) > 2 and cleaned not in _CLIP_STOPWORDS:
            terms.add(cleaned[:-1] if len(cleaned) > 4 and cleaned.endswith("s") else cleaned)
    return terms


def _best_window_start(content: str, max_chars: int, query: str | None) -> int:
    """Pick the ``max_chars`` window with the highest query-term overlap."""
    if not query:
        return 0
    q_terms = _query_terms(query)
    if not q_terms:
        return 0

    step = max(25, min(50, max_chars // 4))
    best_start = 0
    best_score = 0
    limit = max(len(content) - max_chars, 0)
    for start in range(0, limit + 1, step):
        window_terms = _query_terms(content[start : start + max_chars])
        overlap = len(q_terms & window_terms)
        if overlap > best_score:
            best_score = overlap
            best_start = start
    if best_start == 0:
        return 0
    # Snap forward slightly to a whitespace boundary so we don't start mid-word.
    space = content.find(" ", best_start, min(best_start + 24, len(content)))
    return space + 1 if space != -1 else best_start


def _clip(content: str, max_chars: int, *, query: str | None = None) -> str:
    """Cut ``content`` to ``max_chars`` characters, centering on query terms when possible."""
    if max_chars <= 0 or len(content) <= max_chars:
        return content
    start = _best_window_start(content, max_chars, query)
    end = min(start + max_chars, len(content))
    excerpt = content[start:end]
    prefix = "[...] " if start > 0 else ""
    return (
        f"{prefix}{excerpt}\n[... truncated: showing {len(excerpt)} of {len(content)} characters. "
        "Call again with max_chars=0 for the whole chunk.]"
    )


def context_payload(results: SearchResults) -> dict[str, Any]:
    """The ``context`` tool's structured result."""
    hits = []
    for r in results.results:
        hit: dict[str, Any] = {
            "text": r.content,
            "title": r.title,
            "source": r.source,
            "score": round(r.score, 4),
        }
        if r.author:
            hit["author"] = r.author
        if r.tags:
            hit["tags"] = r.tags
        if r.provenance:
            hit["provenance"] = r.provenance
        hits.append(hit)
    return {"query": results.query, "total": results.total, "mode": results.mode, "results": hits}


def ask_text(results: SearchResults) -> str:
    """The ``ask`` tool's passages. The score is an RRF score, not a relevance."""
    if not results.results:
        return "No relevant information found in your knowledge base."
    lines = ["Based on your knowledge base, here are the most relevant passages:\n"]
    for i, r in enumerate(results.results, 1):
        lines.append(f"[{i}] From '{r.title}' by {r.author or 'Unknown'} (rrf: {r.score:.3f}):")
        lines.append(r.content)
        lines.append("")
    return "\n".join(lines)


def _first_line(error: BaseException) -> str:
    return str(error).strip().splitlines()[0] if str(error).strip() else type(error).__name__


async def call_tool(engine: SearchEngine, name: str, arguments: dict[str, Any]):
    """Run one tool. Raises ``InvalidQueryError`` for anything the tools cannot run with."""
    if name == "search":
        results = await engine.search(
            query=arguments["query"],
            mode=arguments.get("mode"),
            limit=arguments.get("limit"),
            source_filter=arguments.get("source"),
            author=arguments.get("author"),
        )
        return [TextContent(type="text", text=format_results(results, arguments.get("max_chars", DEFAULT_MAX_CHARS)))]

    if name == "similar":
        results = await engine.find_similar(
            text=arguments["text"],
            threshold=arguments.get("threshold", 0.7),
            limit=arguments.get("limit", 5),
        )
        return [TextContent(type="text", text=format_results(results, arguments.get("max_chars", DEFAULT_MAX_CHARS)))]

    if name == "ask":
        results = await engine.search(query=arguments["question"], mode="hybrid", limit=arguments.get("limit", 5))
        return [TextContent(type="text", text=ask_text(results))]

    if name == "context":
        results = await engine.retrieve_context(
            query=arguments["query"],
            limit=arguments.get("limit", 10),
            max_variants=arguments.get("max_variants", 6),
            source_filter=arguments.get("source"),
            author=arguments.get("author"),
        )
        payload = context_payload(results)
        # Both forms of the same JSON: structured for programmatic clients, text for others.
        return [TextContent(type="text", text=json.dumps(payload, ensure_ascii=False))], payload

    if name == "read_passage":
        passage = await engine.get_passage_window(
            document_id=arguments["document_id"],
            chunk_index=arguments["chunk_index"],
            window=arguments.get("window", 1),
        )
        return [TextContent(type="text", text=format_passage_window(passage))]

    raise InvalidQueryError(f"Unknown tool: {name!r}. Available: {', '.join(t.name for t in TOOLS)}")


async def _warm_up_quietly(engine: SearchEngine) -> None:
    """Preload the embedding model in the background without failing MCP startup."""
    try:
        await engine.warm_up()
    except Exception:  # noqa: BLE001 - lazy load will surface errors on actual tool use
        logger.exception("Background embedding warm-up failed; model will load on first use")


async def run_mcp_server(config: Config) -> None:
    """Run the MCP server."""
    # Each agent session spawns its own MCP process: keep the DB pool small so
    # multiple concurrent sessions do not exhaust PostgreSQL max_connections.
    await init_db(config.database.url, pool_size=2, max_overflow=3)
    await create_tables()
    engine = SearchEngine(config)
    warm_up_task = asyncio.create_task(_warm_up_quietly(engine))

    server = Server("knowledge-palace")

    @server.list_tools()
    async def list_tools() -> list[Tool]:
        return TOOLS

    @server.call_tool()
    async def handle_call(name: str, arguments: dict[str, Any]):
        try:
            return await call_tool(engine, name, arguments)
        except InvalidQueryError as e:
            # The SDK turns a raised exception into an error result carrying str(e).
            raise ValueError(str(e)) from None
        except Exception as e:
            # Keep the traceback on stderr; give the agent a one-line reason.
            logger.exception("Tool %s failed", name)
            raise RuntimeError(f"{name} failed: {type(e).__name__}: {_first_line(e)}") from e

    try:
        async with stdio_server() as (read_stream, write_stream):
            await server.run(
                read_stream,
                write_stream,
                InitializationOptions(
                    server_name="knowledge-palace",
                    server_version=__version__,
                    capabilities=server.get_capabilities(NotificationOptions(), {}),
                ),
            )
    finally:
        if not warm_up_task.done():
            warm_up_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await warm_up_task
        await close_db()


def main(config_path: str | None = None) -> None:
    """Entry point for MCP server."""
    config = Config.from_file(config_path) if config_path else Config.load()
    asyncio.run(run_mcp_server(config))


__all__ = [
    "TOOLS",
    "call_tool",
    "context_payload",
    "format_passage_window",
    "format_results",
    "main",
    "run_mcp_server",
]
