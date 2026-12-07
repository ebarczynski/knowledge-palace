"""Hybrid search engine: vector similarity + full-text search with Reciprocal Rank Fusion."""

from __future__ import annotations

import json
import logging
import math
import uuid
from dataclasses import dataclass
from typing import Any

from sqlalchemy import text as sql_text

from ..config import SEARCH_MODES, Config
from ..db import session_context
from ..embedding.service import EmbeddingService
from ..retrieval.reranker import CrossEncoderReranker

logger = logging.getLogger(__name__)

#: Largest ``limit`` any caller may ask for; keeps one request from pulling the whole index.
MAX_LIMIT = 100
#: Longest accepted search query / question.
MAX_QUERY_CHARS = 2_000
#: Longest accepted ``similar`` text. Well under the embedding model's 8192-token
#: window, so nothing is ever silently truncated by the tokenizer.
MAX_SIMILAR_CHARS = 20_000
#: Document sources a caller may filter on.
SOURCES = ("calibre", "file", "manual")
# RRF smoothing constant, the standard value from Cormack et al. (2009). Shared
# with the Python-side fusion in retrieval/fuse.py.
RRF_K = 60


class InvalidQueryError(ValueError):
    """A caller supplied something the search cannot or should not run with.

    Surfaces as HTTP 422 on REST, as a GraphQL error, and as an MCP tool error.
    """


@dataclass
class SearchResult:
    """A single search result.

    ``score`` is a ranking score whose meaning depends on the mode and is not
    comparable across modes: cosine similarity for ``semantic`` and ``similar``,
    ``ts_rank_cd`` for ``keyword``, and an RRF score for ``hybrid`` and ``context``.
    """

    chunk_id: str
    document_id: str
    content: str
    score: float
    title: str
    author: str | None
    source: str
    tags: list[str]
    highlights: list[str]
    metadata: dict
    provenance: dict | None = None  # populated from DB columns (chunk_index, file_path, ...)


def _clean_tags(tags: Any) -> list[str]:
    """Drop non-string entries (Calibre exports can contain JSON nulls in tags)."""
    return [t for t in (tags or []) if isinstance(t, str)]


def _build_provenance(row, doc_metadata: dict) -> dict:
    """Assemble a provenance dict from a result row + document metadata.

    ``row`` exposes ``chunk_index``/``file_path``/``calibre_id`` (added to each
    search SQL query); ``format``/``page_count`` live in the document metadata
    JSONB that every query already fetches. None values are omitted so callers
    get a compact, honest dict. Section headings and exact page numbers are not
    available (extraction discards them) — see README limitations.
    """
    prov = {}
    # chunk-level
    chunk_index = getattr(row, "chunk_index", None)
    if chunk_index is not None:
        prov["chunk_index"] = chunk_index
    # document-level columns
    file_path = getattr(row, "file_path", None)
    if file_path:
        prov["file_path"] = file_path
    calibre_id = getattr(row, "calibre_id", None)
    if calibre_id is not None:
        prov["calibre_id"] = calibre_id
    # document-level fields nested in metadata JSONB
    if doc_metadata:
        for key in ("format", "page_count"):
            val = doc_metadata.get(key)
            if val is not None:
                prov[key] = val
    return prov


@dataclass
class PassageChunk:
    """A single chunk returned when reading a passage window from a document."""

    chunk_id: str
    chunk_index: int
    content: str


@dataclass
class PassageWindow:
    """Contiguous chunks around a target ``chunk_index`` within one document."""

    document_id: str
    title: str
    author: str | None
    source: str
    file_path: str | None
    target_chunk_index: int
    chunks: list[PassageChunk]


@dataclass
class SearchResults:
    """Collection of search results."""

    results: list[SearchResult]
    total: int
    mode: str
    query: str


def _check_text(value: object, name: str, max_chars: int) -> str:
    if not isinstance(value, str):
        raise InvalidQueryError(f"{name} must be a string, got {type(value).__name__}")
    if not value.strip():
        raise InvalidQueryError(f"{name} must not be empty or whitespace")
    if "\x00" in value:
        raise InvalidQueryError(f"{name} must not contain NUL bytes (PostgreSQL text cannot store them)")
    if len(value) > max_chars:
        raise InvalidQueryError(f"{name} is {len(value)} characters long; the limit is {max_chars}")
    return value


def check_limit(value: object, name: str = "limit", maximum: int = MAX_LIMIT) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise InvalidQueryError(f"{name} must be an integer, got {value!r}")
    if not 1 <= value <= maximum:
        raise InvalidQueryError(f"{name} must be between 1 and {maximum}, got {value}")
    return value


def _check_tags(tags: object) -> list[str] | None:
    if tags is None:
        return None
    if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
        raise InvalidQueryError("tags must be a list of strings")
    return _check_text_list(tags, "tags") or None


def _check_text_list(values: list[str], name: str) -> list[str]:
    checked = []
    for value in values:
        if "\x00" in value:
            raise InvalidQueryError(f"{name} must not contain NUL bytes")
        if value.strip():
            checked.append(value)
    return checked


class SearchEngine:
    """Hybrid search combining vector similarity and PostgreSQL full-text search."""

    def __init__(self, config: Config):
        self.config = config
        self.search_config = config.search
        self.reranker_config = config.reranker
        self.embedding_service = EmbeddingService(config.embedding)
        self.reranker = CrossEncoderReranker(config.reranker) if config.reranker.enabled else None
        self._iterative_scan_supported = True

    @property
    def backend(self) -> str | None:
        """Embedding backend in use (``onnx``/``pytorch``/``mlx``); None until the model loads."""
        return self.embedding_service.backend

    async def warm_up(self) -> None:
        """Load the embedding model (and optional reranker) now so the first request is fast."""
        await self.embedding_service.load()
        if self.reranker is not None:
            await self.reranker.load()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def search(
        self,
        query: str,
        mode: str | None = None,
        limit: int | None = None,
        source_filter: str | None = None,
        tags: list[str] | None = None,
        author: str | None = None,
    ) -> SearchResults:
        """Search the knowledge base.

        Args:
            query: Search query text
            mode: "semantic", "keyword", or "hybrid" (default from config)
            limit: Max results, 1..100 (default from config)
            source_filter: Filter by source ("calibre", "file", "manual")
            tags: Filter by tags (any of them)
            author: Filter by author (case-insensitive substring)

        Raises:
            InvalidQueryError: on any argument the search cannot run with.
        """
        query = _check_text(query, "query", MAX_QUERY_CHARS)
        mode = self.search_config.default_mode if mode is None else mode
        if mode not in SEARCH_MODES:
            raise InvalidQueryError(f"unknown search mode {mode!r}; choose from {', '.join(SEARCH_MODES)}")
        limit = check_limit(self.search_config.default_limit if limit is None else limit)
        source_filter = check_source(source_filter)
        tags = _check_tags(tags)
        author = check_optional_text(author, "author")

        if mode == "semantic":
            return await self._semantic_search(query, limit, source_filter, tags, author)
        if mode == "keyword":
            return await self._keyword_search(query, limit, source_filter, tags, author)
        if self.reranker is not None:
            stage1_limit = min(max(self.reranker_config.candidates, limit), MAX_LIMIT)
            stage1 = await self._hybrid_search(
                query,
                stage1_limit,
                source_filter,
                tags,
                author,
                min_similarity_override=self.reranker_config.stage1_min_similarity,
            )
            reranked = await self.reranker.rerank(query, stage1.results, limit=limit)
            return SearchResults(results=reranked, total=len(reranked), mode="hybrid", query=query)
        return await self._hybrid_search(query, limit, source_filter, tags, author)

    async def retrieve_context(
        self,
        query: str,
        limit: int | None = None,
        max_variants: int | None = None,
        source_filter: str | None = None,
        author: str | None = None,
    ) -> SearchResults:
        """Multi-query retrieval for agent context gathering.

        Generates textual variants of ``query`` (rule-based synonym expansion,
        see :mod:`knowledge_palace.retrieval.expand`), runs each variant in all
        three search modes (keyword / semantic / hybrid), and fuses the ranked
        lists with Reciprocal Rank Fusion, de-duplicating by chunk id.

        This lets an agent harness gather broad, de-duplicated, ranked context
        in a single call instead of orchestrating many searches. The original
        (user) query is weighted higher than auto-expanded variants.

        Args:
            query: the task or question to gather context for.
            limit: number of fused results to return, 1..100.
            max_variants: cap on textual variants including the original, 1..12
                (bounds retrieval cost). Default 6.
            source_filter / author: passed through to each search.

        Raises:
            InvalidQueryError: on any argument the retrieval cannot run with.
        """
        from ..retrieval import expand_queries, fuse

        query = _check_text(query, "query", MAX_QUERY_CHARS)
        limit = check_limit(self.search_config.default_limit if limit is None else limit)
        max_variants = check_limit(6 if max_variants is None else max_variants, "max_variants", maximum=12)
        source_filter = check_source(source_filter)
        author = check_optional_text(author, "author")

        variants = expand_queries(query, max_variants=max_variants)

        # fetch more per sub-search than `limit` so fusion has depth to work with
        per_search = min(max(limit * 3, 20), MAX_LIMIT)
        ranked_lists: list[list[SearchResult]] = []
        weights: list[float] = []
        original_query_emb: list[float] | None = None
        original_kw_ids: set[str] = set()

        w_vec = self.search_config.hybrid_weight_vector
        w_fts = self.search_config.hybrid_weight_fts
        w_sum = w_vec + w_fts
        vec_share = (w_vec / w_sum) if w_sum > 0 else 0.7
        fts_share = (w_fts / w_sum) if w_sum > 0 else 0.3

        for i, variant in enumerate(variants):
            # original query weighted 2x; expansions weighted 1x.
            # Run semantic + keyword once per variant (instead of also running
            # hybrid, which double-embeds every variant and triple-counts hits),
            # using the same vector/FTS balance as hybrid search.
            weight = 2.0 if i == 0 else 1.0
            variant_emb = await self.embedding_service.embed_query(variant)
            if i == 0:
                original_query_emb = variant_emb

            stage1_floor = self.reranker_config.stage1_min_similarity if self.reranker is not None else None
            sem = await self._semantic_search(
                variant,
                per_search,
                source_filter,
                tags=None,
                author=author,
                query_embedding=variant_emb,
                min_similarity_override=stage1_floor,
            )
            if sem.results:
                ranked_lists.append(sem.results)
                weights.append(weight * vec_share)

            kw = await self._keyword_search(variant, per_search, source_filter, tags=None, author=author)
            if kw.results:
                ranked_lists.append(kw.results)
                weights.append(weight * fts_share)
                if i == 0:
                    original_kw_ids.update(r.chunk_id for r in kw.results)

        if not ranked_lists:
            return SearchResults(results=[], total=0, mode="context", query=query)

        fused = fuse(ranked_lists, weights=weights)

        if self.reranker is not None:
            pool_size = min(max(self.reranker_config.candidates, limit), MAX_LIMIT)
            # Still drop NULL-embedding chunks before reranking to match index invariants.
            candidates = await self._drop_null_embeddings(fused[:pool_size])
            reranked = await self.reranker.rerank(query, candidates, limit=limit)
            return SearchResults(results=reranked, total=len(reranked), mode="context", query=query)

        # Post-fusion quality gate applied *before* slicing to `limit` so
        # filtered-out hits can be backfilled from lower ranks.
        # Keyword-only hits for the original query (strict AND literal match)
        # use a slightly relaxed semantic sanity floor so exact technical
        # lookups are preserved while unrelated 1-word matches and NULL
        # embeddings are still dropped.
        if self.search_config.min_similarity > 0:
            fused = await self._gate_by_similarity(
                query,
                fused[: max(limit * 3, 30)],
                query_embedding=original_query_emb,
                keyword_hit_ids=original_kw_ids,
            )

        fused = fused[:limit]
        return SearchResults(results=fused, total=len(fused), mode="context", query=query)

    async def find_similar(
        self,
        text: str,
        threshold: float | None = None,
        limit: int | None = None,
    ) -> SearchResults:
        """Find chunks similar to the given text (vector-only search).

        Raises:
            InvalidQueryError: on any argument the search cannot run with.
        """
        text = _check_text(text, "text", MAX_SIMILAR_CHARS)
        threshold = 0.7 if threshold is None else threshold
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold):
            raise InvalidQueryError(f"threshold must be a number, got {threshold!r}")
        if not 0.0 <= threshold <= 1.0:
            raise InvalidQueryError(f"threshold must be between 0 and 1, got {threshold}")
        limit = check_limit(5 if limit is None else limit, maximum=50)
        query_embedding = await self.embedding_service.embed_query(text)

        async with session_context() as session:
            await self._configure_hnsw(session, has_filters=False)
            rows = (await session.execute(
                sql_text("""
                    SELECT
                        c.id AS chunk_id,
                        c.document_id,
                        c.content,
                        c.chunk_index,
                        d.title,
                        d.author,
                        d.source,
                        d.tags,
                        d.metadata,
                        d.file_path,
                        d.calibre_id,
                        1 - (c.embedding <=> :embedding) AS similarity
                    FROM chunks c
                    JOIN documents d ON c.document_id = d.id
                    WHERE c.embedding IS NOT NULL
                      AND 1 - (c.embedding <=> :embedding) > :threshold
                    ORDER BY c.embedding <=> :embedding
                    LIMIT :limit
                """),
                {"embedding": str(query_embedding), "threshold": float(threshold), "limit": limit},
            )).fetchall()
            return self._results(rows, "similar", text, score_attr="similarity")

    async def get_passage_window(
        self,
        document_id: str,
        chunk_index: int,
        window: int = 1,
    ) -> PassageWindow | None:
        """Fetch contiguous chunks ``[chunk_index - window .. chunk_index + window]``.

        Lets agents inspect the surrounding text of a search hit without
        fetching the entire book. Returns ``None`` if the document does not
        exist or has no chunks in that range.
        """
        if not isinstance(document_id, str) or not document_id.strip():
            raise InvalidQueryError("document_id must be a non-empty UUID string")
        try:
            doc_uuid = str(uuid.UUID(document_id.strip()))
        except ValueError as exc:
            raise InvalidQueryError(f"document_id must be a valid UUID, got {document_id!r}") from exc

        if isinstance(chunk_index, bool) or not isinstance(chunk_index, int) or chunk_index < 0:
            raise InvalidQueryError(f"chunk_index must be a non-negative integer, got {chunk_index!r}")
        if isinstance(window, bool) or not isinstance(window, int) or not 0 <= window <= 5:
            raise InvalidQueryError(f"window must be an integer between 0 and 5, got {window!r}")

        lo = max(0, chunk_index - window)
        hi = chunk_index + window

        async with session_context() as session:
            rows = (await session.execute(
                sql_text("""
                    SELECT
                        c.id AS chunk_id,
                        c.chunk_index,
                        c.content,
                        d.id AS document_id,
                        d.title,
                        d.author,
                        d.source,
                        d.file_path
                    FROM chunks c
                    JOIN documents d ON c.document_id = d.id
                    WHERE c.document_id = CAST(:doc_id AS uuid)
                      AND c.chunk_index BETWEEN :lo AND :hi
                    ORDER BY c.chunk_index ASC
                """),
                {"doc_id": doc_uuid, "lo": lo, "hi": hi},
            )).fetchall()

        if not rows:
            return None

        first = rows[0]
        return PassageWindow(
            document_id=str(first.document_id),
            title=first.title,
            author=first.author,
            source=first.source,
            file_path=first.file_path,
            target_chunk_index=chunk_index,
            chunks=[
                PassageChunk(chunk_id=str(r.chunk_id), chunk_index=int(r.chunk_index), content=r.content)
                for r in rows
            ],
        )

    # ------------------------------------------------------------------
    # Modes
    # ------------------------------------------------------------------

    async def _semantic_search(
        self,
        query,
        limit,
        source_filter,
        tags,
        author,
        *,
        query_embedding: list[float] | None = None,
        min_similarity_override: float | None = None,
    ) -> SearchResults:
        """Vector similarity search using pgvector."""
        if query_embedding is None:
            query_embedding = await self.embedding_service.embed_query(query)
        filters, filter_params = self._build_filters(source_filter, tags, author)
        gate_sql, gate_params = self._similarity_gate(min_similarity_override)

        # Every interpolated fragment is a constant chosen in this module; all
        # caller-supplied values travel as bound parameters.
        sql = sql_text(f"""
            SELECT
                c.id AS chunk_id,
                c.document_id,
                c.content,
                c.chunk_index,
                d.title,
                d.author,
                d.source,
                d.tags,
                d.metadata,
                d.file_path,
                d.calibre_id,
                1 - (c.embedding <=> :embedding) AS score
            FROM chunks c
            JOIN documents d ON c.document_id = d.id
            WHERE c.embedding IS NOT NULL
              {gate_sql}
              {filters}
            ORDER BY c.embedding <=> :embedding
            LIMIT :limit
        """)  # noqa: S608

        async with session_context() as session:
            await self._configure_hnsw(session, has_filters=bool(filters))
            rows = (await session.execute(
                sql,
                {"embedding": str(query_embedding), "limit": limit, **gate_params, **filter_params},
            )).fetchall()
            return self._results(rows, "semantic", query)

    async def _keyword_search(self, query, limit, source_filter, tags, author) -> SearchResults:
        """PostgreSQL full-text search."""
        filters, filter_params = self._build_filters(source_filter, tags, author)

        async with session_context() as session:
            rows = (await session.execute(
                sql_text(f"""
                    SELECT
                        c.id AS chunk_id,
                        c.document_id,
                        c.content,
                        c.chunk_index,
                        d.title,
                        d.author,
                        d.source,
                        d.tags,
                        d.metadata,
                        d.file_path,
                        d.calibre_id,
                        ts_rank_cd(
                            setweight(to_tsvector('english', d.title), 'A')
                            || setweight(c.content_tsvector, 'C'),
                            plainto_tsquery('english', :query)
                        ) AS score,
                        ts_headline(
                            'english',
                            c.content,
                            plainto_tsquery('english', :query),
                            'MaxFragments=3, MinWords=5, MaxWords=20'
                        ) AS highlights
                    FROM chunks c
                    JOIN documents d ON c.document_id = d.id
                    WHERE c.content_tsvector @@ plainto_tsquery('english', :query)
                    {filters}
                    ORDER BY score DESC
                    LIMIT :limit
                """),  # noqa: S608
                {"query": query, "limit": limit, **filter_params},
            )).fetchall()
            return self._results(rows, "keyword", query, highlight_attr="highlights")

    async def _hybrid_search(
        self,
        query,
        limit,
        source_filter,
        tags,
        author,
        *,
        min_similarity_override: float | None = None,
    ) -> SearchResults:
        """Hybrid search using Reciprocal Rank Fusion (RRF)."""
        query_embedding = await self.embedding_service.embed_query(query)
        filters, filter_params = self._build_filters(source_filter, tags, author)
        gate_sql, gate_params = self._similarity_gate(min_similarity_override)

        # Each leg is ranked 1..N; the fused score is
        #   w_v / (k + rank_v) + w_f / (k + rank_f)
        # with a missing leg contributing 0, so keyword-only hits are allowed
        # through as literal term matches.
        sql = sql_text(f"""
            WITH vector_results AS (
                SELECT
                    c.id AS chunk_id,
                    c.embedding <=> :embedding AS distance,
                    ROW_NUMBER() OVER (ORDER BY c.embedding <=> :embedding) AS rank_v
                FROM chunks c
                JOIN documents d ON c.document_id = d.id
                WHERE c.embedding IS NOT NULL
                  {gate_sql}
                  {filters}
                ORDER BY distance
                LIMIT 50
            ),
            fts_results AS (
                SELECT
                    c.id AS chunk_id,
                    ts_rank_cd(
                        setweight(to_tsvector('english', d.title), 'A')
                        || setweight(c.content_tsvector, 'C'),
                        plainto_tsquery('english', :query)
                    ) AS rank_score,
                    ROW_NUMBER() OVER (
                        ORDER BY ts_rank_cd(
                            setweight(to_tsvector('english', d.title), 'A')
                            || setweight(c.content_tsvector, 'C'),
                            plainto_tsquery('english', :query)
                        ) DESC
                    ) AS rank_f
                FROM chunks c
                JOIN documents d ON c.document_id = d.id
                WHERE c.content_tsvector @@ plainto_tsquery('english', :query)
                {filters}
                ORDER BY rank_score DESC
                LIMIT 50
            ),
            rrf AS (
                SELECT
                    COALESCE(v.chunk_id, f.chunk_id) AS chunk_id,
                    (
                        :weight_vector * COALESCE(1.0 / ({RRF_K} + v.rank_v), 0) +
                        :weight_fts * COALESCE(1.0 / ({RRF_K} + f.rank_f), 0)
                    ) AS rrf_score,
                    (f.chunk_id IS NOT NULL) AS matched_fts
                FROM vector_results v
                FULL OUTER JOIN fts_results f ON v.chunk_id = f.chunk_id
                ORDER BY rrf_score DESC
                LIMIT :limit
            )
            SELECT
                rrf.chunk_id,
                rrf.rrf_score,
                CASE
                    WHEN rrf.matched_fts THEN ts_headline(
                        'english',
                        c.content,
                        plainto_tsquery('english', :query),
                        'MaxFragments=3, MinWords=5, MaxWords=20'
                    )
                    ELSE NULL
                END AS highlights,
                c.content,
                c.document_id,
                c.chunk_index,
                d.title,
                d.author,
                d.source,
                d.tags,
                d.metadata,
                d.file_path,
                d.calibre_id
            FROM rrf
            JOIN chunks c ON rrf.chunk_id = c.id
            JOIN documents d ON c.document_id = d.id
            ORDER BY rrf.rrf_score DESC
        """)  # noqa: S608

        async with session_context() as session:
            await self._configure_hnsw(session, has_filters=bool(filters))
            rows = (await session.execute(
                sql,
                {
                    "embedding": str(query_embedding),
                    "query": query,
                    "limit": limit,
                    "weight_vector": self.search_config.hybrid_weight_vector,
                    "weight_fts": self.search_config.hybrid_weight_fts,
                    **gate_params,
                    **filter_params,
                },
            )).fetchall()
            return self._results(rows, "hybrid", query, score_attr="rrf_score", highlight_attr="highlights")

    async def _configure_hnsw(self, session, *, has_filters: bool) -> None:
        """Apply per-transaction pgvector HNSW query settings.

        ``ef_search`` widens the ANN beam for higher recall; ``iterative_scan``
        (pgvector >= 0.8) lets filtered queries keep scanning past global
        neighbors that fail ``author`` / ``source`` / ``tags`` predicates.
        Wrapped in a savepoint so older pgvector builds degrade gracefully.
        """
        ef = int(self.search_config.ef_search)
        await session.execute(sql_text(f"SET LOCAL hnsw.ef_search = {ef}"))
        if has_filters and self._iterative_scan_supported:
            try:
                async with session.begin_nested():
                    await session.execute(sql_text("SET LOCAL hnsw.iterative_scan = relaxed_order"))
            except Exception as exc:  # noqa: BLE001 - pgvector < 0.8 does not define iterative_scan
                self._iterative_scan_supported = False
                logger.debug("pgvector iterative_scan unavailable, disabling: %s", exc)

    async def _gate_by_similarity(
        self,
        query: str,
        results: list[SearchResult],
        *,
        query_embedding: list[float] | None = None,
        keyword_hit_ids: set[str] | None = None,
    ) -> list[SearchResult]:
        """Drop results whose chunk embedding is below ``min_similarity``.

        Keyword-only results carry no similarity score; this fetches their
        embeddings in one query and computes cosine against the query. A chunk
        without an embedding has no evidence either way and is dropped.
        Original-query literal keyword matches (strict AND over all query terms)
        use a relaxed semantic floor so high-precision lexical lookups survive
        while unrelated single-word matches are still suppressed.
        """
        if not results:
            return results
        q_emb = query_embedding if query_embedding is not None else await self.embedding_service.embed_query(query)
        async with session_context() as session:
            rows = (await session.execute(
                sql_text(
                    "SELECT id::text, 1 - (embedding <=> CAST(:e AS vector)) AS sim "
                    "FROM chunks WHERE id = ANY(CAST(:ids AS uuid[]))"
                ),
                {"e": str(q_emb), "ids": [r.chunk_id for r in results]},
            )).fetchall()
        sims = {r[0]: r[1] for r in rows}
        floor = self.search_config.min_similarity
        kw_floor = max(0.0, floor - 0.12)
        kw_ids = keyword_hit_ids or set()
        kept: list[SearchResult] = []
        for r in results:
            sim = sims.get(r.chunk_id)
            if sim is None:
                continue
            threshold = kw_floor if r.chunk_id in kw_ids else floor
            if float(sim) >= threshold:
                kept.append(r)
        return kept

    async def _drop_null_embeddings(self, results: list[SearchResult]) -> list[SearchResult]:
        if not results:
            return results
        async with session_context() as session:
            rows = (await session.execute(
                sql_text("SELECT id::text FROM chunks WHERE id = ANY(CAST(:ids AS uuid[])) AND embedding IS NOT NULL"),
                {"ids": [r.chunk_id for r in results]},
            )).scalars().all()
        valid = set(rows)
        return [r for r in results if r.chunk_id in valid]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _similarity_gate(self, floor_override: float | None = None) -> tuple[str, dict]:
        """The SQL enforcing ``min_similarity``; empty when the floor is disabled.

        ``min_similarity <= 0`` means "no floor": adding ``>= 0`` instead would
        still hide chunks whose cosine is negative.
        """
        floor = self.search_config.min_similarity if floor_override is None else floor_override
        if floor <= 0:
            return "", {}
        return "AND 1 - (c.embedding <=> :embedding) >= :min_sim", {"min_sim": floor}

    def _results(
        self,
        rows,
        mode: str,
        query: str,
        score_attr: str = "score",
        highlight_attr: str | None = None,
    ) -> SearchResults:
        results = [
            SearchResult(
                chunk_id=str(row.chunk_id),
                document_id=str(row.document_id),
                content=row.content,
                score=float(getattr(row, score_attr)),
                title=row.title,
                author=row.author,
                source=row.source,
                tags=_clean_tags(row.tags),
                highlights=[getattr(row, highlight_attr)] if highlight_attr and getattr(row, highlight_attr) else [],
                metadata=row.metadata or {},
                provenance=_build_provenance(row, row.metadata or {}),
            )
            for row in rows
        ]
        return SearchResults(results=results, total=len(results), mode=mode, query=query)

    def _build_filters(
        self,
        source: str | None,
        tags: list[str] | None,
        author: str | None,
    ) -> tuple[str, dict]:
        """Build SQL WHERE clauses for filtering using parameterized queries.

        Returns:
            Tuple of (filter_sql_fragment, params_dict) where params_dict
            contains named parameters to be merged into session.execute() calls.
            Parameter names are prefixed with 'flt_' to avoid collisions with
            existing query parameters (embedding, query, limit, etc.).
        """
        clauses: list[str] = []
        params: dict[str, Any] = {}

        if source:
            clauses.append("AND d.source = :flt_source")
            params["flt_source"] = source

        if author:
            clauses.append("AND d.author ILIKE :flt_author")
            params["flt_author"] = f"%{author}%"

        if tags:
            # json.dumps() is what keeps a quote or backslash in a tag from
            # turning the literal into invalid JSON.
            tag_conditions = []
            for i, tag in enumerate(tags):
                pname = f"flt_tag_{i}"
                tag_conditions.append(f"d.tags @> CAST(:{pname} AS jsonb)")
                params[pname] = json.dumps(tag)
            clauses.append(f"AND ({' OR '.join(tag_conditions)})")

        return " ".join(clauses), params


def check_source(source: object) -> str | None:
    """An optional source filter: None or blank means "any"; unknown values are rejected."""
    if source is None or (isinstance(source, str) and not source.strip()):
        return None
    if source not in SOURCES:
        raise InvalidQueryError(f"unknown source {source!r}; choose from {', '.join(SOURCES)}")
    return source


def check_optional_text(value: object, name: str) -> str | None:
    """An optional free-text filter: None/blank means "no filter"."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    return _check_text(value, name, MAX_QUERY_CHARS).strip()


__all__ = [
    "InvalidQueryError", "MAX_LIMIT", "PassageChunk", "PassageWindow", "SearchEngine", "SearchResult",
    "SearchResults", "check_limit", "check_optional_text", "check_source",
]
