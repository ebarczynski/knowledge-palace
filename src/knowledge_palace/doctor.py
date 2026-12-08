"""Read-only health and integrity checks for a Knowledge Palace database.

Powers ``kp doctor``. Verifies pgvector availability, canonical indexes,
document/chunk counts, NULL embeddings, ``embedding_version`` coverage, and
(when enabled) samples chunks across the ID-ordered table to detect mixed
prefixed/unprefixed vectors.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from sqlalchemy import text as sql_text

from .db import close_db, init_db, session_context
from .embedding.service import EmbeddingService

if TYPE_CHECKING:
    from .config import Config

REQUIRED_CHUNK_INDEXES = (
    "ix_chunks_document_id",
    "ix_chunks_embedding_hnsw",
    "idx_chunks_content_tsvector",
)


@dataclass
class PrefixSampleReport:
    """Result of sampling stored vectors against prefixed vs unprefixed embeddings."""

    sample_size: int
    prefixed: int
    unprefixed: int
    other: int
    first_half_unprefixed: int
    second_half_unprefixed: int
    median_cosine_prefixed: float
    median_cosine_unprefixed: float


@dataclass
class DoctorReport:
    """Structured findings from ``run_doctor``."""

    pg_version: str | None = None
    pgvector_version: str | None = None
    pgvector_ok: bool = False
    documents: int = 0
    chunks: int = 0
    null_embeddings: int = 0
    missing_indexes: list[str] = field(default_factory=list)
    embedding_versions: dict[str, int] = field(default_factory=dict)
    has_embedding_version_column: bool = False
    prefix_sample: PrefixSampleReport | None = None
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def classify_vectors(
    stored: np.ndarray,
    prefixed: np.ndarray,
    unprefixed: np.ndarray,
    *,
    threshold: float = 0.995,
) -> tuple[list[str], float, float]:
    """Classify each stored unit vector as ``'P'`` (prefixed), ``'U'`` (unprefixed), or ``'?'``."""
    s = stored / np.maximum(np.linalg.norm(stored, axis=1, keepdims=True), 1e-12)
    p = prefixed / np.maximum(np.linalg.norm(prefixed, axis=1, keepdims=True), 1e-12)
    u = unprefixed / np.maximum(np.linalg.norm(unprefixed, axis=1, keepdims=True), 1e-12)

    cos_p = (s * p).sum(axis=1)
    cos_u = (s * u).sum(axis=1)
    labels: list[str] = []
    for cp, cu in zip(cos_p, cos_u, strict=True):
        if cp >= threshold and cp >= cu:
            labels.append("P")
        elif cu >= threshold and cu > cp:
            labels.append("U")
        else:
            labels.append("?")
    return labels, float(np.median(cos_p)), float(np.median(cos_u))


def _parse_pgvector_text(raw: str) -> np.ndarray:
    """Parse PostgreSQL's ``[0.1,0.2,...]`` vector representation into float32."""
    return np.fromstring(raw.strip("[]"), sep=",", dtype=np.float32)


async def run_doctor(config: Config, *, check_prefixes: int = 40) -> DoctorReport:
    """Run read-only diagnostics against the configured database."""
    report = DoctorReport()
    await init_db(config.database.url, pool_size=2, max_overflow=0)
    try:
        async with session_context() as session:
            report.pg_version = (await session.execute(sql_text("SHOW server_version"))).scalar()
            report.pgvector_version = (
                await session.execute(sql_text("SELECT extversion FROM pg_extension WHERE extname = 'vector'"))
            ).scalar()

            try:
                await session.execute(sql_text("SELECT '[1,2,3]'::vector <=> '[1,2,3]'::vector"))
                report.pgvector_ok = True
            except Exception as exc:  # noqa: BLE001
                report.errors.append(f"pgvector operator probe failed: {exc}")
                return report

            report.documents = int((await session.execute(sql_text("SELECT count(*) FROM documents"))).scalar() or 0)
            report.chunks = int((await session.execute(sql_text("SELECT count(*) FROM chunks"))).scalar() or 0)
            report.null_embeddings = int(
                (await session.execute(sql_text("SELECT count(*) FROM chunks WHERE embedding IS NULL"))).scalar() or 0
            )

            existing_indexes = set(
                (
                    await session.execute(sql_text("SELECT indexname FROM pg_indexes WHERE tablename = 'chunks'"))
                ).scalars().all()
            )
            report.missing_indexes = [idx for idx in REQUIRED_CHUNK_INDEXES if idx not in existing_indexes]
            if report.missing_indexes:
                report.errors.append(f"missing required chunk index(es): {', '.join(report.missing_indexes)}")

            has_ver_col = bool(
                (
                    await session.execute(
                        sql_text(
                            "SELECT count(*) FROM information_schema.columns "
                            "WHERE table_name = 'chunks' AND column_name = 'embedding_version'"
                        )
                    )
                ).scalar()
            )
            report.has_embedding_version_column = has_ver_col
            if has_ver_col:
                ver_rows = (
                    await session.execute(
                        sql_text(
                            "SELECT COALESCE(embedding_version, '<unversioned>') AS v, count(*) "
                            "FROM chunks GROUP BY 1 ORDER BY 2 DESC"
                        )
                    )
                ).fetchall()
                report.embedding_versions = {str(r[0]): int(r[1]) for r in ver_rows}
            else:
                report.warnings.append(
                    "chunks.embedding_version column is not yet present (will be added on next kp serve / kp ingest)"
                )

        if report.null_embeddings > 0:
            report.warnings.append(f"{report.null_embeddings} chunk(s) have NULL embeddings")

        svc = EmbeddingService(config.embedding)
        expected_ver = svc.embedding_version
        if report.has_embedding_version_column and report.chunks > 0:
            stale = sum(cnt for ver, cnt in report.embedding_versions.items() if ver != expected_ver)
            if stale > 0:
                report.warnings.append(
                    f"{stale} of {report.chunks} chunks do not carry embedding_version={expected_ver!r}"
                )

        if check_prefixes > 0 and report.chunks > 0 and svc._use_prefixes:
            report.prefix_sample = await _sample_prefix_consistency(svc, report.chunks, check_prefixes)
            ps = report.prefix_sample
            if ps.unprefixed > 0:
                report.errors.append(
                    f"mixed or unprefixed embeddings detected: {ps.unprefixed}/{ps.sample_size} sampled chunks "
                    f"lack the 'search_document: ' prefix (first half: {ps.first_half_unprefixed}, "
                    f"second half: {ps.second_half_unprefixed}). Run `kp reindex-embeddings` to repair."
                )
            elif ps.other > 0:
                report.warnings.append(
                    f"{ps.other}/{ps.sample_size} sampled chunks matched neither prefixed nor unprefixed "
                    f"embeddings for {config.embedding.model}"
                )
    finally:
        await close_db()
    return report


async def _sample_prefix_consistency(
    svc: EmbeddingService, total_chunks: int, sample_size: int
) -> PrefixSampleReport:
    """Sample evenly across the ID-ordered table so split-brain runs are always caught."""
    n = min(sample_size, total_chunks)
    offsets = sorted({int(i * (total_chunks - 1) / max(n - 1, 1)) for i in range(n)})
    half_point = total_chunks // 2

    rows: list[tuple[int, str, np.ndarray]] = []
    async with session_context() as session:
        for off in offsets:
            row = (
                await session.execute(
                    sql_text(
                        "SELECT content, embedding::text FROM chunks "
                        "WHERE embedding IS NOT NULL ORDER BY id LIMIT 1 OFFSET :off"
                    ),
                    {"off": off},
                )
            ).fetchone()
            if row is not None and row[1] is not None:
                rows.append((off, str(row[0]), _parse_pgvector_text(str(row[1]))))

    if not rows:
        return PrefixSampleReport(0, 0, 0, 0, 0, 0, 0.0, 0.0)

    texts = [r[1] for r in rows]
    stored = np.stack([r[2] for r in rows], axis=0)

    await svc.load()
    prefixed_list = await svc.embed_batch(texts)
    prefixed = np.array(prefixed_list, dtype=np.float32)

    loop = asyncio.get_running_loop()
    if svc.backend == "mlx":
        unprefixed = await loop.run_in_executor(None, svc._encode_mlx, svc._model, texts)
    else:
        unprefixed = await loop.run_in_executor(None, svc._encode_sentence_transformers, svc._model, texts)
    unprefixed = np.asarray(unprefixed, dtype=np.float32)

    labels, med_p, med_u = classify_vectors(stored, prefixed, unprefixed)
    first_u = sum(1 for (off, _, _), lbl in zip(rows, labels, strict=True) if off < half_point and lbl == "U")
    second_u = sum(1 for (off, _, _), lbl in zip(rows, labels, strict=True) if off >= half_point and lbl == "U")
    return PrefixSampleReport(
        sample_size=len(rows),
        prefixed=labels.count("P"),
        unprefixed=labels.count("U"),
        other=labels.count("?"),
        first_half_unprefixed=first_u,
        second_half_unprefixed=second_u,
        median_cosine_prefixed=med_p,
        median_cosine_unprefixed=med_u,
    )


__all__ = ["DoctorReport", "PrefixSampleReport", "REQUIRED_CHUNK_INDEXES", "classify_vectors", "run_doctor"]
