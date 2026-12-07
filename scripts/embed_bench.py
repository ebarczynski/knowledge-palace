"""Benchmark EmbeddingService throughput and peak RSS across batch sizes.

Samples real passages from the configured Knowledge Palace database (read-only)
or uses synthetic ~500-token passages when ``--synthetic`` is passed.

Usage::

    .venv/bin/python scripts/embed_bench.py --batch-size 16 --n-texts 64
    .venv/bin/python scripts/embed_bench.py --batch-size 16 --n-texts 32 --synthetic
"""

from __future__ import annotations

import argparse
import asyncio
import resource
import sys
import time

from sqlalchemy import text as sql_text

from knowledge_palace.config import Config
from knowledge_palace.db import close_db, init_db, session_context
from knowledge_palace.embedding.service import EmbeddingService


def _peak_gb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux reports kilobytes.
    divisor = 2**30 if sys.platform == "darwin" else 2**20
    return rss / divisor


def _synthetic_passages(n: int) -> list[str]:
    base = (
        "Reciprocal rank fusion combines ranked lists from dense vector retrieval "
        "and sparse full-text search without requiring score calibration across modes. "
    )
    return [f"Passage {i}: " + (base * 18) for i in range(n)]


async def _sample_db_passages(cfg: Config, n: int) -> list[str]:
    await init_db(cfg.database.url, pool_size=2, max_overflow=0)
    try:
        async with session_context() as session:
            rows = (
                await session.execute(
                    sql_text("SELECT content FROM chunks TABLESAMPLE SYSTEM_ROWS(:n)"),
                    {"n": n},
                )
            ).fetchall()
            if len(rows) < n:
                rows = (
                    await session.execute(
                        sql_text("SELECT content FROM chunks ORDER BY id LIMIT :n"),
                        {"n": n},
                    )
                ).fetchall()
            return [str(r[0]) for r in rows]
    except Exception:
        async with session_context() as session:
            rows = (
                await session.execute(
                    sql_text("SELECT content FROM chunks ORDER BY id LIMIT :n"),
                    {"n": n},
                )
            ).fetchall()
            return [str(r[0]) for r in rows]
    finally:
        await close_db()


async def main(args: argparse.Namespace) -> None:
    cfg = Config.from_file(args.config) if args.config else Config.load()
    if args.provider:
        cfg.embedding.provider = args.provider
    if args.device:
        cfg.embedding.device = args.device
    cfg.embedding.batch_size = args.batch_size

    texts = _synthetic_passages(args.n_texts) if args.synthetic else await _sample_db_passages(cfg, args.n_texts)
    if not texts:
        raise SystemExit("No passages available to benchmark.")

    print(f"Peak RSS before load: {_peak_gb():.2f} GB", flush=True)
    svc = EmbeddingService(cfg.embedding)
    t_load = time.perf_counter()
    await svc.load()
    print(
        f"Loaded backend={svc.backend} in {time.perf_counter() - t_load:.2f}s; "
        f"peak RSS: {_peak_gb():.2f} GB (batch_size={args.batch_size})",
        flush=True,
    )

    t0 = time.perf_counter()
    for start in range(0, len(texts), args.batch_size):
        await svc.embed_batch(texts[start : start + args.batch_size])
    dt = time.perf_counter() - t0
    print(
        f"Result: {len(texts) / dt:.1f} passages/s over {len(texts)} passages "
        f"in {dt:.1f}s; peak RSS {_peak_gb():.2f} GB"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark Knowledge Palace embedding throughput and RSS.")
    parser.add_argument("--config", "-c", default=None, help="Path to config.toml")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--n-texts", type=int, default=64)
    parser.add_argument("--provider", choices=["auto", "onnx", "pytorch"], default=None)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default=None)
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic passages instead of sampling Postgres")
    asyncio.run(main(parser.parse_args()))
