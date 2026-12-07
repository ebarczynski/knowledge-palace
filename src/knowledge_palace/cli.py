"""CLI interface for Knowledge Palace."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import click
import toml
from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeRemainingColumn,
)

from .config import Config, ConfigError, DatabaseConfig

console = Console()
# MCP uses stdio for JSON-RPC, so anything meant for humans on that transport
# must go to stderr to avoid corrupting the protocol stream on stdout.
err_console = Console(stderr=True)


def load_config(config_path: str | None) -> Config:
    """Load config from file or defaults."""
    if config_path:
        return Config.from_file(config_path)
    return Config.load()


@click.group()
@click.option("--config", "-c", default=None, help="Path to config.toml")
@click.pass_context
def cli(ctx, config):
    """Knowledge Palace - Personal Knowledge Base with Semantic Search."""
    ctx.ensure_object(dict)
    try:
        ctx.obj["config"] = load_config(config)
    except ConfigError as e:
        # A bad value in config.toml is a user problem: show it, not a traceback.
        raise click.ClickException(f"invalid config: {e}") from e
    except OSError as e:
        raise click.ClickException(f"cannot read config: {e}") from e
    except toml.TomlDecodeError as e:
        raise click.ClickException(f"invalid TOML in config: {e}") from e


@cli.command()
@click.option("--source", "-s", type=click.Choice(["calibre", "files", "all"]), default="all")
@click.option("--reindex", is_flag=True,
              help="Rebuild documents that are already indexed (after changing chunking "
                   "or embedding settings), not just new or changed ones")
@click.pass_context
def ingest(ctx, source: str, reindex: bool):
    """Ingest documents from Calibre and/or file directories.

    Reconciles the index with the sources: new and changed documents are
    indexed, documents whose file or Calibre book is gone are removed.
    """
    from .ingest.pipeline import IngestionPipeline

    config = ctx.obj["config"]
    pipeline = IngestionPipeline(config)

    console.print("\n[bold cyan]🏛️  Knowledge Palace — Ingestion[/bold cyan]\n")

    results = asyncio.run(pipeline.run(source=source, reindex=reindex))

    console.print("\n[bold]Results:[/bold]")
    console.print(f"  Documents processed: [green]{results['extracted']}[/green]")
    console.print(f"  Chunks created: [green]{results['chunked']}[/green]")
    console.print(f"  Chunks embedded: [green]{results['embedded']}[/green]")
    console.print(f"  Unchanged or duplicate: [green]{results['skipped']}[/green]")
    tone = "red" if results["errors"] else "green"
    console.print(f"  Errors: [{tone}]{results['errors']}[/{tone}]")
    if results["errors"]:
        ctx.exit(1)


def pg_dump_argv(database: DatabaseConfig, backup_path: str) -> list[str]:
    """``pg_dump`` command for the pre-reindex backup.

    The port is part of it: without it the backup would silently target
    whatever listens on 5432, which may not be the database being re-embedded.
    """
    return [
        "pg_dump", "-h", database.host, "-p", str(database.port), "-U", database.user,
        "-Fc", "-d", database.name, "-f", backup_path,
    ]


@cli.command("reindex-embeddings")
@click.option("--skip-backup", is_flag=True, help="Skip the automatic pg_dump backup")
@click.option("--start-after", default=0, type=int, metavar="ROWS",
              help="Legacy resume: skip the first ROWS chunks (id-ordered) before starting keyset iteration.")
@click.option("--force", is_flag=True,
              help="Re-embed all chunks even if embedding_version already matches the current model/prefix.")
@click.option("--drop-hnsw", is_flag=True,
              help="Drop ix_chunks_embedding_hnsw before bulk updates and recreate it once at the end.")
@click.option("--provider", type=click.Choice(["auto", "onnx", "pytorch"]), default="auto",
              help="Force an embedding backend (pytorch = CUDA/MPS GPU path)")
@click.option("--device", type=click.Choice(["cpu", "mps", "cuda"]), default=None,
              help="Override [embedding].device (applies to provider=pytorch)")
@click.option("--batch", default=16, type=int, metavar="N",
              help="Model mini-batch size (default: 16; 8 is fastest on MPS)")
@click.pass_context
def reindex_embeddings(
    ctx,
    skip_backup: bool,
    start_after: int,
    force: bool,
    drop_hnsw: bool,
    provider: str,
    device: str | None,
    batch: int,
):
    """Re-embed chunks with current embedding settings.

    By default only re-embeds chunks whose ``embedding_version`` differs from
    the configured model/prefix, so interrupted runs resume automatically. Pass
    ``--force`` to rebuild every chunk, or ``--drop-hnsw`` for faster full
    re-embeds. Creates a ``pg_dump`` backup first unless ``--skip-backup`` is
    given.
    """
    import subprocess
    import tempfile
    import time as _time

    from sqlalchemy import text as sql_text

    from .db import close_db, create_tables, init_db, session_context
    from .embedding.service import EmbeddingService

    config = ctx.obj["config"]
    console.print("\n[bold cyan]🏛️  Knowledge Palace — Embedding Re-index[/bold cyan]\n")

    async def run():
        await init_db(config.database.url, pool_size=4, max_overflow=2)
        await create_tables()

        # 1. Backup (safety: old embeddings are overwritten in place). A private
        #    directory, not a predictable name in a shared /tmp.
        if not skip_backup:
            backup_path = str(Path(tempfile.mkdtemp(prefix="knowledge_palace_pre_reindex_")) / "dump")
            console.print(f"[dim]Backing up database to {backup_path}...[/dim]")
            # argv only, never a shell; the process runs before any async work starts.
            r = subprocess.run(  # noqa: ASYNC221, S603
                pg_dump_argv(config.database, backup_path),
                env={"PGPASSWORD": config.database.password, "PATH": os.environ["PATH"]},
                capture_output=True, text=True, check=False,
            )
            if r.returncode != 0:
                console.print(f"[red]Backup failed: {r.stderr.strip()}[/red]")
                await close_db()
                return
            console.print("[green]✓ backup written[/green]")

        # 2. Stream (id, content) via keyset pagination (O(N), not O(N^2) OFFSET)
        #    and write each batch in a single unnest() UPDATE statement.
        #    Fetch 256+ rows per DB round-trip so sentence-transformers can
        #    length-sort across a wide window before slicing into `batch`
        #    mini-batches (cuts attention padding waste substantially on GPU).
        if provider != "auto":
            config.embedding.provider = provider
        if device is not None:
            config.embedding.device = device
        config.embedding.batch_size = batch
        fetch_size = max(batch * 16, 256)
        svc = EmbeddingService(config.embedding)
        target_version = svc.embedding_version
        version_filter = not force and start_after == 0

        if drop_hnsw:
            console.print("[dim]Dropping HNSW index for bulk re-embedding...[/dim]")
            async with session_context() as session:
                await session.execute(sql_text("DROP INDEX IF EXISTS ix_chunks_embedding_hnsw"))
                await session.commit()

        last_id: str | None = None
        if start_after > 0:
            async with session_context() as session:
                cursor_row = (await session.execute(
                    sql_text("SELECT id::text FROM chunks ORDER BY id LIMIT 1 OFFSET :off"),
                    {"off": start_after - 1},
                )).fetchone()
                if cursor_row is not None:
                    last_id = str(cursor_row[0])

        async with session_context() as session:
            if version_filter:
                total_todo = int((await session.execute(
                    sql_text("SELECT count(*) FROM chunks WHERE embedding_version IS DISTINCT FROM :ver"),
                    {"ver": target_version},
                )).scalar() or 0)
            else:
                total_all = int((await session.execute(sql_text("SELECT count(*) FROM chunks"))).scalar() or 0)
                total_todo = max(total_all - start_after, 0)

        done = 0
        errors = 0
        started = _time.perf_counter()

        try:
            with Progress(
                SpinnerColumn(), TextColumn("[progress.description]{task.description}"),
                BarColumn(), TaskProgressColumn(),
                TimeRemainingColumn(), console=console,
            ) as progress:
                total_task = progress.add_task("Re-embedding", total=total_todo or None)
                while True:
                    where_parts = []
                    params: dict[str, object] = {"n": fetch_size}
                    if version_filter:
                        where_parts.append("embedding_version IS DISTINCT FROM :ver")
                        params["ver"] = target_version
                    if last_id is not None:
                        where_parts.append("id > CAST(:last_id AS uuid)")
                        params["last_id"] = last_id
                    where_sql = ("WHERE " + " AND ".join(where_parts)) if where_parts else ""
                    async with session_context() as session:
                        rows = (await session.execute(
                            sql_text(f"SELECT id::text, content FROM chunks {where_sql} ORDER BY id LIMIT :n"),  # noqa: S608
                            params,
                        )).fetchall()
                    if not rows:
                        break
                    ids = [str(r[0]) for r in rows]
                    texts = [str(r[1]) for r in rows]
                    last_id = ids[-1]

                    try:
                        embs = await svc.embed_batch(texts)
                    except RuntimeError as exc:
                        if "out of memory" not in str(exc).lower() or config.embedding.batch_size <= 1:
                            raise
                        console.print(
                            "[yellow]GPU/MPS memory spike — clearing cache and retrying batch at size 1[/yellow]"
                        )
                        if svc.backend == "pytorch" and config.embedding.device == "mps":
                            import gc

                            import torch

                            gc.collect()
                            torch.mps.synchronize()
                            torch.mps.empty_cache()
                        prev_bs = config.embedding.batch_size
                        config.embedding.batch_size = 1
                        try:
                            embs = await svc.embed_batch(texts)
                        finally:
                            config.embedding.batch_size = prev_bs
                    if svc.backend == "pytorch" and config.embedding.device == "mps":
                        import gc

                        import torch

                        gc.collect()
                        torch.mps.synchronize()
                        torch.mps.empty_cache()
                    valid_ids: list[str] = []
                    valid_embs: list[str] = []
                    for cid, emb in zip(ids, embs, strict=True):
                        if emb is not None:
                            valid_ids.append(cid)
                            valid_embs.append(str(emb))
                    errors += len(rows) - len(valid_ids)
                    if valid_ids:
                        async with session_context() as session:
                            await session.execute(
                                sql_text(
                                    "UPDATE chunks SET embedding = v.emb, embedding_version = :ver "
                                    "FROM unnest(CAST(:ids AS uuid[]), CAST(:embs AS vector[])) AS v(id, emb) "
                                    "WHERE chunks.id = v.id"
                                ),
                                {"ids": valid_ids, "embs": valid_embs, "ver": target_version},
                            )
                            await session.commit()
                    done += len(rows)
                    progress.update(total_task, completed=done, total=max(total_todo, done, 1))
        finally:
            if drop_hnsw:
                console.print("[dim]Rebuilding HNSW index (ix_chunks_embedding_hnsw)...[/dim]")
                async with session_context() as session:
                    await session.execute(
                        sql_text(
                            "CREATE INDEX IF NOT EXISTS ix_chunks_embedding_hnsw ON chunks "
                            "USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)"
                        )
                    )
                    await session.commit()
                console.print("[green]✓ HNSW index rebuilt[/green]")

        elapsed = _time.perf_counter() - started
        console.print(
            f"\n[bold green]Done:[/bold green] {done} chunks re-embedded "
            f"in {elapsed:.0f}s ({done / max(elapsed, 0.001):.1f}/s), {errors} errors"
        )
        await close_db()

    asyncio.run(run())


@cli.command()
@click.option(
    "--check-prefixes",
    default=40,
    type=click.IntRange(0, 500),
    show_default=True,
    help="Sample N chunks across the ID-ordered table to verify task-prefix consistency (0 skips model load).",
)
@click.pass_context
def doctor(ctx, check_prefixes: int):
    """Run read-only health and integrity checks on the database and vector index."""
    from .doctor import run_doctor

    config = ctx.obj["config"]
    console.print("\n[bold cyan]🏛️  Knowledge Palace — Doctor[/bold cyan]\n")
    report = asyncio.run(run_doctor(config, check_prefixes=check_prefixes))

    console.print(f"  PostgreSQL: {report.pg_version or 'unknown'}")
    console.print(
        f"  pgvector:   {report.pgvector_version or 'missing'} "
        f"({'[green]ok[/green]' if report.pgvector_ok else '[red]FAILED[/red]'})"
    )
    console.print(f"  Corpus:     {report.documents:,} documents, {report.chunks:,} chunks")
    console.print(f"  NULL vecs:  {report.null_embeddings:,}")
    if report.has_embedding_version_column:
        versions = ", ".join(f"{k}: {v:,}" for k, v in report.embedding_versions.items()) or "none"
        console.print(f"  Versions:   {versions}")
    if report.prefix_sample is not None:
        ps = report.prefix_sample
        console.print(
            f"  Prefix sample ({ps.sample_size} chunks): "
            f"{ps.prefixed} prefixed, {ps.unprefixed} unprefixed, {ps.other} other "
            f"(1st half unprefixed: {ps.first_half_unprefixed}, 2nd half: {ps.second_half_unprefixed})"
        )

    for w in report.warnings:
        console.print(f"  [yellow]! {w}[/yellow]")
    for e in report.errors:
        console.print(f"  [red]✗ {e}[/red]")

    if report.ok:
        console.print("\n[bold green]Healthy[/bold green]")
    else:
        console.print("\n[bold red]Unhealthy — see errors above[/bold red]")
        ctx.exit(1)


@cli.command()
@click.argument("query")
@click.option("--mode", "-m", type=click.Choice(["semantic", "keyword", "hybrid"]), default="hybrid")
@click.option("--limit", "-n", default=10, type=click.IntRange(1, 100), show_default=True)
@click.option("--source", "-s", type=click.Choice(["calibre", "file"]), default=None)
@click.pass_context
def search(ctx, query: str, mode: str, limit: int, source: str | None):
    """Search the knowledge base."""
    from .db import close_db, init_db
    from .search.engine import InvalidQueryError, SearchEngine

    config = ctx.obj["config"]

    async def _search():
        await init_db(config.database.url)
        try:
            engine = SearchEngine(config)
            return await engine.search(query, mode=mode, limit=limit, source_filter=source)
        finally:
            await close_db()

    try:
        results = asyncio.run(_search())
    except InvalidQueryError as e:
        raise click.ClickException(str(e)) from e

    console.print(f"\n[bold cyan]Search: '{query}' ({mode}) — {results.total} results[/bold cyan]\n")

    for i, r in enumerate(results.results, 1):
        console.print(f"[bold]{i}.[/bold] [cyan]{r.title}[/cyan] by {r.author or 'Unknown'}")
        console.print(f"   Score: {r.score:.3f} | Source: {r.source} | Tags: {', '.join(r.tags)}")
        console.print(f"   {r.content[:200]}...")
        if r.highlights:
            for h in r.highlights[:2]:
                console.print(f"   [yellow]→ {h}[/yellow]")
        console.print()


@cli.command()
@click.option("--host", default=None, help="Override host")
@click.option("--port", default=None, type=int, help="Override port")
@click.pass_context
def serve(ctx, host: str | None, port: int | None):
    """Start the API server (REST + GraphQL)."""
    import uvicorn

    from .api.app import create_app

    config = ctx.obj["config"]
    host = host or config.api.host
    port = port or config.api.port

    app = create_app(config)

    console.print("\n[bold cyan]🏛️  Knowledge Palace API[/bold cyan]")
    console.print(f"  REST:    http://{host}:{port}/api/v1/")
    console.print(f"  GraphQL: http://{host}:{port}/graphql")
    console.print(f"  Docs:    http://{host}:{port}/docs\n")

    # ws="none": the API is HTTP-only (GraphQL has no Subscriptions), so
    # disable WebSocket support. This also prevents uvicorn from importing
    # the deprecated websockets.legacy module (DeprecationWarning on startup).
    uvicorn.run(app, host=host, port=port, ws="none")


@cli.command()
@click.pass_context
def mcp(ctx):
    """Start the MCP server (stdio) for agent integration."""
    from .mcp_server.server import run_mcp_server

    config = ctx.obj["config"]
    # MCP uses stdio for JSON-RPC: keep stdout clean and log to stderr instead.
    err_console.print("[dim]Starting Knowledge Palace MCP server...[/dim]")
    asyncio.run(run_mcp_server(config))


@cli.command("calibre-list")
@click.pass_context
def calibre_list(ctx):
    """List books in the Calibre library."""
    from .ingest.calibre import CalibreBridge, CalibreLibraryError

    config = ctx.obj["config"]
    if not config.calibre.library_path:
        console.print("[red]No Calibre library path configured[/red]")
        return

    bridge = CalibreBridge(config.calibre.library_path)
    try:
        bridge.list_books()
    except CalibreLibraryError as e:
        raise click.ClickException(str(e)) from e


@cli.command("eval")
@click.option("--api", default=None, help="API base URL (default: from config.toml)")
@click.option("--cases-dir", type=click.Path(exists=True, file_okay=False), default=None,
              help="Directory with *.jsonl eval cases (default: evals/cases)")
@click.option("--domains", default=None, help="Comma-separated domain filter (e.g. cpp,rust)")
@click.option("--modes", default="semantic,hybrid,context", show_default=True)
@click.option("-k", type=int, default=5, show_default=True, help="Rank cutoff for hit/mrr/recall")
@click.option("--gate", is_flag=True, help="Exit 1 on quality thresholds or baseline regressions")
@click.option("--baseline", type=click.Path(exists=True), default=None, help="Baseline JSON to compare against")
@click.option("--save-baseline", type=click.Path(), default=None, help="Save current metrics as baseline")
@click.option("--json", "json_out", type=click.Path(), default=None, help="Write metrics JSON here")
@click.option("--show-misses", is_flag=True, help="List cases with no acceptable source in top-k")
@click.pass_context
def eval_cmd(ctx, api, cases_dir, domains, modes, k, gate, baseline, save_baseline, json_out, show_misses):
    """Score retrieval quality against the eval set (evals/cases).

    Run against a live server (kp serve). Use --gate in CI or after changing
    embeddings/chunking/search settings to catch quality regressions.
    """
    from .evalharness import main as harness_main

    argv = []
    if api:
        argv += ["--api", api]
    if cases_dir:
        argv += ["--cases-dir", cases_dir]
    if domains:
        argv += ["--domains", domains]
    argv += ["--modes", modes, "--k", str(k)]
    if gate:
        argv.append("--gate")
    if baseline:
        argv += ["--baseline", baseline]
    if save_baseline:
        argv += ["--save-baseline", save_baseline]
    if json_out:
        argv += ["--json", json_out]
    if show_misses:
        argv.append("--show-misses")
    ctx.exit(harness_main(argv))


@cli.command("init-config")
@click.argument("path", default="config.toml")
@click.option("--force", is_flag=True, help="Overwrite the file if it already exists")
def init_config(path: str, force: bool):
    """Create a sample configuration file.

    Refuses to overwrite an existing file unless --force is given: a config
    holds library paths and settings that are not recoverable from the sample.
    """
    target = Path(path)
    if target.exists() and not force:
        raise click.ClickException(
            f"{path} already exists; pass --force to overwrite it (its current "
            "library paths and settings would be lost)"
        )
    sample = """# Knowledge Palace Configuration

[database]
host = "localhost"
port = 5432
name = "knowledge_palace"
user = "kp"
password = "kp"

[calibre]
library_path = "/path/to/Calibre Library"
sync_interval_hours = 1

[sources]
paths = [
    "~/notes",
    "~/docs",
]
file_extensions = [".md", ".txt", ".org", ".rst"]

[embedding]
model = "nomic-ai/nomic-embed-text-v1.5"
# Backend is auto-selected: ONNX Runtime (on CPU), then PyTorch. MLX is
# used automatically only if mlx-embeddings is installed and supports the
# model's architecture (nomic_bert is not supported).
provider = "auto"
# 16 matches 32 throughput on CPU ONNX while cutting peak RSS from 4.9 GB to 3.5 GB.
batch_size = 16
dimensions = 768
# Applies to provider = "pytorch" ("cpu", "cuda", or "mps"). Ignored by ONNX CPU.
device = "cpu"

[chunking]
strategy = "semantic"
max_tokens = 512
# Must be smaller than max_tokens: 0 <= overlap_tokens < max_tokens
overlap_tokens = 50
respect_headings = true

[search]
default_mode = "hybrid"
hybrid_weight_vector = 0.7
hybrid_weight_fts = 0.3
default_limit = 10
# Vector-match quality floor (cosine). Calibrated for nomic-embed-text-v1.5
# with task prefixes; re-calibrate (kp eval) if you change the embedding model.
# 0 disables the floor.
min_similarity = 0.72
# pgvector HNSW query-time beam width (pgvector default is 40).
ef_search = 150

[reranker]
# Optional Stage-2 cross-encoder reranking (no re-ingest required).
enabled = false
model = "cross-encoder/ms-marco-MiniLM-L-6-v2"
device = "cpu"
candidates = 30
min_score = 0.0
stage1_min_similarity = 0.62

[api]
# 127.0.0.1 = local-only. The API has no authentication: use "0.0.0.0" only
# behind a firewall or reverse proxy.
host = "127.0.0.1"
port = 8080
# Web origins allowed to call the API from a browser. Empty = none.
cors_origins = []
"""
    target.write_text(sample)
    console.print(f"[green]Config written to {path}[/green]")


if __name__ == "__main__":
    cli()
