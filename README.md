# Knowledge Palace 🏛️

Self-hosted personal knowledge base with semantic search, Calibre integration, and
agent-accessible API. Ingest books and notes, embed them, and search them with
hybrid (vector + full-text) retrieval over a local PostgreSQL + pgvector database
that only you can access.

## Features

- **Calibre Integration**: Ingest books from your Calibre library (EPUB, PDF, MOBI, AZW, AZW3, TXT)
- **File Crawler**: Index scattered markdown, text, org-mode, and reStructuredText files
- **Reconciling ingestion**: The index follows your sources — new and changed documents are
  (re-)indexed, files or Calibre books that disappear are removed, unchanged documents are
  skipped *before* any embedding work, and books re-added by Calibre under a new id keep their
  indexed chunks
- **Semantic Search**: Vector similarity search powered by pgvector (HNSW index with configurable `ef_search` and `iterative_scan` for filtered queries)
- **Hybrid Search**: Vector + title-weighted PostgreSQL full-text search combined with Reciprocal Rank Fusion (RRF), plus optional **Stage-2 cross-encoder reranking** (`[reranker]`)
- **Context Gathering**: One-call multi-query retrieval (`context` tool/endpoint) that expands query variants, runs semantic + keyword once per variant, fuses via weighted RRF, and gates pre-slice
- **Passage Window Reading**: `read_passage` MCP tool and `GET /api/v1/documents/{id}/passages` endpoint to inspect contiguous chunks (`chunk_index ± window`) around any hit
- **Provenance & Index Health**: Every result carries source provenance (`chunk_index`, `file_path`, `format`, `calibre_id`), chunks track `embedding_version`, and `kp doctor` verifies pgvector, indexes, and task-prefix consistency read-only
- **Agent API**: REST + GraphQL endpoints with validated, bounded inputs
- **MCP Server**: Native agent integration via Model Context Protocol (`search`, `ask`, `read_passage`, `context`, `similar`) returning whole passages by default with background model warm-up and bounded DB pooling
- **Apple Silicon**: Embeddings run via ONNX Runtime (CPU) with PyTorch (CPU/MPS) fallback; optional reranker auto-selects ARM64 INT8 ONNX when available
- **Tested**: 227 regression tests (`tests/`) covering chunking, fusion, reranking, schema convergence, ingestion reconciliation, the API surface, and the MCP stdio protocol

## Quick Start

### 1. Install PostgreSQL with pgvector

On macOS, the bundled script does everything (installs Homebrew packages, starts the service,
creates the `kp` role + `knowledge_palace` database + pgvector extension — all re-runnable), and
it verifies that pgvector can actually be *loaded*, not merely that it is registered:

```bash
bash scripts/setup-postgres-macos.sh
```

Manual alternatives:

```bash
# macOS (Homebrew)
brew install postgresql@17 pgvector
brew services start postgresql@17

# Ubuntu/Debian
sudo apt install postgresql-16 postgresql-16-pgvector

# Or via Docker (the script scripts/setup-postgres-docker.sh does the same, re-runnably)
docker run -d --name kp-postgres \
  -e POSTGRES_DB=knowledge_palace \
  -e POSTGRES_USER=kp \
  -e POSTGRES_PASSWORD=kp \
  -p 5432:5432 \
  pgvector/pgvector:pg16
```

> The pgvector build must match your PostgreSQL major version. Homebrew occasionally ships a
> pgvector that no longer provides a library for the version you run; queries then fail with
> `could not access file "$libdir/vector"` even though `CREATE EXTENSION` once succeeded. The
> setup script's functional probe catches this and prints the fix.

### 2. Install Knowledge Palace

Requires **Python 3.14**. This project uses [`uv`](https://docs.astral.sh/uv/):

```bash
uv sync                  # dependencies + dev tools into .venv

# Verify the CLI is available
.venv/bin/kp --help
```

### 3. Configure

```bash
kp init-config            # writes a sample config.toml (refuses to overwrite an existing one)
# Edit config.toml: set [calibre].library_path and/or [sources].paths
```

Key settings:

| Section | Key | Notes |
|---------|-----|-------|
| `[calibre].library_path` | Path to your Calibre folder (contains `metadata.db`) | Read read-only; a 30 s busy timeout |
| `[sources].paths` | Directories to crawl for notes | A root that is missing is skipped, not treated as "everything deleted" |
| `[embedding].provider` | `auto` (default), `onnx`, or `pytorch` | ONNX is tried first for nomic models |
| `[embedding].device` | `cpu`, `cuda`, or `mps` | Applies to `provider = "pytorch"` only; ONNX Runtime always uses `CPUExecutionProvider` |
| `[embedding].batch_size` | `16` (default) | Matches batch 32 throughput on CPU ONNX while cutting peak RSS from ~4.9 GB to ~3.5 GB |
| `[search].default_mode` | `hybrid` (recommended), `semantic`, or `keyword` | |
| `[search].min_similarity` | `0.72` (default) | Cosine floor when reranker is off (`0` disables) |
| `[search].ef_search` | `150` (default) | HNSW query beam width (pgvector default is 40); paired with `hnsw.iterative_scan` on filtered queries |
| `[reranker].enabled` | `false` (default) | Optional Stage-2 cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`, `candidates = 30`, `min_score = 0.0`, `stage1_min_similarity = 0.62`); no re-ingest required |
| `[api].host` | `127.0.0.1` by default | The API has no authentication |
| `[api].cors_origins` | Browser origins allowed to call the API | Empty = none; a web page cannot read your library |

Invalid values (an overlap that would stall chunking, a non-cosine threshold, an unknown mode)
are rejected when the config is *loaded*, with a message naming the key.

### 4. Ingest

```bash
kp ingest --source all       # Calibre + files
kp ingest --source calibre   # just Calibre
kp ingest --source files     # just files
kp ingest --source all --reindex   # rebuild already-indexed documents too
```

Ingestion reconciles the index with the sources:

- unchanged documents are skipped before any embedding work (a no-op run never loads the model)
- changed documents are rebuilt and replace their old chunks
- deleted files / removed Calibre books are removed from the index (a missing configured root
  prunes nothing — an unmounted drive is not "all files deleted")
- identical content is indexed once; a book re-added by Calibre under a new id is re-pointed,
  keeping its chunks
- every failure is named with its reason, and `kp ingest` exits non-zero if anything failed

The schema (tables, `content_tsvector`, `embedding_version`, HNSW/GIN/B-tree indexes) is created and brought up to
date automatically on `kp ingest` / `kp serve` / `kp mcp` startup — no manual `psql -f` step.
Databases created by older versions (either schema path) converge to the same shape.

### 5. Search

```bash
# Hybrid search (default)
kp search "how to handle async errors in Rust"

# Semantic only
kp search "async error handling" --mode semantic

# Keyword only
kp search "tokio::spawn" --mode keyword
```

**Retrieval quality & optional Stage-2 reranker.** Embeddings use nomic task prefixes
(`search_query:` / `search_document:` — required for nomic-embed models). Vector queries run with
`hnsw.ef_search = 150` (and `hnsw.iterative_scan = relaxed_order` on pgvector ≥ 0.8 when filters
are active), gated by `[search].min_similarity` (default `0.72`). Queries about topics absent from
the library return **zero** results instead of weakly-related junk.

For substantially higher top-5 precision and cleaner refusal separation (zero DB changes or
re-ingest required), enable `[reranker]` in `config.toml`: Stage 1 widens candidate recall to
`stage1_min_similarity = 0.62` (top 30), and Stage 2 scores `(query, title + passage)` jointly with
a local cross-encoder (auto-selecting ARM64 INT8 ONNX when shipped by the model). See
`evals/README.md` for measured before/after benchmarks.

**Health checks & re-embedding.** Verify database health, indexes, and embedding prefix consistency
(read-only) with `kp doctor`:

```bash
kp doctor                                  # PG/pgvector, indexes, NULLs, 40-chunk prefix sample
kp doctor --check-prefixes 0               # fast metadata-only check (skips model load)
```

If `kp doctor` reports mixed/unprefixed vectors or you change embedding settings (same dimension):

```bash
kp reindex-embeddings                                        # backs up DB (pg_dump); auto-resumes via embedding_version
kp reindex-embeddings --skip-backup --drop-hnsw              # faster full rebuild; recreates HNSW once at end
kp reindex-embeddings --provider pytorch --device mps --batch 8 --drop-hnsw  # Apple Silicon MPS fp16 (~48 passages/s, 5x faster than CPU ONNX)
kp reindex-embeddings --force                                # re-embed every chunk even if version matches
```

`kp reindex-embeddings` uses O(N) keyset pagination (`id > last_id`) and single-statement `unnest()`
batch updates, stamping `chunks.embedding_version` so interrupted runs resume automatically.

### Operations: What Requires Migration, Re-embedding, or Full Re-ingest?

| Change | DB Migration | Re-embed Chunks | Full Re-ingest | Notes |
|---|---|---|---|---|
| MCP defaults (`read_passage`, whole chunks, warm-up) | None | None | None | Instant on restart |
| `[search].ef_search`, `min_similarity`, `context` fusion | None | None | None | Query-time only |
| Enable `[reranker]` Stage-2 cross-encoder | None | None | None | Downloads ~80 MB model once |
| Track `chunks.embedding_version` (`005_embedding_metadata.sql`) | **Instant DDL** | Optional | None | Nullable column + index, applied on startup |
| Repair missing task prefixes / switch same-dim (768d) model | None | **Yes** (`kp reindex-embeddings`) | None | ~22 min on Apple Silicon MPS fp16 (`--provider pytorch --device mps --batch 8 --drop-hnsw`, ~48 passages/s) or ~1.8 h on CPU ONNX (`--batch 16`) |
| Change embedding dimension or switch to `halfvec` | **Schema change** | **Yes** | None | Alter vector column + rebuild HNSW |
| Change chunk size/overlap or EPUB/PDF extraction structure | None | Implied | **Yes** (`kp ingest --reindex`) | Re-extracts, re-chunks, and re-embeds all books |

### 6. Serve

```bash
kp serve
# REST API:    http://127.0.0.1:8080/api/v1/search?q=your+query
# GraphQL:     http://127.0.0.1:8080/graphql
# OpenAPI:     http://127.0.0.1:8080/docs
```

The embedding model is preloaded at startup, so the first search is fast. Invalid arguments
(unknown mode, empty query, out-of-range limits, malformed ids) are rejected with HTTP 422 and a
plain message.

### 7. Agent Integration (MCP)

Add to your agent's MCP config:

```yaml
mcp_servers:
  knowledge-palace:
    transport: stdio
    command: kp
    args: ["mcp"]
```

## API Endpoints

### REST

- `GET /api/v1/health` — Health check
- `GET /api/v1/search?q=...&mode=hybrid&limit=10` — Search (modes: `semantic`, `keyword`, `hybrid`)
- `GET /api/v1/context?q=...&limit=10` — **Multi-query retrieval**: expands query variants, runs
  semantic + keyword once per variant, fuses via weighted RRF, and returns de-duplicated passages
- `GET /api/v1/similar?text=...&threshold=0.7` — Find similar content
- `GET /api/v1/documents` — List documents (supports `source`, `author` (case-insensitive
  substring, as everywhere), `limit`, `offset`)
- `GET /api/v1/documents/{id}` — Get document details
- `GET /api/v1/documents/{id}/passages?chunk_index=N&window=1` — Read contiguous chunks
  `[chunk_index - window .. chunk_index + window]` (`window` 0..5) around a hit

`score` means different things per mode and is not comparable across modes: cosine similarity
(`semantic`, `similar`), title-weighted `ts_rank_cd` (`keyword`), RRF score (`hybrid`, `context`),
or cross-encoder logit (`hybrid`, `context` when `[reranker].enabled = true`). All
search/context/similar responses include a `provenance` object per result (`chunk_index`,
`file_path`, `format`, `calibre_id`, `page_count` where available).

### GraphQL

```graphql
query {
  context(query: "implement LoRA finetuning", limit: 10) {
    total
    mode        # "context"
    chunks {
      content
      score
      title
      author
      provenance  # { chunk_index, file_path, format, ... }
    }
  }
}
```

The `search`, `similar`, and `context` fields are all available; `context` does multi-query
fusion, the others take a `mode` (HYBRID/KEYWORD/SEMANTIC). Limits and arguments are validated
by the same engine the REST API uses; violations come back as GraphQL errors with plain messages.

### MCP Tools (for agents)

- `search(query, mode?, limit?, source?, author?, max_chars?)` — **Primary search tool** (default
  `mode="hybrid"`). Returns whole passages by default (`max_chars=0`) with chunk id, document id,
  and provenance. Passing a positive `max_chars` returns a query-centered excerpt with an explicit
  truncation notice.
- `ask(question, limit?)` — Hybrid top-5 (default) whole passages for direct Q&A; returns passages
  (not generated answers) and labels scores honestly.
- `read_passage(document_id, chunk_index, window?)` — Read contiguous chunks
  `[chunk_index - window .. chunk_index + window]` (`window` default `1`, max `5`) from a document
  to inspect surrounding arguments, code, or caveats.
- `context(query, limit?, max_variants?, source?, author?)` — One-call multi-query retrieval +
  weighted RRF fusion returning structured JSON validated against an output schema.
- `similar(text, threshold?, limit?, max_chars?)` — Find semantically similar passages.

The MCP server preloads the embedding model in the background on startup (eliminating the ~2.5 s
first-call penalty) and bounds its DB connection pool (`pool_size=2, max_overflow=3`) so multiple
concurrent agent sessions do not exhaust PostgreSQL `max_connections`. Tool input schemas are closed
(`additionalProperties: false`) and bounded.

## Retrieval Quality Eval

`evals/` contains two complementary evaluation suites:

1. **Title-level regression gate (`kp eval`)** — 59 cases across 7 engineering domains + negative
   probes (`evals/cases/*.jsonl`). Fast sanity gate against regressions.
2. **Passage-level evaluation (`evals/run_passage_eval.py`)** — 87 cases (`evals/passage_cases.jsonl`:
   71 grounded question/keyword queries with exact `gold_chunk_id` + verbatim `evidence` spans, plus
   16 out-of-library negatives). Measures exact passage recall, MRR@10, and truncation visibility.

```bash
kp serve &                        # eval runs against the live API
kp eval --gate --show-misses --baseline evals/baselines/baseline-2026-10-26.json
.venv/bin/python evals/run_passage_eval.py
kp doctor                         # read-only DB, index, and prefix consistency audit
```

Run both after changing chunking, embedding models, task prefixes, `min_similarity`, `ef_search`,
`[reranker]`, hybrid weights, or fusion. See `evals/README.md` for metrics, baselines, and
worked evaluation reports (`evals/report-a.md`, `evals/report-b.md`).

## Tests

`tests/` holds the regression suite: 227 tests, none of them mocked — unit tests (chunker,
config validation, fusion arithmetic, reranker gating, doctor classifier, Calibre bridge on a real
SQLite library, migration splitter, CLI, MCP schemas & query-centered clipping, extractors on real
EPUB/PDF files) plus integration tests against a real PostgreSQL + pgvector and the real embedding
model (schema convergence from every legacy shape, ingestion reconciliation, the REST/GraphQL
surface, and the MCP server over real stdio):

```bash
# unit tests only (no services needed)
.venv/bin/pytest tests -m "not db and not embedding"

# everything: point at a scratch database (tables are truncated!) and allow the model
KP_TEST_DATABASE_URL=postgresql+asyncpg://kp:kp@127.0.0.1:5432/knowledge_palace_test \
KP_TEST_EMBEDDING=1 .venv/bin/pytest tests
```

The suite refuses a database named `knowledge_palace` — use a `*_test` database.

## Using Knowledge Palace from ZCode / coding agents

The MCP server is the intended integration surface. Register it once (user scope, so every
workspace gets it):

```json
{
  "mcpServers": {
    "knowledge-palace": {
      "command": "/path/to/knowledge-palace/.venv/bin/kp",
      "args": ["mcp"]
    }
  }
}
```

Then, when starting a project or task in ZCode:

1. **Default search & Q&A**: start with `search` (hybrid, whole passages by default) or `ask`
   (hybrid top-5 whole passages) for both architecture questions and targeted technical lookups.
2. **Broad programmatic context**: use `context("how to structure <domain> system with <constraints>")`
   when you want synonym-expanded multi-query retrieval as structured JSON.
3. **Cite and verify**: every result carries provenance (`title`, `author`, `document_id`, `chunk_id`,
   `chunk_index`, `file_path`) — call `read_passage(document_id, chunk_index, window=1)` to inspect
   surrounding paragraphs or code before relying on a passage for a consequential decision.
4. **Trust the empty result**: when `search`/`context` return nothing for a topic, the library
   does not cover it (the similarity gate or reranker suppresses weak matches). Fall back to your
   own knowledge or the web — do not invent citations.
5. **Maintain quality**: after ingesting new books or touching retrieval settings, run `kp doctor`,
   `kp eval --gate`, and `.venv/bin/python evals/run_passage_eval.py`. The tests catch mechanical
   regressions: `.venv/bin/pytest tests -m "not db and not embedding"`.

A ready-made agent skill encapsulating this workflow is versioned at
`.zcode/skills/knowledge-palace/SKILL.md` (source of truth) — copy it to
`~/.agents/skills/knowledge-palace/SKILL.md` to activate it in every workspace.

## Architecture

```
Calibre Library ─┐                     ┌──────────────────────┐
Markdown/Text ───┼──▶ Ingest ──▶ Chunk ──▶ Embed ──▶ PostgreSQL + pgvector
                 │   (reconciling, batched & pipelined)         │
                 └─────────────────────────────────────────────┘
                                                          ┌─────┴─────┐
                                                          │  API Layer │
                                                          │ REST + GQL │
                                                          └─────┬─────┘
                                                          ┌─────┴─────┐
                                                          │  MCP Server│
                                                          └───────────┘
```

### Embedding backends

The embedding service tries backends in order of preference and uses the first that works on
your hardware. Backend selection is **model-aware**: the service reads the model's architecture
and only attempts a backend that can actually load it.

The default model is **nomic-embed-text-v1.5** (`nomic_bert` architecture). For this model:

1. **MLX** — *skipped*. `mlx-embeddings` does not implement the `nomic_bert` architecture. The
   service detects this without any network access and skips MLX rather than failing. If you
   switch to an MLX-compatible model and have `mlx-embeddings` installed, MLX will be used.
2. **ONNX Runtime** — the usual choice: the model's exported `onnx/model.onnx` graph on the CPU
   execution provider. The ONNX and PyTorch backends produce numerically identical vectors
   (differences ~1e-7), so which one ran never changes what is stored.
3. **PyTorch** (`sentence-transformers`) — universal fallback; also the MPS path on Apple
   Silicon when `device = "mps"`.

Speed is a property of your machine, and the model loads from the local Hugging Face cache
without network access once it is cached. Measure before believing any throughput number,
including any you read here.

> Note: `mlx-embeddings` requires `transformers>=5.0` while `optimum` (ONNX) requires
> `transformers<5.0`, so the two cannot coexist. MLX is therefore not offered as an installable
> extra; install it manually only if you use an MLX-compatible model and don't need ONNX.

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.14 |
| Web Framework | FastAPI |
| GraphQL | Strawberry |
| Database | PostgreSQL 16+ + pgvector (HNSW index) |
| Embeddings | nomic-embed-text-v1.5 (768-dim) via ONNX Runtime / PyTorch |
| Vector Index | pgvector HNSW (`vector_cosine_ops`) |
| EPUB | ebooklib |
| PDF | PyMuPDF (fitz) |
| MOBI/AZW/AZW3 | mobi |
| Chunking | tiktoken + semantic/heading-aware splitting, UTF-8-safe at token boundaries |
| Agent Integration | MCP (Model Context Protocol) |
| CLI | Click + Rich |
| Tests | pytest (+ pytest-asyncio), 227 tests |
| Lint / Types | ruff (clean), mypy (clean) |

## Configuration reference

See `config.toml` and the output of `kp init-config`. Config is discovered from the first
existing path: `./config.toml`,
`~/.config/knowledge-palace/config.toml`, or `~/.knowledge-palace/config.toml`. Unknown keys are
warned about (a typo such as `min_similarty` never silently keeps the default).

## Known issues & limitations

- **Embedding dimension is hardcoded to 768.** Changing `[embedding].model` to a
  different-dimension model will break inserts unless the `chunks.embedding` column, the ORM
  model and the migrations are also updated.
- **Chunking token counts use tiktoken `cl100k_base`**, an approximation rather than the nomic
  model's own tokenizer, so `max_tokens` is approximate. Chunks are never cut mid-character:
  token windows are widened to UTF-8 boundaries (verified by tests on CJK and emoji text).
- **No authentication on the API.** `serve` binds to `127.0.0.1` by default and sends no CORS
  headers unless you configure `[api].cors_origins`. Do not expose it without a reverse proxy
  that authenticates.
- **Provenance does not include section headings or exact page numbers.** The extractors join
  all PDF pages (discarding page boundaries) and the chunker records only a `section_start`
  boolean, not heading text. Provenance carries `chunk_index` + document-level fields
  (`file_path`, `format`, `calibre_id`, `page_count`). Capturing finer-grained locations
  requires extractor changes + a full re-ingest.
- **No dedicated code-snippet index.** EPUB/PDF extraction mangles code (e.g. one token per
  line), so a code index over existing chunks would surface broken, unrunnable code. Code blocks
  occasionally appear inside `context`/`search` prose chunks but are not guaranteed runnable.
- **`context` query expansion is rule-based.** Synonyms cover common SE/ML terms (25 groups;
  LoRA, finetuning, microservices, async, …); queries with no mapped terms fall back to
  mode-only fusion.
- **Formats without an extractor are skipped and named.** Calibre libraries may contain entries
  whose only format has no extractor (e.g. `ZIP` containers such as .txtz); such books are
  reported as failures with their titles, not silently dropped. AZW3/AZW are extracted via the
  `mobi` package.
- **Embedding throughput is modest on CPU, fast on Apple Silicon MPS fp16.** ONNX Runtime runs on
  `CPUExecutionProvider` (ignoring `device = "mps"`) at ~10 passages/s regardless of batch size;
  keep `batch_size = 16` or below (~3.5 GB peak RSS vs ~4.9 GB at batch 32). Use
  `.venv/bin/python scripts/embed_bench.py --batch-size 16 --n-texts 64` to benchmark your
  hardware. For bulk re-embedding, `provider = "pytorch"` with `device = "mps"` uses fp16 on Apple
  Silicon GPU and runs at **~48 passages/s** (5x faster than CPU ONNX, `0.999997` median cosine
  parity, ~4.1 GB peak RSS).
- **The bi-encoder similarity gate's margin is thin** (in-domain floor ≈ out-of-domain peak ≈
  0.72 without reranking). Enabling `[reranker]` (Stage-2 cross-encoder) widens Stage-1 recall
  to `0.62` and gates on joint query-passage scores instead, lifting passage MRR@10 from `0.401`
  to `0.511` at `0/16` negative false positives with zero re-indexing.
- **Each stdio MCP session loads its own model (~2.5 GB RAM).** Pool connections are capped at
  `pool_size=2, max_overflow=3` per MCP process, but running many simultaneous agent windows still
  multiplies model memory until a thin MCP-to-daemon proxy is introduced.

## Project layout

```
src/knowledge_palace/
├── cli.py                # Click CLI (kp ingest / search / serve / mcp / eval / doctor / reindex-embeddings)
├── config.py             # TOML config → validated dataclasses (incl. [reranker], ef_search)
├── db.py                 # SQLAlchemy models + async session management + schema convergence
├── doctor.py             # Read-only DB, pgvector, index, and embedding prefix integrity checks
├── api/                  # FastAPI REST (+ /documents/{id}/passages) + Strawberry GraphQL
├── mcp_server/           # MCP server (search, ask, read_passage, context, similar)
├── embedding/            # ONNX → PyTorch embedding service (MLX auto-detected) + version fingerprinting
├── ingest/               # Calibre bridge (read-only), file crawler, extractors, chunker, pipeline
├── retrieval/            # Query expansion, RRF fusion, optional Stage-2 CrossEncoderReranker
├── search/               # Hybrid search engine (vector + title-weighted FTS + RRF) + passage windows
├── evalharness.py        # Title-level retrieval-quality regression gate (powers `kp eval`)
└── migrations/           # SQL migrations (001–005) + advisory-locked runner applied at startup

evals/
├── cases/                # Title-level eval cases per domain (*.jsonl) + negative probes
├── passage_cases.jsonl   # 87 passage-grounded queries (gold_chunk_id + evidence) + 16 negatives
├── baselines/            # Saved title-level and passage-level baselines
├── run_eval.py           # Standalone title-level eval entry point (kp eval preferred)
├── run_passage_eval.py   # Passage-level + truncation-visibility eval runner
├── report-a.md           # Empirical retrieval evaluation report (live system & MCP visibility)
├── report-b.md           # Experiments (ef_search, gate, prefix split-brain audit, memory profile)
└── README.md             # Metrics, gates, baselines, and how to add cases

scripts/
├── embed_bench.py        # Embedding throughput & peak RSS profiler by batch size
└── setup-postgres-*.sh   # Re-runnable PostgreSQL + pgvector setup scripts

tests/                    # 227 regression tests (unit + real-DB/model integration)
```
