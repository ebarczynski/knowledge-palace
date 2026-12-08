---
name: knowledge-palace
description: Ground engineering work in the user's personal book library (Knowledge Palace) before designing or implementing. Use when starting or realizing a project, choosing an architecture or design approach, or answering domain "how do I" questions in software, C++, Rust, mobile, ML engineering, project management, or system architecture — even when the user doesn't mention the knowledge base. Also use when changing Knowledge Palace itself (retrieval, chunking, embeddings) to run its quality gate.
---

# Knowledge Palace grounding

The user runs a self-hosted knowledge base of ~350 engineering books with
hybrid retrieval, exposed as the `knowledge-palace` MCP tools (`search`, `ask`,
`read_passage`, `context`, `similar`). Answers grounded in it cite real books
from the user's own library instead of generic model memory.

This file is the source of truth, versioned in the knowledge-palace repo at
`.zcode/skills/knowledge-palace/SKILL.md`. The active user-level copy lives at
`~/.agents/skills/knowledge-palace/SKILL.md` — update both when changing this
skill.

## When to consult it

- **Project kickoff / architecture / design**: before proposing a design,
  search the library for patterns, trade-offs, and pitfalls.
- **Domain questions during implementation**: concurrency, performance,
  testing, ML pipelines, estimation, API design, etc.
- **Always** when the user asks to base decisions on their books or mentions
  Knowledge Palace.

## How

1. **Default search & Q&A**: start with `search` (default `mode: "hybrid"`,
   whole passages returned by default) or `ask(question: "...")` (hybrid
   top-5, whole passages). Hybrid combines dense vector similarity with exact
   PostgreSQL full-text search and delivers the best passage recall for both
   natural-language questions and technical symbol lookups.
   Example: `search(query: "C++ coroutine awaitable", mode: "hybrid", limit: 5)`.
2. **Broad programmatic context**: `context(query: "...", limit: 10)` expands
   query synonyms, runs semantic + keyword once per variant, fuses via
   weighted RRF, and returns structured JSON. Useful for broad topic sweeps or
   programmatic pipelines.
3. **Read surrounding context before deciding**: every hit carries `document_id`,
   `chunk_id`, `chunk_index`, `title`, `author`, and `file_path`. Call
   `read_passage(document_id: "...", chunk_index: N, window: 1)` to read
   neighboring chunks (`window` 0–5) whenever code examples, caveats, or full
   arguments span chunk boundaries.
4. **Similar passages**: `similar(text: "...", threshold: 0.7, limit: 5)` finds
   semantically close passages for a snippet or design note.
5. **Respect the empty result**: zero hits means the library doesn't cover the
   topic (the similarity gate or optional Stage-2 reranker suppresses weak
   matches). Say so and fall back to your own knowledge or the web — never
   invent a citation.

## Maintaining Knowledge Palace itself

When working in this repo (retrieval, chunking, embeddings, `ef_search`,
`min_similarity`, `[reranker]`, fusion): after changing anything
retrieval-affecting, run **both** the title-level regression gate and the
passage-level evaluation, plus `kp doctor`, and report the numbers:

```bash
.venv/bin/kp doctor --check-prefixes 40
.venv/bin/kp serve &   # if not already running
.venv/bin/kp eval --gate --show-misses --baseline evals/baselines/baseline-2026-10-26.json
.venv/bin/python evals/run_passage_eval.py
```

The gate fails on hit-rate regressions or negative probes leaking. If the
change intentionally improves quality, save dated baselines
(`--save-baseline evals/baselines/baseline-<date>.json` and
`run_passage_eval.py --json evals/baselines/passage-baseline-<date>.json`) and
update `evals/README.md`. New books that change coverage deserve new eval
cases — see `evals/README.md` ("Adding cases").

If the MCP server isn't connected in the current session, fall back to the CLI
from the repo: `.venv/bin/kp search "query" --mode hybrid`.
