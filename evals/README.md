# Retrieval Quality Eval

Knowledge Palace uses **two complementary evaluation suites** against a live
`kp serve` instance, plus a read-only index integrity check (`kp doctor`):

1. **Title-level regression gate (`kp eval` / `evals/cases/*.jsonl`)** — 59
   cases checking whether an expected book appears in top-k and whether
   out-of-domain probes stay empty. Fast CI-style regression gate.
2. **Passage-level & visibility eval (`evals/run_passage_eval.py` /
   `evals/passage_cases.jsonl`)** — 87 cases (71 grounded questions/keyword
   variants with exact `gold_chunk_id` + verbatim `evidence` spans, plus 16
   out-of-library negatives). Measures whether the *exact answering passage*
   ranks in top-5/top-10 and survives truncation.

Use both whenever you change anything that affects retrieval — chunking, the
embedding model, task prefixes, `min_similarity`, `ef_search`, `[reranker]`,
hybrid weights, fusion, or the extraction pipeline — and re-baseline when the
change is intentional. See `evals/report-a.md` and `evals/report-b.md` for the
full empirical audit that motivated the passage-level suite and recent fixes.

This eval and the `tests/` suite divide the work: the tests prove mechanics
(chunk boundaries, fusion arithmetic, schema shape, sync behaviour, API
contracts) against a scratch database; this eval measures whether retrieval is
actually *good* against the live library, which the tests cannot assert.

## Domains covered

| File | Domain | Cases |
|------|--------|-------|
| `cases/software.jsonl` | General software engineering (git, testing, CI, algorithms, readability) | 8 |
| `cases/cpp.jsonl` | C++ (concurrency, memory, CMake, patterns, performance, templates, coroutines) | 8 |
| `cases/rust.jsonl` | Rust (async, web, lifetimes, CLI, polyglot) | 6 |
| `cases/mobile.jsonl` | Mobile (SwiftUI, Swift 6, Kotlin/Android, on-device ML) | 6 |
| `cases/ml-engineering.jsonl` | ML engineering (LLM fine-tuning, RAG, MLOps, serving, data hygiene, A/B) | 8 |
| `cases/project-management.jsonl` | Project/program management (agile, estimation, strategy, OSS governance) | 7 |
| `cases/architecture.jsonl` | Architecture & design (microservices, DDD, hexagonal, APIs, ADRs, teams) | 8 |
| `cases/negatives.jsonl` | Negative probes (topics absent from the library — must return nothing) | 8 |

Cases are grounded in books actually present in the library; each `accept`
fragment is a case-insensitive substring of an expected source title.

## Running

The server must be live (`kp serve`):

```bash
kp eval                                    # full report: hit@5, MRR, latency per domain × mode
kp eval --gate                             # exit 1 on quality thresholds or baseline regressions
kp eval --gate --baseline evals/baselines/baseline-2026-10-26.json
kp eval --domains cpp,rust                 # subset
kp eval --show-misses                      # list cases with no acceptable source in top-k
kp eval --save-baseline evals/baselines/baseline-<date>.json
```

The standalone wrapper works without the CLI:

```bash
.venv/bin/python evals/run_eval.py --gate --show-misses
```

Run the passage-level evaluation:

```bash
.venv/bin/python evals/run_passage_eval.py
.venv/bin/python evals/run_passage_eval.py --json evals/baselines/passage-baseline-<date>.json
```

Verify index integrity (pgvector, indexes, NULL vectors, prefix consistency):

```bash
.venv/bin/kp doctor --check-prefixes 40
```

## What is measured

- **Hit@k** — fraction of cases where at least one acceptable source appears in
  the top-k results (per domain, per mode: `semantic`, `hybrid`, `context`).
- **MRR@k** — mean reciprocal rank of the first acceptable source.
- **Recall@k** — of the acceptable sources that were returned at all, the
  fraction surfaced within top-k.
- **Negative false positives** — negative probes must return zero results in
  semantic and context mode. This guards the `min_similarity` gate: when the
  gate is lowered or disabled, out-of-domain queries start leaking junk and the
  eval fails.
- **Latency p50** per mode.

## Gate defaults

| Check | Threshold |
|-------|-----------|
| Overall hit@5 (context) | ≥ 0.75 |
| Every domain hit@5 (context) | ≥ 0.50 |
| Negative FP (semantic, context) | 0 |
| Drop vs `--baseline` (any hit@k) | ≤ 0.05 absolute |

Tighten as retrieval improves; the point is to make quality regressions loud,
not to certify perfection.

## Baseline (2026-10-26, nomic-embed-text-v1.5, min_similarity 0.72)

Overall hit@5: 0.86 semantic / 0.86 hybrid / 0.84 context; negatives clean;
p50 ≈ 25 ms (search) / 70 ms (context). Known gaps (tracked, intentional
pressure cases — do not "fix" by loosening accept lists):

- `cpp-cache-misses`, `cpp-pimpl-idiom` — the canonical C++ performance /
  pattern books rank below the similarity gate (top-1 ungated ≈ 0.70).
- `ml-ab-ranking`, `ml-embedding-serving` — *Experimentation for Engineers* /
  *AI-Powered Search* cover these but rank below gate or below noise.
- `rust-async-shared-state` — *Asynchronous Programming in Rust* has the
  content (14 Arc/Mutex chunks) but scores ≈ 0.70 vs gate 0.72.
- `sw-ci-pipeline`, `sw-git-revert` — correct books surface at rank 6+, not top-5.

### The precision/recall dial, quantified

The calibration note in the main README says in-domain similarity bottoms
around 0.72 while out-of-domain probes peak around 0.718 — razor thin. The eval
measures what that costs: 3 of 51 positive queries (0.70–0.71 top-1) are
suppressed entirely by the gate. Lowering `min_similarity` to ~0.70 would
rescue them; the negative probes in this eval tell you immediately whether the
lowered gate still keeps "wine tasting" and "Formula 1" queries clean. Run
`kp eval --gate` after any such change and compare before/after.

### Passage-level eval & measured progression (2026-12-07)

`evals/passage_cases.jsonl` holds **87 cases**: 57 natural-language questions
written from sampled passages, 14 keyword-style variants of them (each linked
to its `gold_chunk_id` and verbatim `evidence` substring), and 16
out-of-library negative probes.

Measured against the live 134,261-chunk index (before and after repairing the
64,277 unprefixed chunks on PyTorch MPS fp16 so `kp doctor` reports `40/40`
prefixed and `134,261/134,261` version-stamped):

| Configuration | Mode | Top-5 | Top-10 | MRR@10 | Empty | Answer visible (default MCP) | Answer anywhere | Neg FP | p50 ms |
|---|---|---|---|---|---|---|---|---|---|
| **Baseline** (`3e69741`, 47.9% unprefixed, `ef_search=40`, 500ch clip) | `hybrid` | 59.2% | 66.2% | 0.401 | 5/71 | **9/71 (12.7%)** | 49/71 | 0/16 | 13.7 |
| | `context` | 47.9% | 53.5% | 0.316 | 13/71 | 40/71 (56.3%) | 40/71 | 0/16 | 33.6 |
| **Step 2–3** *(pre-repair, `DEFAULT_MAX_CHARS=0`, `ef_search=150`, fixed `context`)* | `hybrid` | 57.7% | 66.2% | 0.400 | 5/71 | **49/71 (69.0%)** | 49/71 | 0/16 | 16.6 |
| | `context` | 56.3% | 62.0% | 0.379 | 7/71 | 46/71 (64.8%) | 46/71 | 0/16 | 13.9 |
| **Post-repair** *(100% prefixed index, reranker off)* | `hybrid` | 57.7% | 66.2% | **0.446** | **2/71** | **50/71 (70.4%)** | **50/71** | 0/16 | 17.1 |
| | `context` | **59.2%** | **66.2%** | **0.454** | **2/71** | **50/71 (70.4%)** | **50/71** | 0/16 | **15.1** |
| **Post-repair + `[reranker]`** *(MPS fp16, `ms-marco-MiniLM-L-6-v2`, `min_score=0.0`, `stage1=0.62`)* | `hybrid` | **66.2%** | **71.8%** | **0.521** | **1/71** | **53/71 (74.6%)** | **53/71** | **0/16** | **148.4** |
| | `context` | **66.2%** | **71.8%** | **0.521** | **1/71** | **53/71 (74.6%)** | **53/71** | **0/16** | **147.5** |

Title-level `kp eval` (k=5, 59 cases):
- **Baseline (`2026-10-26`)**: `0.86` semantic (MRR `0.70`) / `0.86` hybrid (MRR `0.68`) / `0.84` context (MRR `0.67`), `0.00` neg FP, context p50 `69 ms`.
- **Post-repair (reranker off)**: `0.86` semantic (MRR `0.72`) / `0.86` hybrid (MRR `0.69`) / `0.86` context (MRR `0.72`), context p50 `29 ms`. Note: once the second half of the index carries prefixes (+0.040 cosine), the top negative probe reaches `0.723` at `ef_search = 150`, so `config.toml` sets `min_similarity = 0.725` for non-reranker mode.
- **Post-repair + `[reranker].enabled = true` (MPS fp16, `min_score = 0.0`)**: **`0.88` hybrid (MRR `0.75`)** / **`0.88` context (MRR `0.75`)**, **`0.00` neg FP** (`ml-engineering` `1.00`, `rust` `1.00`, `mobile` `1.00` / MRR `1.00`, `cpp` `0.88`).

Key takeaways:
1. Dropping the default 500-character MCP clip (`DEFAULT_MAX_CHARS = 0`) raised
   agent-visible answers from **12.7% → 69.0%** with zero retrieval changes.
2. Repairing the 64,277 unprefixed chunks lifted non-reranker MRR@10 from
   **0.401 → 0.446** (`hybrid`) and **0.316 → 0.454** (`context`), and cut
   empty grounded queries to **2/71**.
3. Enabling `[reranker]` on Apple Silicon MPS fp16 adds only **~130 ms**
   (`148 ms` p50 total vs `428 ms` on CPU ONNX), breaks the exact bi-encoder
   ceiling (**71.8%** top-10, **0.521** MRR@10, **1/71** empty), and stays
   **0/16** and **0/8** clean on negative probes without depending on the
   razor-thin `0.725` cosine margin.

Saved passage-level snapshots:
- Pre-fix baseline: `evals/baselines/passage-baseline-2026-12-07.json`
- Post-repair baseline (reranker off): `evals/baselines/passage-repaired-2026-12-07.json`

## Adding cases

For title-level regression cases (`evals/cases/*.jsonl`):

1. Pick a real, recurring question from your ZCode sessions (the eval should
   mirror what agents actually ask).
2. Confirm which library books genuinely answer it (`psql ... WHERE content
   ILIKE '%term%'`, or `kp search`).
3. Add one JSONL line: `id`, `domain`, `query`, `accept` (title fragments),
   optional `note`.
4. Run `kp eval --show-misses --domains <domain>`; if the case misses, decide
   honestly whether it's a bad expectation (fix `accept`) or a retrieval gap
   (keep it — that's the point).
5. If overall metrics legitimately improved, `--save-baseline` with a new date.
