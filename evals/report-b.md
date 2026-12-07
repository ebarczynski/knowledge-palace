
## 5. Techniques and settings: what changing them does

These experiments change the index or the code path, so they ran on a copy of the live `chunks` table in a scratch PostgreSQL 17.12 with pgvector 0.8.2, using master's own code. The copy's numbers agree with the live re-run within two queries. Metric throughout: source passage in the top 10 of the default ranking for 71 grounded queries, unless stated.

| Change | Result |
|---|---|
| Search width `hnsw.ef_search` 40 (default) → 200 | Vector leg's top 10 overlaps the exact ranking 87.5% → 96.0%; source in top 10 64.8% → 66.2% |
| Rebuilding the HNSW index | 66.2%; no further gain |
| Similarity gate 0.72 → 0.70 | 64.8% → 66.2%; returns nothing 8.5% → 7.0%; out-of-library questions with results 0/16 → 0/16 |
| Similarity gate 0.68 | 67.6%; returns nothing 4.2%; but 3 of 16 out-of-library questions get results |
| OR-ing the keyword terms instead of AND | 56.3%; without a gate, all 16 out-of-library questions get results |
| `context` (multi-query fusion) instead of `hybrid` | 52.1% against 64.8%; returns nothing 19.7% against 8.5% |
| Applying the gate before the cut to 10 in `context` (tested fix) | No change: 38 of 47 either way |
| Sentence-window re-ranking of the 50 nearest passages | Source in top 5: 54.9% → 64.8%; in top 10: 66.2% → 69.0%; answer-versus-out-of-library separation (AUC) 0.840 → 0.960 |
| Collapsing adjacent overlapping passages | 7.0 → 5.2 passages per question; one question loses its only answering passage |
| Showing the 500 characters that overlap most with the query instead of the first 500 | Answer visible 9.9% → 26.8% (source passage only) |

Master's search path has no reranker, no learned query rewriting (the `context` variants come from a fixed synonym list), no parent-document retrieval and no diversity step (`src/knowledge_palace/search/engine.py`, `src/knowledge_palace/retrieval/expand.py`, `src/knowledge_palace/retrieval/fuse.py`).

**Embedding speed and memory** (master's `EmbeddingService`, ONNX on CPU, this machine):

| Batch size | Throughput | Peak memory |
|---|---|---|
| 4 | 11.1 passages/s | 2.4 GB |
| 16 | 10.1 passages/s | 3.5 GB |
| 32 (the configured value) | 10.4 passages/s | 4.9 GB |
| 64 | — | above 18 GB (stopped by my guard) |

Throughput does not depend on the batch size, so nothing is lost by keeping it at 16 or below. With `provider="auto"` the model runs on the CPU; `device="mps"` in `config.toml` has no effect.

## 6. Half of the index is embedded without the task prefix

- **What.** Master embeds passages with the prefix `search_document: ` (`src/knowledge_palace/embedding/service.py:43-44`, `:250`). The 64,277 passages from id-rank 69,985 onward (47.9% of the index) were embedded without it.
- **Evidence.** A fresh random sample of 400 passages: 218 of 218 below that rank match the prefixed embedding, 182 of 182 above it match the un-prefixed one. Adding the prefix moves an embedding noticeably (cosine between the two versions of the same text: median 0.961) and raises its similarity to the 87 evaluation queries by a median of 0.040.
- **Probable cause (inference).** `kp reindex-embeddings` walks the table in id order (`src/knowledge_palace/cli.py:165-175`); the pattern is that of a run that stopped about halfway.
- **Effect.** That half supplies 24% of the returned passages. Its source passages score 0.715 against 0.751 for the first half and reach the exact top 10 less often (57% against 72%).
- **After repair (approximation).** I re-embedded each query's 200 best candidates from that half (12,745 passages, 20% of it). Those source passages rose to 0.766 and 79%; the first half fell to 67%. The overall top-10 hit rate did not move (66.2%), the mean reciprocal rank rose from 0.400 to 0.446, and empty results fell from 7.0% to 2.8%. Expect a rebalancing towards the second half of the library, not a higher overall hit rate.

## 7. Recommendations and status

| # | Recommendation | Measured effect | Status |
|---|---|---|---|
| 1 | Restore the pgvector library for PostgreSQL 17 | Search works again | **Done**, with your approval |
| 2 | Give agents whole passages: `ask`, or `search` with `max_chars=0`; or raise `DEFAULT_MAX_CHARS` (`src/knowledge_palace/mcp_server/server.py:29`) | Answer text visible to the agent 12.7% → 69.0% with whole passages (`max_chars=0`), 63.4% with the top 5 (`ask`) | Open |
| 3 | Finish the re-embedding so the whole index carries the prefix | Second half of the library no longer handicapped; see section 6 | Open — writes to the live database, about 1.7 hours |
| 4 | Lower the gate to 0.70 (`src/knowledge_palace/config.py:104`) | +1.4 points, fewer empty results, still 0 of 16 out-of-library | Open |
| 5 | Do not route agents to `context` for answers by default | Avoids −12.7 points and 19.7% empty results | Open |
| 6 | Call `warm_up()` in `run_mcp_server` (`server.py:298`) | Removes the 2.45 s first-call penalty | Open |
| 7 | Keep the embedding batch size at 16 or below | Same speed, 3.5 GB instead of 4.9 GB peak memory | Open |
| 8 | Filter publisher front and back matter at ingestion | 1,559 passages (1.2%), 9 of 468 returned passages | Open |
| 9 | Finer retrieval units (sentence windows or smaller chunks) | Largest retrieval gain measured: +9.9 points in the top 5 | Later — expensive on this CPU path |

## 8. Method, corrections and limits

**Method.** The live index was copied by reading the database files read-only; the copy was validated by re-embedding samples. Experiments in sections 5 and 6 ran on the copy; sections 2, 3 and 4 used the live system. Scratch code and results are in `/tmp/kp-eval`.

**Why the API skips one startup step.** `kp serve` calls `create_tables()` at startup (`src/knowledge_palace/api/app.py:64`). On the live database that would create the migration bookkeeping table and record the four migrations (the schema itself is already up to date). `/tmp/kp-eval/scripts/serve_readonly.py` starts the same application without that call. When you run `kp serve` yourself, the table is created; the migrations are written to be no-ops on an up-to-date database.

**Corrections made during the evaluation.**

- Two diagnostic scripts treated the copied rows as id-ordered; they are in heap order. The figures on the two halves of the index were recomputed; the boundary is id-rank 69,985, not the 70,016 I first recorded.
- My first relevance grades looked only at the first ~290 characters of each passage and were too harsh. Every passage graded 0 or 1 was re-examined; the figures above are the corrected ones.
- The 16 out-of-library questions carried a stray `n01|` prefix in their text. Fixed, and the result re-checked live: still 0 of 16.
- I expected the gate order in `context` to explain its losses; a direct test showed no effect.

**Not done.**

- The LLM-judged metrics (pooled recall and nDCG with confidence intervals) and the blind end-to-end answering test. The grader and answerer agents failed on the account usage limit. A partial, ungraded run on 10 of 30 questions showed the model answering all 6 out-of-library questions without retrieval and abstaining on all 6 with each tool's output.
- The `similar` endpoint, the `source`/`author` filters and the GraphQL API were not evaluated.
- Whether finer chunks at ingestion give the same gain as sentence-window re-ranking was not measured.

**Limits.**

- I wrote the query set myself; the questions may suit this embedding model better than real agent questions.
- The grades come from one judge who knew the configuration.
- The after-repair numbers use exact cosine and cover 20% of the affected region; they understate how much that half would appear in results.
- The evaluation cannot say how an agent behaves; it measures what the tools return.

**Incident.** One of my background jobs reached 60 GB of memory and filled most of the swap for about a minute (embedding batch size 64 with four parallel workers). I stopped it; both databases stayed up. The later re-embedding ran with a memory guard and peaked at 6.75 GB.

## 9. Files

All under `/tmp/kp-eval`, which is wiped on reboot:

| Path | Content |
|---|---|
| `scripts/live_recheck.py` | Runs the whole query set against the live API and prints the section 3 table |
| `scripts/live_examples.py` | Prints the section 4 examples |
| `scripts/serve_readonly.py` | Starts the API without the startup schema step |
| `scripts/gold_metrics.py`, `ann_check.py`, `window_analyze.py`, `context_reorder.py` | Section 5 experiments |
| `scripts/repair_embed.py`, `repair_analyze.py`, `find_boundary.py`, `verify_prefix_sample.py` | Section 6 |
| `scripts/embed_memprofile.py` | Batch-size table in section 5 |
| `scripts/my_grades_score.py`, `reskim.py` | Relevance grades |
| `eval/live-run.json`, `eval/live-run-summary.json` | Raw live outputs and summary |
| `eval/queries.jsonl`, `eval/queries_src.py` | The query set |
| `eval/mygrades.txt`, `eval/mygrades-scores.txt` | Grades and their scores |
| `eval/repair-analysis.txt`, `eval/gold-metrics.json`, `eval/window-rerank.json`, `eval/context-reorder.json` | Experiment outputs |
| `pg/lib/postgresql/vector.dylib`, `build/pgvector-0.8.2/` | The pgvector 0.8.2 build and its source |
