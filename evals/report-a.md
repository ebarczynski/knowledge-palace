# Knowledge Palace: retrieval evaluation with worked examples

*Date:* 6 December 2026 · *Code:* master @ `3e69741` · *Data:* the live database (357 documents, 134,261 passages)

## 1. What was done today

- **Search was down.** Every MCP call that reads `chunks` failed with `could not access file "$libdir/vector"`. The server is PostgreSQL 17.12, but Homebrew's pgvector 0.8.7_1 installs libraries for PostgreSQL 18 and 19 only.
- **Fixed with your approval.** A PostgreSQL 17 build of pgvector 0.8.2 — the version recorded in the database — is now at `/opt/homebrew/lib/postgresql@17/vector.dylib` (SHA-256 `ef7eef37…46`, 186,304 bytes). Verified afterwards on the live database: vector operators work, the MCP `search` tool returns results, and the HTTP API answers queries. No server restart was needed.
- **Nothing else on the live system was changed.** The API started for this report skips its one startup schema step (section 8 says why).

## 2. Try it yourself

The API is running on this machine only, at `http://127.0.0.1:8080` (start at `/docs`; the bare address has no page). There is no login: anyone who can reach this Mac's loopback interface can read the library.

| What | Where |
|---|---|
| Interactive test page: pick a request, click **Try it out**, edit `q`, click **Execute** | http://127.0.0.1:8080/docs |
| GraphiQL | http://127.0.0.1:8080/graphql |
| Search, default mode (`hybrid`) | http://127.0.0.1:8080/api/v1/search?q=Kotlin+secondary+constructor&mode=hybrid&limit=10 |
| Vector search only | http://127.0.0.1:8080/api/v1/search?q=Kotlin+secondary+constructor&mode=semantic&limit=10 |
| Full-text search only | http://127.0.0.1:8080/api/v1/search?q=Kotlin+secondary+constructor&mode=keyword&limit=10 |
| Multi-query context tool | http://127.0.0.1:8080/api/v1/context?q=Kotlin+secondary+constructor&limit=10 |
| Passages similar to a text | http://127.0.0.1:8080/api/v1/similar?text=Reciprocal+rank+fusion+combines+several+rankings+into+one&limit=5 |
| List the documents | http://127.0.0.1:8080/api/v1/documents?limit=20 |

Parameters of `/api/v1/search`: `q` (required, up to 2,000 characters), `mode` = `hybrid` (default), `semantic` or `keyword`; `limit` 1–100 (default 10); `source` = `calibre` or `file`; `author` (case-insensitive substring).

Two things differ from what an agent gets through the MCP server:

- The API returns whole passages (median about 2,200 characters) together with the full-text `highlights`. The MCP `search` tool returns only the first 500 characters of each passage and no highlights.
- `/api/v1/context` accepts `max_variants` (default 6).

Process: PID 48986, log `/tmp/kp-eval/out/api-readonly.log`. Stop it with `kill 48986`. Start it again with:

```
cd /tmp/kp-eval/run && /Users/macbook/Documents/knowledge-palace/.venv/bin/python \
  /tmp/kp-eval/scripts/serve_readonly.py /Users/macbook/Documents/knowledge-palace/config.toml
```

Or start it the standard way, which gives the same address: `cd /Users/macbook/Documents/knowledge-palace && .venv/bin/kp serve`. That also creates the migration bookkeeping table described in section 8.

## 3. Results on the live system

**Query set.** 71 grounded queries — 57 questions, each written from a randomly sampled passage, plus 14 keyword-style variants of them — and 16 questions on topics no book in the library covers. The “source passage” of a question is the passage it was written from; its text contains the answer, so “is it retrieved” needs no judge. Every number in this section comes from calling the live endpoint after the fix (`scripts/live_recheck.py`).

| Mode | Source in top 5 | Source in top 10 | Mean reciprocal rank | Returns nothing | Passages per query | Answer within first 500 chars | Answer anywhere in the results | Out-of-library questions with results | Median latency |
|---|---|---|---|---|---|---|---|---|---|
| `hybrid` (default) | 59.2% | 66.2% | 0.401 | 5/71 | 6.59 | 9/71 | 49/71 | 0/16 | 58 ms |
| `semantic` | 47.9% | 53.5% | 0.338 | 13/71 | 6.13 | 9/71 | 40/71 | 0/16 | 12 ms |
| `keyword` | 14.1% | 15.5% | 0.114 | 46/71 | 1.10 | 0/71 | 11/71 | 0/16 | 2 ms |
| `context` | 47.9% | 53.5% | 0.316 | 13/71 | 6.10 | 9/71 | 40/71 | 0/16 | 35 ms |

How to read it:

- **Refusal is solid.** None of the 16 out-of-library questions gets a single passage in any mode.
- **The default finds the right passage two times in three.** It is in the top 10 for 37 of the 57 questions (16 get other passages, 4 get nothing) and for 10 of the 14 keyword variants. An exact search over all 134,261 passages puts the source in the top 10 for 66% of grounded queries, so the default mode is at that ceiling.
- **The keyword leg works only for keywords.** It returns nothing for 44 of the 57 natural-language questions, because it requires every word to appear. For the 14 keyword variants it finds the source passage 9 times; the vector leg finds it 2 times. For natural-language questions the default mode adds nothing over `semantic` (37 against 36).
- **`context` is the weakest tool for answers.** It never finds a source passage that the default mode misses, loses 9 that the default finds, returns nothing for 13 queries, and needs 2–7 embedding calls per request (median 3).
- **The clip is the largest single loss.** The answer text sits within the first 500 characters of a returned passage for 9 of 71 queries; somewhere in the returned passages it is there for 49.

**What an agent receives through MCP.** Measured on the copy of the index with master's own tool code (`scripts/measure_tools.py`):

| MCP tool call | Passages | Median output | Median latency | Returns nothing (grounded) |
|---|---|---|---|---|
| `search` (default) | 6.6 | 2,181 tokens | 13 ms | 5/71 |
| `search`, `max_chars=0` | 6.6 | 5,180 tokens | 11 ms | 5/71 |
| `ask` (top 5, whole passages) | 3.9 | 2,710 tokens | 11 ms | 5/71 |
| `context` | 6.1 | 4,645 tokens | 32 ms | 13/71 |

On the live system the answer text is somewhere in the top 5 of the default ranking for 45 of 71 grounded queries (63.4%), against 9 of 71 (12.7%) inside the default 500-character clip. The first call in each MCP process also pays a 2.45 s model load.

**Relevance grades.** I graded every passage returned for 24 randomly sampled questions (169 passages; one judge, not blind). For the default ranking: 74.6% of passages are on-topic (95% range 64–86%), 30.2% answer the question, 18 of 24 questions get at least one answering passage, and it is the first result for 13 of them. Passages at ranks 6–10 answer 16% of the time.

