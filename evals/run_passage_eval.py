"""Passage-level retrieval evaluation against a live Knowledge Palace API.

Evaluates grounded question + keyword-variant queries (each carrying a known
``gold_chunk_id`` and verbatim ``evidence`` substring) plus out-of-library
negative probes. Unlike the title-level regression gate (``kp eval``), this
script checks whether the exact answering passage is retrieved and whether its
evidence survives truncation.

Usage::

    .venv/bin/python evals/run_passage_eval.py
    .venv/bin/python evals/run_passage_eval.py --api http://127.0.0.1:8080 --json evals/baselines/passage-baseline.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import tomllib
from pathlib import Path

import httpx

DEFAULT_API = "http://127.0.0.1:8080"
DEFAULT_CASES = Path(__file__).resolve().parent / "passage_cases.jsonl"
SEARCH_MODES = ("hybrid", "semantic", "keyword")
ALL_MODES = (*SEARCH_MODES, "context")


def _norm(text: str) -> str:
    return " ".join(text.split())


def _default_api() -> str:
    cfg_path = Path("config.toml")
    if cfg_path.exists():
        try:
            api = tomllib.loads(cfg_path.read_text(encoding="utf-8")).get("api", {})
            return f"http://{api.get('host', '127.0.0.1')}:{api.get('port', 8080)}"
        except tomllib.TOMLDecodeError:
            pass
    return DEFAULT_API


def load_queries(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def run_eval(
    api: str, queries: list[dict], modes: tuple[str, ...], limit: int
) -> tuple[list[dict], dict[str, list[float]]]:
    base = api.rstrip("/")
    rows: list[dict] = []
    latency: dict[str, list[float]] = {m: [] for m in modes}

    with httpx.Client(timeout=httpx.Timeout(120.0)) as client:
        for i, q in enumerate(queries, 1):
            row: dict = {
                "id": q["id"],
                "group": q["group"],
                "kind": q["kind"],
                "style": q["style"],
                "query": q["query"],
                "modes": {},
            }
            for mode in modes:
                t0 = time.perf_counter()
                if mode == "context":
                    resp = client.get(f"{base}/api/v1/context", params={"q": q["query"], "limit": limit})
                else:
                    resp = client.get(
                        f"{base}/api/v1/search",
                        params={"q": q["query"], "mode": mode, "limit": limit},
                    )
                ms = (time.perf_counter() - t0) * 1000.0
                if resp.status_code != 200:
                    raise SystemExit(f"API error {resp.status_code} on {q['id']} ({mode}): {resp.text[:200]}")
                row["modes"][mode] = resp.json()["results"]
                latency[mode].append(ms)
            rows.append(row)
            if i % 20 == 0 or i == len(queries):
                print(f"  progress: {i}/{len(queries)}", file=sys.stderr, flush=True)

    return rows, latency


def summarize(
    queries: list[dict],
    rows: list[dict],
    latency: dict[str, list[float]],
    modes: tuple[str, ...],
    clip_chars: int = 500,
) -> dict:
    sources = {r["group"]: r for r in queries if r.get("gold_chunk_id")}
    pos = [r for r in rows if r["kind"] == "positive"]
    neg = [r for r in rows if r["kind"] == "negative"]
    n_pos = len(pos)
    n_neg = len(neg)

    print(
        f"\nPassage eval: {n_pos} grounded queries "
        f"({sum(r['style'] == 'question' for r in pos)} questions + "
        f"{sum(r['style'] == 'keywords' for r in pos)} keyword variants) "
        f"and {n_neg} out-of-library negatives"
    )
    header = (
        f"{'mode':<10s} {'top-5':>7s} {'top-10':>8s} {'MRR@10':>7s} "
        f"{'empty':>8s} {'hits/q':>7s} {f'in {clip_chars}ch':>9s} "
        f"{'anywhere':>9s} {'neg FP':>8s} {'p50 ms':>7s}"
    )
    print(header)
    print("-" * len(header))

    summary: dict[str, dict] = {}
    for mode in modes:
        h5 = h10 = empty = nres = clip = whole = 0
        mrr = 0.0
        for r in pos:
            hits = r["modes"][mode]
            ids = [x["chunk_id"] for x in hits]
            gold = sources[r["group"]]["gold_chunk_id"]
            ev = _norm(sources[r["group"]]["evidence"])
            nres += len(hits)
            empty += int(not hits)
            if gold in ids:
                rank = ids.index(gold) + 1
                h5 += int(rank <= 5)
                h10 += int(rank <= 10)
                mrr += 1.0 / rank
            clip += int(any(ev in _norm(x["content"])[:clip_chars] for x in hits))
            whole += int(any(ev in _norm(x["content"]) for x in hits))
        fp = sum(1 for r in neg if r["modes"][mode])
        lats = sorted(latency[mode])
        p50 = lats[len(lats) // 2] if lats else 0.0
        summary[mode] = {
            "hit5": h5 / n_pos if n_pos else 0.0,
            "hit10": h10 / n_pos if n_pos else 0.0,
            "mrr10": mrr / n_pos if n_pos else 0.0,
            "empty": empty,
            "n_pos": n_pos,
            "results_per_query": nres / n_pos if n_pos else 0.0,
            "answer_in_clip": clip,
            "answer_anywhere": whole,
            "neg_fp": fp,
            "n_neg": n_neg,
            "p50_ms": round(p50, 1),
        }
        print(
            f"{mode:<10s} {h5 / n_pos:7.1%} {h10 / n_pos:8.1%} {mrr / n_pos:7.3f} "
            f"{empty:4d}/{n_pos:<3d} {nres / n_pos:7.2f} {clip:5d}/{n_pos:<3d} "
            f"{whole:5d}/{n_pos:<3d} {fp:4d}/{n_neg:<3d} {p50:7.1f}"
        )

    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run passage-level retrieval eval against Knowledge Palace API.")
    parser.add_argument("--api", default=None, help=f"API base URL (default: config.toml or {DEFAULT_API})")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES, help="Path to passage_cases.jsonl")
    parser.add_argument("--modes", default=",".join(ALL_MODES), help="Comma-separated modes")
    parser.add_argument("--limit", type=int, default=10, help="Result limit per query")
    parser.add_argument("--clip-chars", type=int, default=500, help="Clip width to measure head-clip visibility")
    parser.add_argument("--json", dest="json_out", type=Path, default=None, help="Write summary JSON here")
    parser.add_argument("--raw-out", type=Path, default=None, help="Write full per-query outputs JSON here")
    args = parser.parse_args(argv)

    modes = tuple(m.strip() for m in args.modes.split(",") if m.strip())
    for m in modes:
        if m not in ALL_MODES:
            parser.error(f"unknown mode {m!r}; choose from {', '.join(ALL_MODES)}")

    api = args.api or _default_api()
    queries = load_queries(args.cases)
    rows, latency = run_eval(api, queries, modes, args.limit)
    summary = summarize(queries, rows, latency, modes, clip_chars=args.clip_chars)

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"\nSummary saved -> {args.json_out}")
    if args.raw_out:
        args.raw_out.parent.mkdir(parents=True, exist_ok=True)
        args.raw_out.write_text(json.dumps(rows), encoding="utf-8")
        print(f"Raw outputs saved -> {args.raw_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
