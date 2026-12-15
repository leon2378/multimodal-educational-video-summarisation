"""Exercise a prepared local lecture through the search API, without invoking a chat model."""

import argparse
import json
import math
import time
import uuid
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

from lecture_evals.client import find_lecture, get
from lecture_evals.golden import GoldenSet


def percentiles(values: Sequence[float]) -> dict[str, float]:
    """Nearest ranks, including the slowest sample for small p99 sets."""
    ordered = sorted(values)
    if not ordered:
        return {}
    return {
        f"p{p}_ms": round(ordered[math.ceil(len(ordered) * p / 100) - 1], 2) for p in (50, 95, 99)
    }


def processing(runs: list[dict[str, Any]], duration_s: float) -> list[dict[str, Any]]:
    """Use wall time, since transcription and slide processing overlap."""
    rows = []
    for run in runs:
        if run["status"] != "succeeded" or not run["finished_at"]:
            continue
        stages = [s for s in run["stages"] if s["stage"] not in {"index", "fetch", "save"}]
        hits = sum(s["cached"] for s in stages)
        elapsed = datetime.fromisoformat(run["finished_at"]) - datetime.fromisoformat(
            run["started_at"]
        )
        cost = (run.get("llm_usage") or {}).get("cost_usd")
        rows.append(
            {
                "started_at": run["started_at"],
                "cache": "cold" if not hits else "warm" if hits == len(stages) else "mixed",
                "elapsed_s": round(elapsed.total_seconds(), 2),
                "real_time_factor": elapsed.total_seconds() / duration_s if duration_s else None,
                # Include the LLM and indexing stages, even when they overlap. Never sum these.
                "stage_seconds": {
                    s["stage"]: round(s["seconds"], 3) for s in run["stages"] if "seconds" in s
                },
                "cached_names": [s["stage"] for s in stages if s["cached"]],
                "cached_stages": hits,
                "stages": len(stages),
                "full_cost_usd_per_video_hour": cost * 3600 / duration_s
                if cost is not None and duration_s
                else None,
            }
        )
    return rows


def measure(
    client: httpx.Client,
    lecture_id: uuid.UUID,
    questions: Sequence[str],
    mode: str,
    workers: int,
    rounds: int,
) -> list[dict[str, Any]]:
    """Run a complete pass before repeating. Each worker has at most one request in flight."""
    if not questions or not 1 <= workers <= 32 or rounds < 1:
        raise ValueError("Need questions, 1-32 clients and at least one round")

    def query(question: str) -> float | None:
        start = time.perf_counter()
        try:
            data = get(
                client, "/v1/search", {"q": question, "mode": mode, "lecture_id": str(lecture_id)}
            )
            if not data["hits"]:
                return None
        except (httpx.HTTPError, KeyError, ValueError, TypeError):
            return None
        return (time.perf_counter() - start) * 1000

    rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for number in range(1, rounds + 1):
            started = time.perf_counter()
            times = [t for t in pool.map(query, questions) if t is not None]
            elapsed = time.perf_counter() - started
            rows.append(
                {
                    "round": number,
                    "requests": len(questions),
                    "errors": len(questions) - len(times),
                    "successful_per_s": round(len(times) / max(elapsed, 1e-9), 2),
                    **percentiles(times),
                }
            )
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-url", default="http://localhost:8000")
    parser.add_argument(
        "--golden", type=Path, default=Path("evals/datasets/golden-qa/mit-6.0001-lecture-10.json")
    )
    parser.add_argument("--mode", choices=("dense", "bm25", "hybrid", "rerank"), default="hybrid")
    parser.add_argument("--clients", type=int, default=4)
    parser.add_argument(
        "--repeat-clients",
        nargs="+",
        type=int,
        default=[],
        metavar="N",
        help="After the main workload, repeat the same queries once per additional client count",
    )
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument(
        "--repeat-p95-ms", type=float, help="Fail if any repeat exceeds this budget"
    )
    parser.add_argument("--out", type=Path, default=Path("data/evals/performance.json"))
    args = parser.parse_args(argv)
    if (
        not all(1 <= n <= 32 for n in [args.clients, *args.repeat_clients])
        or not 1 <= args.rounds <= 100
    ):
        parser.error("use 1-32 clients and 1-100 rounds")
    if args.repeat_p95_ms is not None and (
        args.rounds < 2 or not math.isfinite(args.repeat_p95_ms) or args.repeat_p95_ms <= 0
    ):
        parser.error("a positive repeat budget needs at least two rounds")
    golden = GoldenSet.load(args.golden)
    # Different wording from the quality suite so it hasn't already primed these queries.
    questions = [f"In this lecture, {q.question}" for q in golden.retrieval_questions]
    with httpx.Client(base_url=args.api_url, timeout=90) as client:
        lecture = find_lecture(client, golden.lecture)
        runs = get(client, f"/v1/lectures/{lecture}/runs")
        rows = measure(client, lecture, questions, args.mode, args.clients, args.rounds)
        comparisons = [
            {"clients": n, **measure(client, lecture, questions, args.mode, n, 1)[0]}
            for n in dict.fromkeys(args.repeat_clients)
        ]
    timings = processing(runs, golden.lecture.duration_s)
    report = {
        "video_sha256": golden.lecture.video_sha256,
        "mode": args.mode,
        "clients": args.clients,
        "search": rows,
        "repeat_search": comparisons,
        "processing": timings,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if timings:
        latest = max(timings, key=lambda run: datetime.fromisoformat(run["started_at"]))
        print(f"### Latest processing run ({latest['cache']} cache)\n")
        print(f"Wall time {latest['elapsed_s']} s. Concurrent stages overlap.\n")
        print("| Stage | Seconds | Cached |\n|---|---|---|")
        for stage, seconds in latest["stage_seconds"].items():
            print(f"| {stage} | {seconds} | {stage in latest['cached_names']} |")
        print()
    print(f"### Search performance ({args.mode})\n")
    print("| Clients | Pass | Requests | Errors | p50 ms | p95 ms | p99 ms | Successful/s |")
    print("|---|---|---|---|---|---|---|---|")
    for row in [*rows, *comparisons]:
        print(
            f"| {row.get('clients', args.clients)} | "
            + " | ".join(
                "repeat" if key == "round" and "clients" in row else str(row.get(key, "-"))
                for key in (
                    "round",
                    "requests",
                    "errors",
                    "p50_ms",
                    "p95_ms",
                    "p99_ms",
                    "successful_per_s",
                )
            )
            + " |"
        )
    return int(
        any(row["errors"] for row in [*rows, *comparisons])
        or (
            args.repeat_p95_ms is not None
            and any(row["p95_ms"] > args.repeat_p95_ms for row in [*rows[1:], *comparisons])
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
