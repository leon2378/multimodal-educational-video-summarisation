import json
import uuid
from pathlib import Path

import httpx
import pytest

from lecture_evals.client import ask
from lecture_evals.performance import main, measure, percentiles, processing

LECTURE = uuid.UUID(int=123)


def test_nearest_rank_includes_slow_tail() -> None:
    assert percentiles([]) == {}
    assert percentiles(list(range(100, 0, -1))) == {"p50_ms": 50, "p95_ms": 95, "p99_ms": 99}


def test_search_benchmark_counts_timeouts_and_missing_results() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.params["lecture_id"] == str(LECTURE)
        if request.url.params["q"] == "slow":
            raise httpx.ReadTimeout("timeout")
        return httpx.Response(200, json={"hits": [{}] if request.url.params["q"] == "ok" else []})

    with httpx.Client(base_url="http://api", transport=httpx.MockTransport(handle)) as client:
        rows = measure(client, LECTURE, ["ok", "missing", "slow"], "hybrid", 2, 2)
        assert [row["errors"] for row in rows] == [2, 2]
        assert all(row["p99_ms"] >= row["p50_ms"] >= 0 for row in rows)
        with pytest.raises(ValueError, match="clients"):
            measure(client, LECTURE, ["a"], "dense", 0, 1)


def test_processing_counts_wall_time_and_excludes_index() -> None:
    rows = processing(
        [
            {
                "status": "succeeded",
                "started_at": "2026-05-01T00:00:02Z",
                "finished_at": "2026-05-01T00:00:06Z",
                "stages": [{"stage": "index", "cached": False}, {"stage": "audio", "cached": True}],
                "llm_usage": {"cost_usd": 0.05},
            }
        ],
        1800,
    )
    assert rows[0]["cache"] == "warm"
    assert rows[0]["elapsed_s"] == 4
    assert rows[0]["full_cost_usd_per_video_hour"] == pytest.approx(0.1)


def test_processing_reports_llm_and_search_stages_without_adding_overlapping_times() -> None:
    run = {
        "status": "succeeded",
        "started_at": "2026-05-01T00:00:00Z",
        "finished_at": "2026-05-01T00:00:10Z",
        "stages": [
            {"stage": "asr", "cached": True, "seconds": 0.01},
            {"stage": "draft_notes", "cached": False, "seconds": 8.0},
            {"stage": "embed", "cached": False, "seconds": 7.0},
            {"stage": "index", "cached": False, "seconds": 1.0},
        ],
    }
    row = processing([run], 100)[0]
    assert row["cache"] == "mixed"
    assert row["cached_names"] == ["asr"]
    assert row["real_time_factor"] == pytest.approx(0.1)
    assert row["stage_seconds"] == {"asr": 0.01, "draft_notes": 8.0, "embed": 7.0, "index": 1.0}


def test_repeat_comparisons_use_the_same_queries_and_enforce_the_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[list[str], int, int]] = []

    def fake_measure(
        client: httpx.Client,
        lecture: uuid.UUID,
        questions: list[str],
        mode: str,
        n: int,
        rounds: int,
    ) -> list[dict[str, int]]:
        calls.append((questions, n, rounds))
        return [{"p95_ms": 10 * n, "errors": 0} for _ in range(rounds)]

    monkeypatch.setattr("lecture_evals.performance.find_lecture", lambda *args: LECTURE)
    monkeypatch.setattr("lecture_evals.performance.get", lambda *args: [])
    monkeypatch.setattr("lecture_evals.performance.measure", fake_measure)
    out = tmp_path / "sweep.json"
    args = ["--out", str(out), "--repeat-clients", "1", "8", "1", "--repeat-p95-ms", "50"]
    assert main(args) == 1
    assert [(n, rounds) for _, n, rounds in calls] == [(4, 2), (1, 1), (8, 1)]
    assert all(q == calls[0][0] for q, _, _ in calls)
    assert [r["clients"] for r in json.loads(out.read_text())["repeat_search"]] == [1, 8]


def test_stream_times_the_first_text_only() -> None:
    events = [
        {"type": "start"},
        {"type": "sources"},
        {"type": "delta", "text": " "},
        {"type": "delta", "text": "first"},
        {"type": "delta", "text": "second"},
        {"type": "done"},
    ]
    body = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
    transport = httpx.MockTransport(lambda _: httpx.Response(200, text=body))
    with httpx.Client(base_url="http://api", transport=transport) as client:
        reply = ask(client, LECTURE, "question")
    assert reply.events == events
    assert reply.first_text_ms is not None
    assert 0 <= reply.first_text_ms <= reply.elapsed_ms


def test_regression_budget_fails_when_repeats_are_slow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("lecture_evals.performance.find_lecture", lambda *args: LECTURE)
    monkeypatch.setattr("lecture_evals.performance.get", lambda *args: [])
    monkeypatch.setattr(
        "lecture_evals.performance.measure",
        lambda *args: [{"p95_ms": 200, "errors": 0}, {"p95_ms": 33, "errors": 0}],
    )
    out = tmp_path / "report.json"
    args = ["--out", str(out), "--repeat-p95-ms"]
    assert main([*args, "35"]) == 0
    assert main([*args, "30"]) == 1
    assert json.loads(out.read_text())["search"][1]["p95_ms"] == 33
