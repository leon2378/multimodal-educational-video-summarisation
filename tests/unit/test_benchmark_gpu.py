import json
import sys
from importlib import import_module
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import pytest

gpu = import_module("scripts.benchmark_gpu")


def test_metadata_check_uses_header_and_hides_provider_details() -> None:
    with patch("http.client.HTTPSConnection") as connect:
        conn = connect.return_value
        response = conn.getresponse.return_value
        response.status = 403
        response.read.return_value = b"PERMISSION_DENIED: sample-key, private prompt"
        with pytest.raises(gpu.CheckFailed, match=r"HTTP 403.*access denied") as error:
            gpu.check_gemini("sample-key")
        assert "sample-key" not in str(error.value)
        assert "private prompt" not in str(error.value)
        conn.request.assert_called_once_with(
            "GET", f"/v1beta/models/{gpu.GEMINI_MODEL}", headers={"x-goog-api-key": "sample-key"}
        )
        conn.close.assert_called_once()
        response.status = 200
        response.read.return_value = b'{"name":"models/other"}'
        with pytest.raises(gpu.CheckFailed, match="requested model"):
            gpu.check_gemini("sample-key")


def test_diagnostics_only_keep_known_timings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(gpu, "ROOT", tmp_path)
    stages = [
        {"stage": "save", "seconds": 1.5, "details": "private prompt"},
        {"stage": "private prompt", "seconds": 2},
        {"stage": "asr", "seconds": "private prompt"},
    ]
    reason = gpu.classify_error("CUDA out of memory: private prompt")
    gpu.record_failure("test", "processing", reason, stages)
    report = (tmp_path / "data/bench/failure-test.json").read_text(encoding="utf-8")
    assert "private prompt" not in report + capsys.readouterr().out
    assert "VRAM" in report
    assert json.loads(report)["completed"] == [{"stage": "save", "seconds": 1.5}]


def test_search_passes_repeat_distinct_queries_and_use_nearest_rank() -> None:
    def timed(lecture_id: str, question: str) -> tuple[float, int]:
        return float(question), 6

    questions = [str(i) for i in range(33, 0, -1)]
    with patch.object(gpu, "search", side_effect=timed) as search:
        rows = gpu.search_passes("lecture", questions)
        assert search.call_count == 4 * len(questions)
    assert [row["clients"] for row in rows] == [4, 4, 1, 8]
    assert [row["pass"] for row in rows] == ["first", "repeat", "repeat", "repeat"]
    for row in rows:
        assert row["requests"] == 33
        assert row["errors"] == 0
        assert (row["p50_ms"], row["p95_ms"], row["p99_ms"]) == (17, 32, 33)


@pytest.mark.parametrize("questions", [[], ["same", "same"], [gpu.QUESTION]])
def test_search_passes_reject_primed_or_missing_queries(questions: list[str]) -> None:
    with pytest.raises(ValueError, match="distinct"):
        gpu.search_passes("lecture", questions)


def test_search_passes_count_failed_or_unusable_responses() -> None:
    def request(path: str) -> dict[str, object]:
        question = parse_qs(urlsplit(path).query)["q"][0]
        if question == "error":
            raise RuntimeError("HTTP 503")
        if question == "empty":
            return {"mode": "rerank", "hits": []}
        return {"mode": "hybrid", "hits": [{}]}

    with patch.object(gpu, "request", side_effect=request):
        rows = gpu.search_passes("lecture", ["error", "empty", "wrong mode"])
    assert all(row["errors"] == 3 and "p50_ms" not in row for row in rows)


def test_saved_passages_cannot_trigger_paid_run(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["benchmark_gpu.py", "--passages", "saved.json", "--run"])
    with pytest.raises(SystemExit) as error:
        gpu.main()
    assert error.value.code == 2
