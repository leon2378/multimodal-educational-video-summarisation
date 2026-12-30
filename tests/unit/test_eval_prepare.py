"""lecture-eval --prepare: media fetched and checked, the lecture processed through the API; and
the gate leaving out search modes that weren't run."""

import hashlib
import json
import uuid
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic_ai.exceptions import ModelHTTPError

from lecture_evals import cli, prepare
from lecture_evals.cli import _unmeasured
from lecture_evals.golden import GoldenLecture
from lecture_evals.runs import Bound, SuiteResult
from lecture_evals.suites import answers, asr, summary

VIDEO = b"not really a video"
LECTURE = GoldenLecture(
    title="T",
    video="v.mp4",
    video_sha256=hashlib.sha256(VIDEO).hexdigest(),
    duration="00:10",
    source="https://example.org",
    licence="CC BY-NC-SA 4.0",
    attribution="Someone",
)
LECTURE_ID = uuid.UUID("00000000-0000-4000-8000-00000000000c")
RUN_ID = uuid.UUID("00000000-0000-4000-8000-00000000000d")


def test_missing_media_is_downloaded_once_and_always_checked(tmp_path: Path) -> None:
    downloads = []

    def respond(request: httpx.Request) -> httpx.Response:
        downloads.append(str(request.url))
        return httpx.Response(200, content=VIDEO)

    client = httpx.Client(transport=httpx.MockTransport(respond))
    video = prepare.MediaFile(tmp_path / "v.mp4", LECTURE.video_sha256, "https://media/v.mp4")

    prepare.fetch([video], client)
    prepare.fetch([video], client)

    assert video.path.read_bytes() == VIDEO
    assert downloads == ["https://media/v.mp4"]
    with pytest.raises(LookupError, match="SHA-256"):
        prepare.fetch([prepare.MediaFile(video.path, "0" * 64, None)], client)
    with pytest.raises(LookupError, match="no URL"):
        prepare.fetch([prepare.MediaFile(tmp_path / "gone.srt", "0" * 64, None)], client)
    # A download that doesn't match isn't kept.
    wrong = prepare.MediaFile(tmp_path / "w.mp4", "0" * 64, "https://media/w.mp4")
    with pytest.raises(LookupError, match="SHA-256"):
        prepare.fetch([wrong], client)
    assert not wrong.path.exists()


def _api(
    statuses: list[str],
    lectures: list[dict[str, Any]],
    error: str | None = None,
    spend: dict[str, Any] | None = None,
) -> tuple[httpx.Client, list[str]]:
    """The API and storage, as far as preparing uses them, and the calls they saw."""
    calls: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        calls.append(f"{request.method} {path}")
        if path == "/v1/lectures" and request.method == "GET":
            offset = int(request.url.params.get("offset", "0"))
            limit = int(request.url.params.get("limit", "50"))
            return httpx.Response(200, json=lectures[offset : offset + limit])
        if path == "/v1/lectures":
            upload = {
                "url": "http://storage/lectures/v.mp4",
                "headers": {"Content-Type": "video/mp4"},
            }
            return httpx.Response(201, json={"lecture": {"id": str(LECTURE_ID)}, "upload": upload})
        if path == "/lectures/v.mp4":
            assert request.headers["Content-Length"] == str(len(VIDEO))
            assert request.content == VIDEO
            return httpx.Response(200)
        if path == f"/v1/lectures/{LECTURE_ID}":
            return httpx.Response(200, json={"status": statuses.pop(0)})
        if path == f"/v1/lectures/{LECTURE_ID}/process":
            return httpx.Response(202, json={"id": str(RUN_ID)})
        if path == f"/v1/lectures/{LECTURE_ID}/runs":
            stages = [{"stage": "asr", "seconds": 41.0, "cached": False}]
            return httpx.Response(
                200,
                json=[
                    {"id": str(uuid.uuid4()), "spend": None},
                    {"id": str(RUN_ID), "error": error, "stages": stages, "spend": spend},
                ],
            )
        return httpx.Response(202)  # complete-upload, process

    return httpx.Client(base_url="http://api", transport=httpx.MockTransport(respond)), calls


def test_a_new_lecture_is_uploaded_processed_and_waited_for(tmp_path: Path) -> None:
    (tmp_path / "v.mp4").write_bytes(VIDEO)
    spend = {
        "cost_usd": 0.09,
        "unknown": 1,
        "requests": 4,
        "retry_cost_usd": 0.01,
        "by_purpose": {"chapters": 0.09},
        "cached_stages": ["read_slides"],
    }
    client, calls = _api(["processing", "processing", "ready"], lectures=[], spend=spend)
    reports: list[prepare.ProcessingReport] = []

    assert (
        prepare.process(client, LECTURE, tmp_path / "v.mp4", poll_s=0, reports=reports)
        == LECTURE_ID
    )
    assert reports[0].run_id == RUN_ID
    assert reports[0].status == "ready"
    assert reports[0].spend == prepare.ProcessingSpend.model_validate(spend)
    assert calls == [
        "GET /v1/lectures",
        "POST /v1/lectures",
        "PUT /lectures/v.mp4",
        f"POST /v1/lectures/{LECTURE_ID}/complete-upload",
        f"POST /v1/lectures/{LECTURE_ID}/process",
        *[f"GET /v1/lectures/{LECTURE_ID}"] * 3,
        f"GET /v1/lectures/{LECTURE_ID}/runs",
    ]


def test_a_processed_lecture_is_used_as_it_is(tmp_path: Path) -> None:
    ready = {
        "id": str(LECTURE_ID),
        "content_hash": LECTURE.video_sha256,
        "status": "ready",
        "updated_at": "2026-09-30T00:00:00Z",
    }
    client, calls = _api([], lectures=[ready])
    reports: list[prepare.ProcessingReport] = []

    assert (
        prepare.process(client, LECTURE, tmp_path / "v.mp4", poll_s=0, reports=reports)
        == LECTURE_ID
    )
    assert reports[0].status == "reused"
    assert reports[0].spend
    assert reports[0].spend.cost_usd == 0
    assert calls == ["GET /v1/lectures"]


def test_prepare_reuses_a_processed_lecture_on_a_later_page(tmp_path: Path) -> None:
    ready = {
        "id": str(LECTURE_ID),
        "content_hash": LECTURE.video_sha256,
        "status": "ready",
        "updated_at": "2026-09-30T00:00:00Z",
    }
    newer = [{"id": str(i), "content_hash": None} for i in range(100)]
    client, calls = _api([], lectures=[*newer, ready])
    assert prepare.process(client, LECTURE, tmp_path / "v.mp4") == LECTURE_ID
    assert calls == ["GET /v1/lectures", "GET /v1/lectures"]


def test_failed_processing_says_why(tmp_path: Path) -> None:
    (tmp_path / "v.mp4").write_bytes(VIDEO)
    client, _ = _api(["failed"], lectures=[], error="speech model missing")
    reports: list[prepare.ProcessingReport] = []

    with pytest.raises(RuntimeError, match="speech model missing"):
        prepare.process(client, LECTURE, tmp_path / "v.mp4", poll_s=0, reports=reports)
    assert reports[0].status == "failed"
    assert reports[0].spend is None


def test_bounds_for_search_modes_not_run_are_left_out_of_the_gate() -> None:
    thresholds = {
        "retrieval": {"rerank.recall_at_5": Bound(min=0.95), "hybrid.recall_at_5": Bound(min=0.9)},
        "asr": {"wer": Bound(max=0.05)},
    }

    assert _unmeasured(thresholds, ["dense", "bm25", "hybrid"]) == ["rerank.recall_at_5"]
    assert thresholds == {
        "retrieval": {"hybrid.recall_at_5": Bound(min=0.9)},
        "asr": {"wer": Bound(max=0.05)},
    }


def test_a_suite_that_cant_run_fails_the_gate_and_the_others_still_run(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ran = []

    def spent(*args: Any) -> None:
        raise ModelHTTPError(429, "gemini", {"error": "free-tier quota"})

    def asr_run(*args: Any) -> tuple[SuiteResult, str]:
        ran.append("asr")
        metrics = {"wer": 0.03, "term_recall": 0.99}
        result = SuiteResult(
            suite="asr",
            dataset="d",
            dataset_sha256="x",
            lecture_id=None,
            config={},
            metrics=metrics,
        )
        return result, "report"

    monkeypatch.setattr(cli, "_judge", lambda model: None)
    monkeypatch.setattr(answers, "run", spent)
    monkeypatch.setattr(asr, "run", asr_run)
    monkeypatch.setattr(asr, "to_markdown", lambda report: report)

    assert cli.main(["--suites", "answers,asr", "--gate", "--no-save"]) == 1
    assert ran == ["asr"]
    assert "Couldn't run" in capsys.readouterr().out


def test_summary_rejects_other_lectures_captions(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(
            [
                "--suites",
                "answers,summary",
                "--captions",
                "evals/datasets/captions/mit-6.0001-lecture-03.json",
            ]
        )
    assert exc.value.code == 2
    assert "same lecture" in capsys.readouterr().err


def test_reviewed_only_rejects_draft_before_preparation(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "_run", lambda *args: pytest.fail("should fail before processing"))
    with pytest.raises(SystemExit) as exc:
        cli.main(["--prepare", "--suites", "answers", "--reviewed-only"])
    assert exc.value.code == 2
    assert "unreviewed" in capsys.readouterr().err


def test_private_fixtures_cannot_enter_reports_or_ci(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "_run", lambda *args: pytest.fail("should fail before scoring"))
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    with pytest.raises(SystemExit, match="2"):
        cli.main(["--out", str(tmp_path), "--fixtures-dir", str(tmp_path / "private")])
    assert "outside report directories" in capsys.readouterr().err
    monkeypatch.setenv("CI", "true")
    with pytest.raises(SystemExit, match="2"):
        cli.main(["--fixtures-dir", str(tmp_path)])
    assert "local only" in capsys.readouterr().err


def test_summary_is_opt_in_and_exports_unrounded_metrics(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    assert "summary" not in cli.SUITES
    result = SuiteResult(
        suite="summary",
        dataset="sample",
        dataset_sha256="x",
        lecture_id=None,
        config={},
        metrics={"score": 5 / 6},
    )
    monkeypatch.setattr(cli, "_model", lambda model: None)
    monkeypatch.setattr(summary, "run", lambda *args: (result, "report"))
    monkeypatch.setattr(summary, "to_markdown", lambda report: report)
    args = ["--suites", "summary", "--no-save", "--metrics-json", "--out", str(tmp_path)]
    assert cli.main(args) == 0
    metrics = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert metrics == {"summary": {"score": 5 / 6}}
