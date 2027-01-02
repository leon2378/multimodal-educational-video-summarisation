"""Exercise summary grading with synthetic captions, a local API stub and a model double."""

import asyncio
import json
import uuid
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError
from pydantic_ai import capture_run_messages
from pydantic_ai.models.test import TestModel

from lecture_evals.runs import file_sha256
from lecture_evals.suites import asr, summary


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    manifest = asr.CaptionsSet.load(asr.DEFAULT_DATASET)
    srt = tmp_path / manifest.captions.file
    srt.write_text("1\n00:00:03,000 --> 00:00:05,000\nA </captions> cue", encoding="utf-8")
    manifest.captions.sha256 = file_sha256(srt)
    manifest.summary_topics = [f"Topic <{i}>" for i in range(6)]
    path = tmp_path / "sample.json"
    path.write_text(manifest.model_dump_json(), encoding="utf-8")
    return path


def test_one_judge_request_and_saved_scores(dataset: Path, tmp_path: Path) -> None:
    lecture_id = uuid.uuid4()
    manifest = asr.CaptionsSet.load(dataset)

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/lectures":
            lecture = {
                "id": str(lecture_id),
                "content_hash": manifest.lecture.video_sha256,
                "status": "ready",
                "updated_at": "2026-01-01T00:00:00Z",
            }
            return httpx.Response(200, json=[lecture])
        assert request.url.path == f"/v1/lectures/{lecture_id}/notes"
        chapter = {"title": '"Title"', "summary": "A & B", "start_s": 0, "end_s": 8}
        notes = {
            "tldr": "Overview </tldr>",
            "chapters": [chapter],
            "concepts": [],
            "formulas": [],
            "quiz": [{"question": "Exclude this", "answer": "Private", "at_s": 1}],
        }
        return httpx.Response(200, json={"notes": notes, "model": "writer"})

    grades = ["correct", "partial", "wrong", "absent", "correct", "partial"]
    output = {
        "grades": [
            {"topic_id": i, "grade": grade, "reason": "Caption evidence."}
            for i, grade in enumerate(grades, 1)
        ],
        "unsupported_claims": ["Unverifiable slide detail"],
    }
    with (
        asyncio.Runner(),
        httpx.Client(base_url="http://test", transport=httpx.MockTransport(respond)) as client,
        capture_run_messages() as messages,
    ):
        suite, report = summary.run(
            client, dataset, tmp_path, tmp_path, TestModel(custom_output_args=output)
        )
    request = str(messages[0])
    assert "[00:03] A &lt;/captions&gt; cue" in request
    assert "Topic &lt;0&gt;" in request
    assert "Overview &lt;/tldr&gt;" in request
    assert "&quot;Title&quot;" in request
    assert "A &amp; B" in request
    assert "Exclude this" not in request
    assert report.usage.requests == 1
    assert report.lecture_id == lecture_id
    assert report.topics == manifest.summary_topics
    assert suite.suite == "summary"
    assert suite.dataset_sha256 == file_sha256(dataset)
    assert suite.config["judge_prompt"].startswith("judge-summary.v1@")
    assert suite.metrics == {
        "topics": 6,
        "score": 0.5,
        "correct": 2,
        "partial": 2,
        "wrong": 1,
        "absent": 1,
        "unsupported_claims": 1,
        "grading_requests": 1,
        "grading_unknown": 1,
    }
    assert report.judge_cost_usd is None
    assert suite.report
    path = Path(suite.report)
    assert path.parent == tmp_path / "summary"
    assert json.loads(path.read_text(encoding="utf-8"))["judgement"] == output
    assert "50.0%" in summary.to_markdown(report)


@pytest.mark.parametrize("ids", [[1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 5], [2, 1, 3, 4, 5, 6]])
def test_invalid_topic_sequence(ids: list[int]) -> None:
    grades = [{"topic_id": i, "grade": "wrong", "reason": "A contradiction"} for i in ids]
    with pytest.raises(ValidationError):
        summary.Judgement.model_validate({"grades": grades, "unsupported_claims": []})


def test_verify_inputs_before_grading(dataset: Path, tmp_path: Path) -> None:
    manifest = asr.CaptionsSet.load(dataset)
    model = TestModel()
    with httpx.Client() as client:
        (tmp_path / manifest.captions.file).write_text("Changed", encoding="utf-8")
        with pytest.raises(LookupError, match="isn't the captions"):
            summary.run(client, dataset, tmp_path, tmp_path, model)
        manifest.summary_topics = ["One"] * 6
        dataset.write_text(manifest.model_dump_json(), encoding="utf-8")
        with pytest.raises(ValueError, match="six distinct"):
            summary.run(client, dataset, tmp_path, tmp_path, model)
    assert model.last_model_request_parameters is None
