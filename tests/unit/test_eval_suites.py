"""The eval suites against a mocked API: captions, WER, concept citations, answer metrics and
the gate."""

import asyncio
import hashlib
import json
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic_ai import capture_run_messages
from pydantic_ai.exceptions import AgentRunError
from pydantic_ai.messages import ModelRequest, UserPromptPart
from pydantic_ai.models.test import TestModel

from lecture_core.qa import Passage, Sentence
from lecture_evals import corpus, review
from lecture_evals.captions import count, normalise, occurrences, parse_srt, timed_words
from lecture_evals.golden import GoldenLecture, GoldenQuestion, GoldenSet
from lecture_evals.runs import Bound, SuiteResult, failures, load_thresholds
from lecture_evals.suites import answers, asr, notes, slides
from lecture_llm.qa import fitted_evidence

REPO_ROOT = Path(__file__).resolve().parents[2]
LECTURE_ID = uuid.UUID("00000000-0000-4000-8000-00000000000b")
SRT = """1
00:00:00,000 --> 00:00:04,000
PROFESSOR: Big O notation
describes growth.

2
00:00:04,000 --> 00:00:08,000
Orders of growth [LAUGHTER] matter,
and it's linear.
"""
LECTURE = GoldenLecture(
    title="T",
    video="v.mp4",
    video_sha256="ab" * 32,
    duration="00:10",
    source="https://example.org",
    licence="CC BY-NC-SA 4.0",
    attribution="Someone",
)


def test_captions_are_parsed_and_normalised() -> None:
    cues = parse_srt(SRT)

    assert [(c.start_s, c.end_s) for c in cues] == [(0.0, 4.0), (4.0, 8.0)]
    assert normalise(cues[0].text) == ["big", "o", "notation", "describes", "growth"]
    assert normalise(cues[1].text) == ["orders", "of", "growth", "matter", "and", "it's", "linear"]


def test_terms_are_found_in_time_with_plurals_matched() -> None:
    words = timed_words(parse_srt(SRT))

    assert occurrences("big O", words) == [0.0]
    # "order of growth" matches "Orders of growth", said at the start of the second cue.
    assert occurrences("order of growth", words) == [4.0]
    assert occurrences("quadratic", words) == []
    assert count("growth", [w.word for w in words]) == 2


def _api(routes: dict[str, Any]) -> httpx.Client:
    def respond(request: httpx.Request) -> httpx.Response:
        body = routes.get(request.url.path)
        if body is None:
            return httpx.Response(404)
        return httpx.Response(200, json=body)

    return httpx.Client(base_url="http://api", transport=httpx.MockTransport(respond))


def _captions(tmp_path: Path) -> tuple[asr.CaptionsSet, Path]:
    # Bytes, so Windows doesn't turn the line endings into CRLF and change the hash.
    (tmp_path / "t.srt").write_bytes(SRT.encode())
    sha = hashlib.sha256(SRT.encode()).hexdigest()
    captions = asr.CaptionsSet(
        lecture=LECTURE,
        captions=asr.CaptionsFile(file="t.srt", sha256=sha, source="test"),
        terms=["big O", "order of growth", "linear"],
    )
    return captions, tmp_path


def test_word_error_rate_terms_and_real_time_factor(tmp_path: Path) -> None:
    captions, folder = _captions(tmp_path)
    runs = [
        {
            "started_at": "2026-02-01T00:00:00Z",
            "stages": [{"stage": "asr", "seconds": 0.1, "cached": True}],
        },
        {
            "started_at": "2026-01-01T00:00:00Z",
            "stages": [{"stage": "asr", "seconds": 2.0, "cached": False}],
        },
    ]
    client = _api(
        {
            f"/v1/lectures/{LECTURE_ID}/transcript": [
                {"text": "Big O notation describes growth."},
                {"text": "Order of growth matters and it's linear."},
            ],
            f"/v1/lectures/{LECTURE_ID}/runs": runs,
            f"/v1/lectures/{LECTURE_ID}": {"duration_s": 10.0},
        }
    )

    report = asr.evaluate(client, captions, captions.read_captions(folder), LECTURE_ID)

    # One substitution ("orders" -> "order", "matter" -> "matters") in 12 words.
    assert (report.substitutions, report.deletions, report.insertions) == (2, 0, 0)
    assert report.wer == pytest.approx(2 / 12)
    assert report.term_recall == 1.0
    # The first run that actually recognised speech: 2 s for 10 s of audio.
    assert report.real_time_factor == pytest.approx(0.2)
    assert "WER 16.7%" in asr.to_markdown(report)


def test_captions_that_changed_are_refused(tmp_path: Path) -> None:
    captions, folder = _captions(tmp_path)
    (folder / "t.srt").write_bytes((SRT + "\n3\n00:00:08,000 --> 00:00:09,000\nMore.\n").encode())

    with pytest.raises(LookupError, match="isn't the captions"):
        captions.read_captions(folder)


def test_concepts_are_checked_against_where_the_term_is_said(tmp_path: Path) -> None:
    captions, folder = _captions(tmp_path)
    study = {
        "tldr": "",
        "chapters": [{"title": "All", "start_s": 0.0, "end_s": 10.0, "summary": ""}],
        "concepts": [
            {"term": "Big O notation", "definition": "", "at_s": 1.0},
            {"term": "Orders of growth", "definition": "", "at_s": 30.0},
            {"term": "Memoisation", "definition": "", "at_s": 2.0},
        ],
        "formulas": [],
        "quiz": [],
    }
    client = _api({f"/v1/lectures/{LECTURE_ID}/notes": {"notes": study, "model": "m"}})

    report = notes.evaluate(client, captions, folder, LECTURE_ID)

    assert [c.distance_s for c in report.concepts] == [1.0, 26.0, None]
    assert (report.near, report.checkable) == (1, 2)
    # The concept cited at 30 s is past the 10 s video.
    assert report.checks.out_of_range == 1
    assert "never said" in notes.to_markdown(report)


def _slide(slide_id: int, title: str, text: str, reader: str = "vlm") -> dict[str, Any]:
    return {
        "slide_id": slide_id,
        "title": title,
        "text": text,
        "code": "",
        "latex": [],
        "figure_description": "a plot",
        "reader": reader,
    }


def test_slide_readings_are_scored_against_the_pages_they_show() -> None:
    pages = [
        "Timing a program\nuse the time module",
        "Counting operations\nassume these steps take constant time",
    ]
    client = _api(
        {
            f"/v1/lectures/{LECTURE_ID}/slides": [
                # Page 2 exactly, as OCR read it; the order doesn't matter.
                _slide(0, "COUNTING OPERATIONS", "constant time\nassume these steps take", "ocr"),
                # Page 1, missing two words and adding one the lecturer wrote on the slide.
                _slide(1, "", "Timing a program use the module wow"),
            ]
        }
    )
    slides_set = slides.SlidesSet(
        lecture=LECTURE, pdf=slides.SlidesPdf(file="s.pdf", sha256="", source="test")
    )

    report = slides.evaluate(client, slides_set, pages, LECTURE_ID)

    first, second = report.slides
    assert (first.page, first.reader, first.overlap.f1) == (2, "ocr", 1.0)
    assert second.page == 1
    # 6 of its 7 words are on the page, and it has 6 of the page's 7.
    assert second.overlap.precision == pytest.approx(6 / 7)
    assert second.overlap.recall == pytest.approx(6 / 7)
    assert report.mean("f1", "ocr") == 1.0
    assert "1 without a title" in slides.to_markdown(report)


def test_a_missing_slide_pdf_says_where_to_get_it(tmp_path: Path) -> None:
    missing = slides.SlidesSet(
        lecture=LECTURE, pdf=slides.SlidesPdf(file="none.pdf", sha256="", source="get it here")
    )

    with pytest.raises(LookupError, match="get it here"):
        missing.read_pages(tmp_path)
    assert slides.words("Ef\ufb01cient O(n^2)") == {"efficient": 1, "o": 1, "n": 1, "2": 1}


def _check(
    kind: str,
    verdict: str | None,
    supported: bool = True,
    citations: Sequence[tuple[float, bool]] = (),
    on_target: bool | None = None,
) -> answers.AnswerCheck:
    # "declined" stands for a declined answer, graded correct when the lecture doesn't cover
    # the question and wrong when it does.
    declined = verdict == "declined"
    graded = ("correct" if kind == "unanswerable" else "wrong") if declined else verdict
    judgement = (
        answers.Judgement(
            declined=declined, verdict=graded, supported=supported, unsupported=[], reason="r"
        )
        if verdict
        else None
    )
    return answers.AnswerCheck(
        id="q",
        kind=kind,
        question="?",
        answer="a",
        error=None if verdict else "busy",
        citations=[
            answers.CitationSeen(label="[00:01]", at_s=at, valid=ok) for at, ok in citations
        ],
        on_target=on_target,
        judgement=judgement,
        first_token_ms=1000,
        total_ms=2000,
        tokens=100,
    )


def test_blind_sheet_requires_all_grades_and_the_same_source() -> None:
    report = answers.AnswersReport(
        dataset="d",
        api_url="http://api",
        lecture_id=LECTURE_ID,
        started_at="2026-01-01T00:00:00Z",
        answer_model="a",
        judge_model="j",
        results=[_check("fact", "correct")],
    )
    sheet = review.export(report, "sha")
    assert "judgement" not in sheet.model_dump_json()
    with pytest.raises(ValueError, match="Missing grade"):
        review.compare(report, "sha", sheet)
    sheet.ratings[0].verdict = "wrong"
    assert review.compare(report, "sha", sheet, verdict_only=True) == {
        "graded": 1,
        "verdict_agreement": 0.0,
    }
    sheet.ratings[0].verdict = "partly"
    sheet.ratings[0].supported = True
    assert review.compare(report, "sha", sheet) == {
        "graded": 1,
        "verdict_agreement": 0.0,
        "support_agreement": 1.0,
    }
    with pytest.raises(ValueError, match="wrong report"):
        review.compare(report, "other", sheet)


def test_multi_lecture_report_never_invents_missing_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = REPO_ROOT / "ml/detector/datasets/lectures.json"
    catalog = json.loads(path.read_text())["lectures"]
    assert len({entry["video_sha256"] for entry in catalog}) == 12

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/lectures":
            return httpx.Response(
                200,
                json=[
                    {
                        "id": str(LECTURE_ID),
                        "updated_at": "1",
                        "status": "ready",
                        "content_hash": catalog[0]["video_sha256"],
                    }
                ],
            )
        return httpx.Response(
            200, json=[{"slide_id": 1, "title": "A slide", "text": "", "code": "", "latex": []}]
        )

    with httpx.Client(base_url="http://api", transport=httpx.MockTransport(handle)) as client:
        assert corpus.evaluate(client, path, tmp_path)["mean_lecture_f1"] is None
        (tmp_path / catalog[0]["pdf"]).write_bytes(b"unverified")
        with pytest.raises(LookupError, match="isn't the PDF"):
            corpus.evaluate(client, path, tmp_path)
        monkeypatch.setattr(slides.SlidesPdf, "read_pages", lambda *args: ["A slide"])
        scored = corpus.evaluate(client, path, tmp_path)
        assert scored["mean_lecture_f1"] == 1
        assert len(scored["missing"]) == 11


def test_answer_metrics() -> None:
    report = answers.AnswersReport(
        dataset="d",
        api_url="http://api",
        lecture_id=LECTURE_ID,
        started_at="2026-01-01T00:00:00Z",
        answer_model="a",
        judge_model="j",
        results=[
            _check("fact", "correct", citations=[(1, True)], on_target=True),
            _check(
                "fact",
                "partly",
                supported=False,
                citations=[(2, True), (3, False)],
                on_target=False,
            ),
            _check("fact", "declined"),
            _check("fact", None),
            _check("unanswerable", "declined"),
            _check("unanswerable", "wrong", citations=[(4, True)]),
        ],
    )

    values = answers.metrics(report)

    assert values["questions"] == 6
    assert values["answered"] == 3
    assert values["attempted_answerable"] == 2
    assert values["citations"] == 4
    assert values["correctness"] == pytest.approx(1.5 / 4)
    assert values["faithfulness"] == pytest.approx(2 / 3)
    assert values["false_declines"] == pytest.approx(1 / 4)
    assert values["declines_when_uncovered"] == pytest.approx(1 / 2)
    assert values["citations_valid"] == pytest.approx(3 / 4)
    assert values["citations_on_target"] == pytest.approx(1 / 2)
    assert values["errors"] == 1
    assert values["first_token_p95_ms"] == 1000
    assert values["generation_unknown"] == 6
    assert values["grading_unknown"] == 5
    assert "estimated_usd_generation" not in values
    assert "estimated_usd_grading" not in values
    assert "citations_issued" not in values


def test_citations_on_target_need_to_be_near_the_answer() -> None:
    question = GoldenQuestion.model_validate(
        {"id": "q", "kind": "fact", "question": "?", "answer": "a", "spans": [["01:00", "01:30"]]}
    )
    near = answers.CitationSeen(label="[01:39]", at_s=99, valid=True)
    far = answers.CitationSeen(label="[02:00]", at_s=120, valid=True)
    invalid = answers.CitationSeen(label="[01:10]", at_s=70, valid=False)

    assert answers.on_target(question, [near])
    assert not answers.on_target(question, [far, invalid])


@pytest.mark.parametrize(("capture", "interrupted"), [(False, False), (True, False), (False, True)])
def test_judge_sees_the_prompt_snapshot_and_counts_issued_markers(
    tmp_path: Path, capture: bool, interrupted: bool
) -> None:
    question = GoldenQuestion.model_validate(
        {"id": "q", "kind": "fact", "question": "?", "answer": "a", "spans": [["00:01", "00:03"]]}
    )
    golden = GoldenSet(lecture=LECTURE, questions=[question], status="reviewed")
    snapshot = fitted_evidence(
        [
            Passage(
                lecture_id=LECTURE_ID,
                segment_id="s004",
                start_s=1.1,
                end_s=4.5,
                chapter=None,
                slide=None,
                sentences=[Sentence(start_s=1.1, text="Private & raw")],
            )
        ],
        outline=None,
        revisions={str(LECTURE_ID): "revision"},
    )
    raw = ["A [S", "1] [00:03]"]
    events = [
        {"type": "start", "thread_id": "t"},
        {"type": "sources", "sources": []},
        {"type": "evidence", "evidence": snapshot.model_dump(mode="json")},
        {"type": "delta", "text": "A [00:01] [00:03]"},
    ]
    if capture:
        events.append({"type": "fixture", "raw_deltas": raw})
    events.append(
        {
            "type": "done",
            "answer": {
                "content": "A [00:01] [00:03]",
                "model": "answer",
                "citations": [
                    {"label": "[00:01]", "at_s": 1, "valid": True},
                    {"label": "[00:03]", "at_s": 3, "valid": True},
                ],
                "usage": {"requests": 1, "input_tokens": 10, "output_tokens": 5},
                "cost_usd": 0.01,
            },
        }
    )

    def respond(request: httpx.Request) -> httpx.Response:
        if request.method == "DELETE":
            return httpx.Response(204)
        assert request.url.path == f"/v1/lectures/{LECTURE_ID}/ask"
        assert request.headers["X-Lecture-Eval"] == ("fixture" if capture else "evidence")
        return httpx.Response(200, text="".join(f"data: {json.dumps(e)}\n\n" for e in events))

    output = {
        "declined": False,
        "verdict": "correct",
        "supported": True,
        "unsupported": [],
        "reason": "r",
    }
    judge = answers.Judge(TestModel(custom_output_args={} if interrupted else output))
    judge.model_name = "google:gemini-3.5-flash-lite"
    folder = tmp_path / "fixtures"
    report_path = tmp_path / "report.json"
    with (
        asyncio.Runner(),
        httpx.Client(base_url="http://api", transport=httpx.MockTransport(respond)) as client,
        capture_run_messages() as messages,
    ):
        if interrupted:
            with pytest.raises(AgentRunError):
                answers.evaluate(
                    client, golden, judge, lecture_id=LECTURE_ID, report_path=report_path
                )
            partial = answers.AnswersReport.model_validate_json(report_path.read_bytes())
            values = answers.metrics(partial)
            assert values["estimated_usd_generation"] == 0.01
            assert values["grading_unknown"] == 1
            assert values["grading_requests"] >= 1
            assert values["estimated_usd_grading"] > 0
            return
        report = answers.evaluate(
            client, golden, judge, lecture_id=LECTURE_ID, fixtures_dir=folder if capture else None
        )
    assert isinstance(messages[0], ModelRequest)
    prompt = messages[0].parts[0]
    assert isinstance(prompt, UserPromptPart)
    assert snapshot.blocks[0] in prompt.content
    assert report.dataset_status == "reviewed"
    result = report.results[0]
    assert result.evidence_sha256 == hashlib.sha256(snapshot.model_dump_json().encode()).hexdigest()
    assert result.revisions == snapshot.revisions
    assert "Private" not in report.model_dump_json()
    assert "raw_deltas" not in report.model_dump_json()
    assert [c.issued for c in result.citations] == [True, False]
    assert result.judge_usage
    assert result.judge_usage.requests == 1
    assert result.judge_cost_usd is not None
    values = answers.metrics(report)
    assert values["citations_valid"] == 1
    assert values["citations_issued"] == 0.5
    assert values["estimated_usd_generation"] == 0.01
    assert values["estimated_usd_grading"] == result.judge_cost_usd
    assert values["generation_unknown"] == values["grading_unknown"] == 0
    if capture:
        (path,) = folder.glob("*.json")
        fixture = answers.AnswerFixture.model_validate_json(path.read_bytes())
        assert fixture.evidence == snapshot
        assert fixture.raw_deltas == raw
    else:
        assert not folder.exists()


def test_missing_evidence_fails_before_calling_the_judge() -> None:
    question = GoldenQuestion.model_validate(
        {"id": "q", "kind": "fact", "question": "?", "answer": "a", "spans": [["00:01", "00:03"]]}
    )
    golden = GoldenSet(lecture=LECTURE, questions=[question], status="reviewed")
    model = TestModel()
    response = httpx.Response(200, text='data: {"type":"done","answer":{"content":"a"}}\n\n')
    transport = httpx.MockTransport(lambda _: response)
    with (
        httpx.Client(base_url="http://api", transport=transport) as client,
        pytest.raises(LookupError, match="fitted evidence"),
    ):
        answers.evaluate(client, golden, answers.Judge(model), lecture_id=LECTURE_ID)
    assert model.last_model_request_parameters is None


def test_the_gate() -> None:
    result = SuiteResult(
        suite="retrieval",
        dataset="d",
        dataset_sha256="x",
        lecture_id=None,
        config={},
        metrics={"a": 0.8, "b": 5.0},
    )
    bounds = {"retrieval": {"a": Bound(min=0.9), "b": Bound(max=10), "c": Bound(min=0)}}

    assert failures(result, bounds) == ["a: 0.800 < 0.9", "c: missing"]
    assert failures(result.model_copy(update={"suite": "asr"}), bounds) is None


def test_the_committed_thresholds_are_valid() -> None:
    thresholds = load_thresholds(REPO_ROOT / "evals" / "thresholds.json")
    assert thresholds
    raw = json.loads((REPO_ROOT / "evals" / "thresholds.json").read_text(encoding="utf-8"))
    assert all(suite.startswith("_") or suite in thresholds for suite in raw)
