"""Check that the five evaluation sets agree without downloading any media."""

import json
import re
from pathlib import Path

import pytest

from lecture_evals.golden import GoldenSet
from lecture_evals.suites.asr import CaptionsSet

ROOT = Path(__file__).resolve().parents[2]
DATASETS = ROOT / "evals/datasets"
ARCHIVE = "https://archive.org/download/MIT6.0001F16"


@pytest.mark.parametrize("number", ["01", "03", "06", "10", "12"])
def test_lecture_dataset_pair(number: str) -> None:
    name = f"mit-6.0001-lecture-{number}"
    golden = GoldenSet.load(DATASETS / "golden-qa" / f"{name}.json")
    captions = CaptionsSet.load(DATASETS / "captions" / f"{name}.json")
    manifest = json.loads((ROOT / "ml/detector/datasets/lectures.json").read_text(encoding="utf-8"))
    entry = next(row for row in manifest["lectures"] if row["name"] == name)
    lecture = golden.lecture
    assert lecture == captions.lecture
    assert lecture.video == entry["video"]
    assert lecture.video_sha256 == entry["video_sha256"]
    assert re.fullmatch("[0-9a-f]{64}", lecture.video_sha256)
    assert lecture.video_url == f"{ARCHIVE}/{lecture.video}"
    assert lecture.source.startswith("https://ocw.mit.edu/courses/")
    assert lecture.attribution.strip()
    assert lecture.licence == "CC BY-NC-SA 4.0"
    srt = captions.captions
    assert srt.file == Path(lecture.video).with_suffix(".srt").name
    assert re.fullmatch("[0-9a-f]{64}", srt.sha256)
    assert srt.url == f"{ARCHIVE}/{srt.file}"
    assert srt.source.strip()

    topics = [topic.strip().casefold() for topic in captions.summary_topics]
    assert len(topics) == len(set(topics)) == 6
    assert all(topics)
    assert captions.terms
    assert all(term.strip() for term in captions.terms)

    questions = golden.questions
    assert len(questions) == len({q.question.strip().casefold() for q in questions}) == 39
    assert {q.id for q in golden.retrieval_questions} == {f"q{i:02d}" for i in range(1, 34)}
    assert {q.id for q in questions if q.kind == "structure"} == {"s01", "s02", "s03"}
    assert {q.id for q in questions if q.kind == "unanswerable"} == {"u01", "u02", "u03"}
    for q in questions:
        assert q.question.strip()
        if q.kind == "unanswerable":
            assert q.answer is None
            assert not q.spans
        else:
            assert q.answer is not None
            assert q.answer.strip()
            assert q.spans
            assert all(0 <= span.start_s < span.end_s <= lecture.duration_s for span in q.spans)
