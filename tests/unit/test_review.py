from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from lecture_evals import cli
from lecture_evals.feedback import draft
from lecture_evals.golden import GoldenSet
from lecture_evals.suites.retrieval import DEFAULT_DATASET


def test_feedback_requires_review_and_deduplicates() -> None:
    base = GoldenSet.load(DEFAULT_DATASET)
    review = draft(base, [None, " ", "New concept?", "NEW   concept?", base.questions[0].question])
    assert [q.question for q in review.questions] == ["New concept?"]
    with pytest.raises(ValidationError, match="Review draft"):
        GoldenSet.model_validate_json(review.model_dump_json())


def test_gate_checks_every_dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    def run(args: Any, suites: list[str], modes: list[str]) -> int:
        seen.append(args.out.name)
        return int(args.out.name == "one")

    for name in ["two", "one"]:
        (tmp_path / f"{name}.json").write_bytes(DEFAULT_DATASET.read_bytes())
    monkeypatch.setattr(cli, "_run", run)
    assert cli.main(["--suites", "retrieval", "--golden", str(tmp_path), "--gate"]) == 1
    assert seen == ["one", "two"]
