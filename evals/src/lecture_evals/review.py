"""Export blind answer grading sheets and compare completed grades with the model judge."""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, StrictBool

from lecture_core.artifacts import file_sha256
from lecture_evals.suites.answers import AnswersReport


class Rating(BaseModel):
    id: str
    question: str
    answer: str
    verdict: Literal["correct", "partly", "wrong", "declined"] | None = None
    supported: StrictBool | None = None


class Sheet(BaseModel):
    report_sha256: str
    ratings: list[Rating]


def export(report: AnswersReport, sha: str) -> Sheet:
    return Sheet(
        report_sha256=sha,
        ratings=[
            Rating(id=r.id, question=r.question, answer=r.answer)
            for r in report.results
            if r.judgement is not None and r.error is None
        ],
    )


def compare(
    report: AnswersReport, sha: str, sheet: Sheet, *, verdict_only: bool = False
) -> dict[str, float]:
    expected = export(report, sha)
    if not sheet.ratings or sheet.report_sha256 != sha:
        raise ValueError("Empty review or wrong report")
    if [r.model_dump(exclude={"verdict", "supported"}) for r in sheet.ratings] != [
        r.model_dump(exclude={"verdict", "supported"}) for r in expected.ratings
    ]:
        raise ValueError("Grading sheet must preserve all items, answers and their order")
    judges = {r.id: r.judgement for r in report.results}
    verdicts = 0
    support = 0
    for rating in sheet.ratings:
        judge = judges[rating.id]
        if (
            rating.verdict is None
            or judge is None
            or (rating.supported is None and not verdict_only)
        ):
            raise ValueError(f"Missing grade for {rating.id}")
        verdicts += rating.verdict == ("declined" if judge.declined else judge.verdict)
        support += rating.supported == judge.supported
    n = len(sheet.ratings)
    metrics: dict[str, float] = {"graded": n, "verdict_agreement": verdicts / n}
    if not verdict_only:
        metrics["support_agreement"] = support / n
    return metrics


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["export", "compare"])
    parser.add_argument("report", type=Path)
    parser.add_argument("sheet", type=Path)
    parser.add_argument(
        "--verdict-only",
        action="store_true",
        help="compare correctness alone when the original evidence is unavailable",
    )
    args = parser.parse_args(argv)
    report = AnswersReport.model_validate_json(args.report.read_bytes())
    sha = file_sha256(args.report)
    if args.action == "export":
        with args.sheet.open("x", encoding="utf-8") as out:
            out.write(export(report, sha).model_dump_json(indent=2) + "\n")
    else:
        sheet = Sheet.model_validate_json(args.sheet.read_bytes())
        print(json.dumps(compare(report, sha, sheet, verdict_only=args.verdict_only), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
