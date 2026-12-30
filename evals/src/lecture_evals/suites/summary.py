"""Optional model assessment of summary coverage against the lecture's human captions."""

import html
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal

import httpx
from pydantic import BaseModel, Field, StrictInt, StringConstraints, computed_field, field_validator
from pydantic_ai import Agent
from pydantic_ai.models import Model
from pydantic_ai.usage import RunUsage, UsageLimits

from lecture_core.notes import StudyNotes, format_timestamp
from lecture_evals.captions import Cue
from lecture_evals.client import find_lecture, get
from lecture_evals.runs import SuiteResult, file_sha256
from lecture_evals.suites.asr import CaptionsSet
from lecture_llm.agents import Prompt, Usage, attr
from lecture_llm.pricing import text_cost_usd

TOPICS = 6
_SCORES = {"correct": 1.0, "partial": 0.5, "wrong": 0.0, "absent": 0.0}
ShortText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=400)]


class TopicGrade(BaseModel):
    topic_id: StrictInt
    grade: Literal["correct", "partial", "wrong", "absent"]
    reason: ShortText


class Judgement(BaseModel):
    grades: list[TopicGrade] = Field(min_length=TOPICS, max_length=TOPICS)
    unsupported_claims: list[ShortText]

    @field_validator("grades")
    @classmethod
    def ordered(cls, grades: list[TopicGrade]) -> list[TopicGrade]:
        if [g.topic_id for g in grades] != list(range(1, TOPICS + 1)):
            raise ValueError("Grade each topic once in the supplied order")
        return grades


class SummaryReport(BaseModel):
    dataset: str
    lecture_id: uuid.UUID
    started_at: datetime
    model: str
    judge_model: str
    judge_prompt: str
    usage: Usage
    topics: list[str]
    judgement: Judgement | None
    judge_cost_usd: float | None = None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def counts(self) -> dict[str, int]:
        if self.judgement is None:
            return {}
        grades: list[str] = [g.grade for g in self.judgement.grades]
        return {name: grades.count(name) for name in _SCORES}

    @computed_field  # type: ignore[prop-decorator]
    @property
    def score(self) -> float | None:
        if self.judgement is None:
            return None
        return sum(_SCORES[g.grade] for g in self.judgement.grades) / TOPICS


def render(topics: list[str], cues: list[Cue], notes: StudyNotes) -> str:
    lines = [f'<topic id="{i}">{html.escape(topic)}</topic>' for i, topic in enumerate(topics, 1)]
    lines.append("<captions>")
    lines.extend(
        f"[{format_timestamp(cue.start_s)}] {html.escape(cue.text)}"
        for cue in cues
        if cue.text.strip()
    )
    lines.extend(["</captions>", "<summary>", f"<tldr>{html.escape(notes.tldr)}</tldr>"])
    lines.extend(
        f"<chapter title={attr(c.title)}>{html.escape(c.summary)}</chapter>" for c in notes.chapters
    )
    lines.append("</summary>")
    return "\n".join(lines)


def run(
    client: httpx.Client,
    dataset: Path,
    captions_dir: Path,
    out_dir: Path,
    model: Model,
) -> tuple[SuiteResult, SummaryReport]:
    started_at = datetime.now(UTC)
    captions = CaptionsSet.load(dataset)
    topics = [topic.strip() for topic in captions.summary_topics]
    if len(topics) != TOPICS or not all(topics) or len(set(map(str.casefold, topics))) != TOPICS:
        raise ValueError("Summary evaluation needs six distinct, nonempty topics")
    cues = captions.read_captions(captions_dir)
    if not any(cue.text.strip() for cue in cues):
        raise ValueError("No timed caption text to grade against")
    lecture_id = find_lecture(client, captions.lecture)
    stored = get(client, f"/v1/lectures/{lecture_id}/notes")
    notes = StudyNotes.model_validate(stored["notes"])
    prompt = Prompt.load(Path("prompts/evals"), "judge-summary.v1")
    judge = Agent(model, output_type=Judgement, instructions=prompt.text, retries=0)
    report = SummaryReport(
        dataset=str(dataset),
        lecture_id=lecture_id,
        started_at=started_at,
        model=stored["model"],
        judge_model=f"{model.system}:{model.model_name}",
        judge_prompt=prompt.fingerprint,
        usage=Usage(),
        topics=topics,
        judgement=None,
    )
    folder = out_dir / "summary"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{dataset.stem}-{started_at.strftime('%Y%m%dT%H%M%SZ')}.json"
    observed = RunUsage()
    try:
        result = judge.run_sync(
            render(topics, cues, notes), usage_limits=UsageLimits(request_limit=1), usage=observed
        )
        report.judgement = result.output
    finally:
        report.usage.add(observed)
        if report.usage.requests:
            report.judge_cost_usd = text_cost_usd(
                report.judge_model, report.usage.input_tokens, report.usage.output_tokens
            )
        path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    if report.score is None:
        raise RuntimeError("Missing summary judgement")
    suite = SuiteResult(
        suite="summary",
        dataset=str(dataset),
        dataset_sha256=file_sha256(dataset),
        lecture_id=lecture_id,
        config={
            "model": report.model,
            "judge_model": report.judge_model,
            "judge_prompt": report.judge_prompt,
            "captions_sha256": captions.captions.sha256,
        },
        metrics={
            "score": report.score,
            "topics": TOPICS,
            **report.counts,
            "unsupported_claims": len(result.output.unsupported_claims),
            "grading_requests": report.usage.requests,
            "grading_unknown": int(report.judge_cost_usd is None),
        },
        report=str(path),
    )
    if report.judge_cost_usd is not None:
        suite.metrics["estimated_usd_grading"] = report.judge_cost_usd
    return suite, report


def to_markdown(report: SummaryReport) -> str:
    if report.judgement is None or report.score is None:
        return "Summary grading interrupted. Model usage may be incomplete."
    counts = ", ".join(f"{count} {grade}" for grade, count in report.counts.items())
    cost = f"${report.judge_cost_usd:.6f}" if report.judge_cost_usd is not None else "unknown"
    return (
        f"The model judge scored summary coverage at {report.score:.1%} across {TOPICS} topics "
        f"({counts}). It flagged {len(report.judgement.unsupported_claims)} claims "
        f"for review against the captions. Estimated grading cost {cost} "
        f"across {report.usage.requests} model requests."
    )
