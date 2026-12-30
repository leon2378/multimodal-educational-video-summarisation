"""Answer eval: ask the golden questions through the API, then score the answers.

- Correctness and faithfulness: an LLM judge (prompts/evals/judge-answer.v3.md) compares each
  answer with the reference answer, and checks its claims against what it was written from: the
  passages, with their slides, and the lecture's outline. The judge isn't calibrated against
  hand grades yet (the blueprint wants about 50), so read its scores as a trend rather than the
  truth.
- Citations: the share inside the retrieved passages (checked by the API), and the share of
  answers citing within 10 s of where the golden set says the answer is.
- Declining: a question the lecture doesn't answer should be declined, citing nothing; one it
  does answer shouldn't be.
- Latency and tokens: time to first token and in total, and tokens per answer.

Each question gets a thread of its own, deleted afterwards, so evals leave no conversations
behind.
"""

import contextlib
import hashlib
import html
import statistics
import tempfile
import time
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ValidationError
from pydantic_ai import Agent
from pydantic_ai.models import Model
from pydantic_ai.usage import RunUsage

from lecture_core.notes import format_timestamp
from lecture_evals.client import ask, delete_thread, find_lecture
from lecture_evals.golden import GoldenQuestion, GoldenSet
from lecture_evals.performance import percentiles
from lecture_evals.runs import SuiteResult, file_sha256
from lecture_llm.agents import Prompt, Usage
from lecture_llm.pricing import text_cost_usd
from lecture_llm.qa import FittedEvidence

DEFAULT_DATASET = Path("evals/datasets/golden-qa/mit-6.0001-lecture-10.json")
JUDGE_PROMPTS = Path("prompts/evals")
ON_TARGET_S = 10.0
_SCORES = {"correct": 1.0, "partly": 0.5}


class Judgement(BaseModel):
    # The answer says the lecture doesn't cover the question.
    declined: bool
    verdict: Literal["correct", "partly", "wrong"]
    supported: bool
    unsupported: list[str]
    reason: str


class CitationSeen(BaseModel):
    label: str
    at_s: float
    valid: bool
    issued: bool | None = None


class AnswerCheck(BaseModel):
    id: str
    kind: str
    question: str
    answer: str
    error: str | None
    citations: list[CitationSeen]
    # Answerable questions only: whether a valid citation lands near the golden span.
    on_target: bool | None
    judgement: Judgement | None
    first_token_ms: int | None
    total_ms: int | None
    tokens: int | None
    client_first_text_ms: float | None = None
    client_total_ms: float | None = None
    estimated_cost_usd: float | None = None
    answer_usage: Usage | None = None
    judge_usage: Usage | None = None
    judge_cost_usd: float | None = None
    evidence_sha256: str | None = None
    revisions: dict[str, str] | None = None


class AnswersReport(BaseModel):
    dataset: str
    api_url: str
    lecture_id: uuid.UUID
    started_at: datetime
    answer_model: str | None
    judge_model: str
    results: list[AnswerCheck]
    dataset_status: str | None = None


class Judge:
    def __init__(self, model: Model, prompts_dir: Path = JUDGE_PROMPTS) -> None:
        self.model_name = f"{model.system}:{model.model_name}"
        self.prompt = Prompt.load(prompts_dir, "judge-answer.v3")
        self._agent = Agent(model, output_type=Judgement, instructions=self.prompt.text)

    def grade(
        self,
        question: str,
        reference: str | None,
        passages: str,
        answer: str,
        *,
        usage: Usage | None = None,
    ) -> tuple[Judgement, Usage]:
        prompt = "\n\n".join(
            [
                f"<question>{html.escape(question)}</question>",
                f"<reference>{html.escape(reference or 'none')}</reference>",
                passages,
                f"<answer>{html.escape(answer)}</answer>",
            ]
        )
        usage = usage or Usage()
        observed = RunUsage()
        try:
            result = self._agent.run_sync(prompt, usage=observed)
            return result.output, usage
        finally:
            usage.add(observed)


class AnswerFixture(BaseModel):
    """Explicit local capture for offline replays. The report stores only the digest."""

    lecture_id: uuid.UUID
    question_id: str
    question: str
    answer: str
    answer_model: str | None
    evidence: FittedEvidence
    raw_deltas: list[str]


def _snapshot(events: Sequence[dict[str, Any]], lecture_id: uuid.UUID) -> FittedEvidence:
    snapshots = [event.get("evidence") for event in events if event["type"] == "evidence"]
    if len(snapshots) != 1:
        raise LookupError("The API must send one fitted evidence snapshot per answer")
    try:
        snapshot = FittedEvidence.model_validate(snapshots[0])
    except ValidationError:
        raise LookupError("Malformed fitted evidence") from None
    if any(p.lecture_id != lecture_id for p in snapshot.passages) or (
        snapshot.outline and snapshot.outline.lecture_id != lecture_id
    ):
        raise LookupError("Fitted evidence belongs to another lecture")
    if snapshot.passages and (not snapshot.blocks or not snapshot.refs):
        raise LookupError("Missing fitted evidence blocks or reference markers")
    return snapshot


def _save_fixture(
    folder: Path,
    question: GoldenQuestion,
    events: Sequence[dict[str, Any]],
    snapshot: FittedEvidence,
    lecture_id: uuid.UUID,
) -> None:
    captures = [event.get("raw_deltas") for event in events if event["type"] == "fixture"]
    if len(captures) != 1:
        raise LookupError("The API must send one raw delta capture per fixture")
    answer = events[-1]["answer"]
    try:
        fixture = AnswerFixture(
            lecture_id=lecture_id,
            question_id=question.id,
            question=question.question,
            answer=answer["content"],
            answer_model=answer.get("model"),
            evidence=snapshot,
            raw_deltas=captures[0],
        )
    except ValidationError:
        raise LookupError("Malformed raw deltas") from None
    # Use exclusive, owner-only files. Never use a dataset-supplied ID as a path.
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=folder, suffix=".json", delete=False
    ) as out:
        out.write(fixture.model_dump_json(indent=2))


def on_target(question: GoldenQuestion, citations: Sequence[CitationSeen]) -> bool:
    return any(
        c.valid and span.start_s - ON_TARGET_S <= c.at_s <= span.end_s + ON_TARGET_S
        for c in citations
        for span in question.spans
    )


def evaluate(
    client: httpx.Client,
    golden: GoldenSet,
    judge: Judge,
    lecture_id: uuid.UUID | None = None,
    dataset: str = "",
    pause_s: float = 0.0,
    fixtures_dir: Path | None = None,
    report_path: Path | None = None,
) -> AnswersReport:
    lecture_id = lecture_id or find_lecture(client, golden.lecture)
    report = AnswersReport(
        dataset=dataset,
        dataset_status=golden.status,
        api_url=str(client.base_url),
        lecture_id=lecture_id,
        started_at=datetime.now(UTC),
        answer_model=None,
        judge_model=judge.model_name,
        results=[],
    )
    if fixtures_dir:
        fixtures_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        for question in golden.questions:
            response = ask(client, lecture_id, question.question, fixture=fixtures_dir is not None)
            events = response.events
            last = events[-1]
            answer = last.get("answer") or {}
            report.answer_model = answer.get("model") or report.answer_model
            if events[0]["type"] == "start":
                with contextlib.suppress(httpx.HTTPError):
                    delete_thread(client, events[0]["thread_id"])
            error = last.get("detail") if last["type"] == "error" else None
            citations = [
                CitationSeen(label=c["label"], at_s=c["at_s"], valid=c["valid"])
                for c in answer.get("citations") or []
            ]
            usage = Usage.model_validate(answer["usage"]) if answer.get("usage") else None
            check = AnswerCheck(
                id=question.id,
                kind=question.kind,
                question=question.question,
                answer=answer.get("content", ""),
                error=error,
                citations=citations,
                on_target=on_target(question, citations) if question.answerable else None,
                judgement=None,
                first_token_ms=answer.get("first_token_ms"),
                total_ms=answer.get("total_ms"),
                client_first_text_ms=response.first_text_ms,
                client_total_ms=response.elapsed_ms,
                estimated_cost_usd=answer.get("cost_usd"),
                tokens=usage.input_tokens + usage.output_tokens if usage else None,
                answer_usage=usage,
            )
            report.results.append(check)
            if error is None:
                _grade(check, question, events, lecture_id, judge, fixtures_dir)
            time.sleep(pause_s)
    finally:
        if report_path is not None:
            report_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return report


def _grade(
    check: AnswerCheck,
    question: GoldenQuestion,
    events: Sequence[dict[str, Any]],
    lecture_id: uuid.UUID,
    judge: Judge,
    fixtures_dir: Path | None,
) -> None:
    # Record generation first. Preserve known usage if a missing snapshot or interrupted
    # judge stops the suite, and propagate the error so the gate cannot pass.
    check.error = "Grading incomplete"
    snapshot = _snapshot(events, lecture_id)
    if fixtures_dir:
        _save_fixture(fixtures_dir, question, events, snapshot, lecture_id)
    check.evidence_sha256 = hashlib.sha256(snapshot.model_dump_json().encode()).hexdigest()
    check.revisions = snapshot.revisions
    issued = set((snapshot.refs or {}).values())
    for citation in check.citations:
        citation.issued = format_timestamp(citation.at_s) in issued
    usage = Usage()
    check.judge_usage = usage
    try:
        check.judgement, _ = judge.grade(
            question.question,
            question.answer,
            "\n\n".join(snapshot.blocks),
            check.answer,
            usage=usage,
        )
        check.error = None
    finally:
        if usage.requests:
            check.judge_cost_usd = text_cost_usd(
                judge.model_name, usage.input_tokens, usage.output_tokens
            )


def metrics(report: AnswersReport) -> dict[str, float]:
    results = report.results
    answerable = [r for r in results if r.kind != "unanswerable"]
    unanswerable = [r for r in results if r.kind == "unanswerable"]

    def declined(r: AnswerCheck) -> bool:
        return bool(r.judgement and r.judgement.declined)

    def score(r: AnswerCheck) -> float:
        if r.judgement is None or r.judgement.declined:
            return 0.0
        return _SCORES.get(r.judgement.verdict, 0.0)

    answered = [r for r in results if r.judgement and not r.judgement.declined]
    attempted = [r for r in answerable if r.judgement and not r.judgement.declined]
    citations = [c for r in results for c in r.citations]
    first_tokens = [r.first_token_ms for r in results if r.first_token_ms is not None]
    totals = [r.total_ms for r in results if r.total_ms is not None]
    tokens = [r.tokens for r in results if r.tokens is not None]
    values = {
        "questions": float(len(results)),
        "answered": float(len(answered)),
        "attempted_answerable": float(len(attempted)),
        "citations": float(len(citations)),
        "correctness": statistics.fmean(score(r) for r in answerable) if answerable else 0.0,
        "faithfulness": statistics.fmean(
            bool(r.judgement and r.judgement.supported) for r in answered
        )
        if answered
        else 1.0,
        "false_declines": statistics.fmean(declined(r) for r in answerable) if answerable else 0.0,
        "declines_when_uncovered": statistics.fmean(
            declined(r) and not any(c.valid for c in r.citations) for r in unanswerable
        )
        if unanswerable
        else 1.0,
        "citations_valid": statistics.fmean(c.valid for c in citations) if citations else 1.0,
        "citations_on_target": statistics.fmean(bool(r.on_target) for r in attempted)
        if attempted
        else 0.0,
        "errors": float(sum(r.error is not None for r in results)),
    }
    # Historical reports have no proof of which markers were shown.
    if all(c.issued is not None for c in citations) and any(r.evidence_sha256 for r in results):
        values["citations_issued"] = (
            statistics.fmean(bool(c.issued) for c in citations) if citations else 1.0
        )
    timings: dict[str, Sequence[float]] = {
        "first_token": first_tokens,
        "total": totals,
        "client_first_text": [
            r.client_first_text_ms for r in results if r.client_first_text_ms is not None
        ],
        "client_total": [r.client_total_ms for r in results if r.client_total_ms is not None],
    }
    for name, samples in timings.items():
        values.update({f"{name}_{key}": value for key, value in percentiles(samples).items()})
    costs = [r.estimated_cost_usd for r in results if r.estimated_cost_usd is not None]
    if costs:
        values["estimated_usd_per_answer"] = statistics.fmean(costs)
        values["estimated_usd_generation"] = sum(costs)
    values["generation_unknown"] = sum(
        r.estimated_cost_usd is None or (r.error is not None and r.error != "Grading incomplete")
        for r in results
    )
    grading = [r for r in results if r.judgement is not None or r.judge_usage is not None]
    judge_costs = [r.judge_cost_usd for r in grading if r.judge_cost_usd is not None]
    if judge_costs:
        values["estimated_usd_grading"] = sum(judge_costs)
    values["grading_unknown"] = sum(
        r.judge_cost_usd is None or r.judgement is None for r in grading
    )
    if any(r.answer_usage for r in results):
        values["generation_requests"] = sum(
            r.answer_usage.requests for r in results if r.answer_usage
        )
    if any(r.judge_usage for r in grading):
        values["grading_requests"] = sum(r.judge_usage.requests for r in grading if r.judge_usage)
    if tokens:
        values["tokens_per_answer"] = statistics.fmean(tokens)
    return values


def run(
    client: httpx.Client,
    dataset: Path,
    judge: Judge,
    out_dir: Path,
    pause_s: float = 0.0,
    fixtures_dir: Path | None = None,
) -> tuple[SuiteResult, AnswersReport]:
    folder = out_dir / "answers"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{dataset.stem}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}.json"
    report = evaluate(
        client,
        GoldenSet.load(dataset),
        judge,
        dataset=str(dataset),
        pause_s=pause_s,
        fixtures_dir=fixtures_dir,
        report_path=path,
    )
    result = SuiteResult(
        suite="answers",
        dataset=str(dataset),
        dataset_sha256=file_sha256(dataset),
        lecture_id=report.lecture_id,
        config={
            "dataset_status": report.dataset_status,
            "answer_model": report.answer_model,
            "judge_model": report.judge_model,
            "judge_prompt": judge.prompt.fingerprint,
            "on_target_s": ON_TARGET_S,
        },
        metrics=metrics(report),
        report=str(path),
    )
    return result, report


def to_markdown(report: AnswersReport) -> str:
    values = metrics(report)
    lines = [
        f"{len(report.results)} questions, answered by {report.answer_model}, judged by "
        f"{report.judge_model} (not yet calibrated against hand grades).",
        f"Dataset status `{report.dataset_status or 'unknown'}`.",
        "",
        "| Metric | Value |",
        "|---|---|",
    ]
    lines += [f"| {name} | {_show(name, value)} |" for name, value in values.items()]
    wrong = [
        r
        for r in report.results
        if r.error
        or (r.judgement and r.judgement.verdict != "correct")
        or (r.kind != "unanswerable" and r.judgement and r.judgement.declined)
    ]
    if wrong:
        lines += ["", "Not fully right:"]
        lines += [
            f"- {r.id} ({_label(r)}): " + (r.judgement.reason if r.judgement else r.error or "")
            for r in wrong
        ]
    return "\n".join(lines)


def _label(r: AnswerCheck) -> str:
    if r.judgement is None:
        return "error"
    return "declined" if r.judgement.declined else r.judgement.verdict


def _show(name: str, value: float) -> str:
    if name.startswith("estimated_usd_"):
        return f"${value:.6f}"
    if name.endswith(("_requests", "_unknown")):
        return f"{value:.0f}"
    if name.endswith("_ms"):
        return f"{value / 1000:.1f} s"
    if name in {
        "errors",
        "tokens_per_answer",
        "questions",
        "answered",
        "attempted_answerable",
        "citations",
    }:
        return f"{value:.0f}"
    return f"{value:.2f}"
