"""Q&A over a lecture or a whole course (docs/blueprint.md, section 5).

POST /v1/lectures/{id}/ask      a streamed answer that cites the lecture as [mm:ss]
POST /v1/courses/{id}/ask       the same across a course's processed lectures, citing [L2 mm:ss]
GET  /v1/lectures/{id}/threads  a lecture's conversations, most recent first
GET  /v1/courses/{id}/threads   a course's conversations, most recent first
GET  /v1/threads/{id}           one conversation with its questions and answers
DELETE /v1/threads/{id}         delete a conversation, with its answers and ratings
POST /v1/feedback               thumbs up or down on an answer, with an optional reason

A follow-up is made standalone before search. For a single lecture, nearby timeline
segments can fill gaps in the search results. Citations are checked against the sources
shown to the model and, for one lecture, chapter starts in its outline.
"""

import asyncio
import logging
import time
import uuid
from collections.abc import AsyncGenerator, Sequence
from contextlib import aclosing
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal

import anyio
import httpx
from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from pydantic_ai.exceptions import ModelHTTPError
from sqlalchemy import ColumnElement, and_, func, or_, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from starlette.concurrency import run_in_threadpool
from starlette.types import Send

from lecture_api import quotas
from lecture_api.access import (
    course_or_404,
    lecture_or_404,
    own_threads,
    readable,
    thread_or_404,
)
from lecture_api.auth import SignedInDep, Viewer
from lecture_api.deps import AnswererDep, SearcherDep, SessionDep, SettingsDep
from lecture_api.qa_context import ranked_limit, with_context
from lecture_api.schemas import (
    AskDelta,
    AskDone,
    AskError,
    AskEvent,
    AskRequest,
    AskSources,
    AskStart,
    FeedbackIn,
    FeedbackOut,
    MessageOut,
    SourceOut,
    ThreadDetail,
    ThreadOut,
)
from lecture_core import metrics
from lecture_core.models import (
    Feedback,
    Lecture,
    LectureStatus,
    MessageRole,
    QAMessage,
    QAThread,
    SlideRow,
    SummaryRow,
    TranscriptSegmentRow,
    UsageKind,
)
from lecture_core.notes import StudyNotes
from lecture_core.qa import ChatTurn, Outline, Passage, Sentence, find_citations, label_lectures
from lecture_core.settings import Settings
from lecture_core.timeline import SlideReading
from lecture_llm.agents import Usage
from lecture_llm.ledger import UsageLedger
from lecture_llm.qa import AnswerLLM, FittedEvidence, fit_passages, fitted_evidence
from lecture_llm.telemetry import record_usage
from lecture_rag.index import Hit
from lecture_rag.search import Searcher, SearchMode

router = APIRouter(tags=["qa"])
logger = logging.getLogger(__name__)

# A sentence's first word can start a little before its segment's recorded start.
_SENTENCE_SLACK_S = 0.5
_ASK_RESPONSES: dict[int | str, dict[str, Any]] = {
    200: {
        "model": AskEvent,
        "description": "Server-sent events. Each `data:` line is an AskEvent as JSON: "
        "start, sources, the answer in deltas, then done (or error).",
    }
}


@dataclass(frozen=True)
class _Scope:
    """What an answer draws on: one lecture, or the processed lectures of a course."""

    lecture_ids: list[uuid.UUID]
    titles: dict[uuid.UUID, str]
    course_id: uuid.UUID | None = None
    # Each lecture's number in the course, as the course page lists them.
    numbers: dict[uuid.UUID, int] = field(default_factory=dict)

    @property
    def lecture_id(self) -> uuid.UUID | None:
        return None if self.course_id else self.lecture_ids[0]

    @property
    def nothing_found(self) -> str:
        where = "course" if self.course_id else "lecture"
        return f"I couldn't find anything about that in this {where}."


@router.post(
    "/lectures/{lecture_id}/ask", response_class=StreamingResponse, responses=_ASK_RESPONSES
)
async def ask(
    lecture_id: uuid.UUID,
    body: AskRequest,
    request: Request,
    viewer: SignedInDep,
    session: SessionDep,
    settings: SettingsDep,
    searcher: SearcherDep,
    answerer: AnswererDep,
) -> StreamingResponse:
    """Answer a question from the lecture, citing it as [mm:ss]. The question and answer are
    saved in a thread; send its `thread_id` to ask a follow-up. An answer the client
    disconnects from isn't saved. Needs sign-in, within the user's quota of questions."""
    lecture = await lecture_or_404(session, lecture_id, viewer)
    if lecture.status != LectureStatus.READY:
        raise HTTPException(status.HTTP_409_CONFLICT, "The lecture hasn't been processed yet.")
    await quotas.check_question(session, viewer, settings)
    scope = _Scope(lecture_ids=[lecture_id], titles={lecture_id: lecture.title})
    return await _ask(body, scope, viewer, request, session, settings, searcher, answerer)


@router.post("/courses/{course_id}/ask", response_class=StreamingResponse, responses=_ASK_RESPONSES)
async def ask_course(
    course_id: uuid.UUID,
    body: AskRequest,
    request: Request,
    viewer: SignedInDep,
    session: SessionDep,
    settings: SettingsDep,
    searcher: SearcherDep,
    answerer: AnswererDep,
) -> StreamingResponse:
    """Answer a question from every processed lecture in the course the caller may read.
    Citations name the lecture by its number in the course, like [L2 12:34] for the second
    one listed; each source's `lecture_label` says which lecture is L2."""
    await course_or_404(session, course_id, viewer)
    # In the course page's order (routes.courses), so [L3 12:34] is the lecture listed third.
    in_course = (
        await session.execute(
            select(Lecture.id, Lecture.title, Lecture.status)
            .where(Lecture.course_id == course_id, readable(Lecture, viewer))
            .order_by(Lecture.created_at, Lecture.id)
        )
    ).all()
    lectures = [lecture for lecture in in_course if lecture.status == LectureStatus.READY]
    if not lectures:
        raise HTTPException(
            status.HTTP_409_CONFLICT, "None of the course's lectures has been processed yet."
        )
    scope = _Scope(
        lecture_ids=[lecture.id for lecture in lectures],
        titles={lecture.id: lecture.title for lecture in lectures},
        course_id=course_id,
        numbers={lecture.id: number for number, lecture in enumerate(in_course, 1)},
    )
    await quotas.check_question(session, viewer, settings)
    return await _ask(body, scope, viewer, request, session, settings, searcher, answerer)


@router.get("/lectures/{lecture_id}/threads")
async def list_threads(
    lecture_id: uuid.UUID, session: SessionDep, viewer: SignedInDep
) -> list[ThreadOut]:
    """The caller's conversations about the lecture."""
    await lecture_or_404(session, lecture_id, viewer)
    return await _threads(session, QAThread.lecture_id == lecture_id, own_threads(viewer))


@router.get("/courses/{course_id}/threads")
async def list_course_threads(
    course_id: uuid.UUID, session: SessionDep, viewer: SignedInDep
) -> list[ThreadOut]:
    """The caller's conversations about the course."""
    await course_or_404(session, course_id, viewer)
    return await _threads(session, QAThread.course_id == course_id, own_threads(viewer))


@router.get("/threads/{thread_id}")
async def get_thread(
    thread_id: uuid.UUID, session: SessionDep, viewer: SignedInDep
) -> ThreadDetail:
    thread = await thread_or_404(session, thread_id, viewer)
    messages = (
        await session.scalars(
            select(QAMessage).where(QAMessage.thread_id == thread_id).order_by(QAMessage.created_at)
        )
    ).all()
    ratings = {
        feedback.message_id: FeedbackOut.model_validate(feedback)
        for feedback in await session.scalars(
            select(Feedback).where(Feedback.message_id.in_([m.id for m in messages]))
        )
    }
    return ThreadDetail(
        **ThreadOut.model_validate(thread).model_dump(),
        messages=[
            MessageOut.model_validate(message).model_copy(
                update={"feedback": ratings.get(message.id)}
            )
            for message in messages
        ],
    )


@router.delete("/threads/{thread_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_thread(thread_id: uuid.UUID, session: SessionDep, viewer: SignedInDep) -> None:
    await session.delete(await thread_or_404(session, thread_id, viewer))
    await session.commit()


@router.post("/feedback")
async def feedback(body: FeedbackIn, session: SessionDep, viewer: SignedInDep) -> FeedbackOut:
    """Rate one of the caller's answers. Rating it again replaces the earlier rating."""
    message = await session.get(QAMessage, body.message_id)
    if message is None or message.role != MessageRole.ASSISTANT:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Answer not found.")
    await thread_or_404(session, message.thread_id, viewer)
    upsert = (
        insert(Feedback)
        .values(message_id=body.message_id, rating=body.rating, reason=body.reason)
        .on_conflict_do_update(
            index_elements=[Feedback.message_id],
            set_={"rating": body.rating, "reason": body.reason, "updated_at": func.now()},
        )
        .returning(Feedback)
    )
    saved = await session.scalar(upsert, execution_options={"populate_existing": True})
    await session.commit()
    metrics.feedback.add(1, {"rating": body.rating.value})
    return FeedbackOut.model_validate(saved)


async def _ask(
    body: AskRequest,
    scope: _Scope,
    viewer: Viewer,
    request: Request,
    session: AsyncSession,
    settings: Settings,
    searcher: Searcher,
    answerer: AnswerLLM,
) -> StreamingResponse:
    """Save the question in its thread (a new one unless `thread_id` names one), then stream
    the answer."""
    history: list[ChatTurn] = []
    if body.thread_id is None:
        thread = QAThread(
            lecture_id=scope.lecture_id,
            course_id=scope.course_id,
            user_id=viewer.user_id,
            title=_title(body.question),
        )
        session.add(thread)
        await session.flush()
    else:
        found = await thread_or_404(session, body.thread_id, viewer)
        if (found.lecture_id, found.course_id) != (scope.lecture_id, scope.course_id):
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Thread not found.")
        thread = found
        thread.updated_at = datetime.now(UTC)
        history = await _history(session, thread.id, settings.qa_history_turns)
    question = QAMessage(thread_id=thread.id, role=MessageRole.USER, content=body.question)
    session.add(question)
    quotas.record(session, UsageKind.QUESTION, viewer.user_id)
    # The insert returns id and created_at. expire_on_commit=False keeps them available
    # without opening a second transaction for the lifetime of the streamed response.
    await session.commit()

    events = _answer(
        question=question,
        user_id=viewer.user_id,
        evaluation=request.headers.get("X-Lecture-Eval"),
        history=history,
        scope=scope,
        sessionmaker=request.app.state.sessionmaker,
        searcher=searcher,
        answerer=answerer,
        settings=settings,
    )
    return _AnswerStream(
        events,
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


class _AnswerStream(StreamingResponse):
    """Close a suspended generator even when sending the last chunk failed."""

    body_iterator: AsyncGenerator[str, None]

    async def stream_response(self, send: Send) -> None:
        try:
            await super().stream_response(send)
        finally:
            with anyio.CancelScope(shield=True):
                await self.body_iterator.aclose()


class _EvidenceEvent(BaseModel):
    type: Literal["evidence"] = "evidence"
    evidence: FittedEvidence


class _FixtureEvent(BaseModel):
    type: Literal["fixture"] = "fixture"
    raw_deltas: list[str]


async def _threads(session: AsyncSession, *where: ColumnElement[bool]) -> list[ThreadOut]:
    threads = await session.scalars(
        select(QAThread).where(*where).order_by(QAThread.updated_at.desc()).limit(50)
    )
    return [ThreadOut.model_validate(thread) for thread in threads]


async def _answer(
    *,
    question: QAMessage,
    history: Sequence[ChatTurn],
    scope: _Scope,
    sessionmaker: async_sessionmaker[AsyncSession],
    searcher: Searcher,
    answerer: AnswerLLM,
    settings: Settings,
    user_id: uuid.UUID | None = None,
    evaluation: str | None = None,
) -> AsyncGenerator[str, None]:
    """The answer's events. The stream always ends with done or error, and the answer is saved
    either way."""
    started = time.monotonic()
    yield _sse(AskStart(thread_id=question.thread_id, question=MessageOut.model_validate(question)))
    answer = QAMessage(
        thread_id=question.thread_id,
        role=MessageRole.ASSISTANT,
        content="",
        model=answerer.model_name,
    )
    usage = Usage()
    ledger = UsageLedger(sessionmaker, question.id, user_id, answerer.model_name)
    raw_deltas: list[str] | None = [] if evaluation == "fixture" else None
    parts: list[str] = []
    passages: list[Passage] = []
    outline: Outline | None = None
    failure: str | None = None
    # Both search and the model can raise the same HTTP client errors.
    stage = "rewrite"
    try:
        query, used = await answerer.rewrite(question.content, history, ledger=ledger)
        usage = usage + used
        answer.search_query = query
        stage = "search"
        hits = await run_in_threadpool(
            searcher.search_course if scope.course_id is not None else searcher.search,
            query,
            lecture_ids=scope.lecture_ids,
            limit=(
                ranked_limit(query, settings.qa_passages)
                if scope.lecture_id is not None
                else settings.qa_passages
            ),
            mode=SearchMode(settings.search_mode),
        )
        stage = "passages"
        ranked = {(h.lecture_id, h.segment_id) for h in hits}
        revisions: dict[str, str] = {}
        async with sessionmaker() as session:
            if scope.lecture_id is not None:
                outline = await _outline(session, scope.lecture_id)
                hits = await with_context(session, scope.lecture_id, query, hits, outline)
                hits = hits[: settings.qa_passages + 4]
            passages = await _passages(session, hits)
            if scope.lecture_id is not None:
                # Keep sources, citation validation and the judge aligned with the prompt.
                passages = fit_passages(passages, settings.qa_passage_chars)
                hits = hits[: len(passages)]
            if evaluation in {"evidence", "fixture"} and passages:
                rows = await session.execute(
                    select(SummaryRow.lecture_id, SummaryRow.run_id).where(
                        SummaryRow.lecture_id.in_({p.lecture_id for p in passages}),
                        SummaryRow.kind == "study_notes",
                    )
                )
                revisions = {str(lid): str(run_id) for lid, run_id in rows if run_id}
        if scope.course_id is not None:
            passages = label_lectures(passages, scope.titles, scope.numbers)
        labels = {passage.lecture_id: passage.label for passage in passages}
        sources = [
            _source(hit, scope.titles.get(hit.lecture_id), labels.get(hit.lecture_id))
            for hit in hits
        ]
        answer.sources = [source.model_dump(mode="json") for source in sources]
        yield _sse(AskSources(search_query=query, sources=sources))
        fitted = fitted_evidence(passages, outline, ranked=ranked, revisions=revisions)
        if evaluation in {"evidence", "fixture"}:
            yield _sse(_EvidenceEvent(evidence=fitted))
        # The answer gets the question as it reads on its own, as search did: with the
        # conversation alone, the model took a follow-up's "summarise it" for the whole lecture.
        stage = "answer"
        deltas = (
            answerer.stream_answer(
                query,
                passages,
                history,
                usage,
                outline,
                ledger=ledger,
                fitted=fitted,
                raw_deltas=raw_deltas,
            )
            if passages
            else _just(scope.nothing_found)
        )
        async with aclosing(deltas):
            async for delta in deltas:
                if answer.first_token_ms is None:
                    answer.first_token_ms = _ms_since(started)
                parts.append(delta)
                yield _sse(AskDelta(text=delta))
        if settings.qa_verify_claims and passages and parts:
            warning = ""
            try:
                async with asyncio.timeout(20):
                    supported = await answerer.verify(
                        "".join(parts), passages, outline, usage, ledger=ledger
                    )
                if not supported:
                    warning = "Some claims could not be verified against their citations."
            except Exception:
                logger.exception("claim verification failed")
                warning = "The citation support check was unavailable."
            if warning:
                note = f"\n\n**Check the sources.** {warning}"
                parts.append(note)
                yield _sse(AskDelta(text=note))
    except Exception as error:  # The stream must still end, and say why.
        logger.exception("Q&A %s failed", stage)
        failure = _failure_message(stage, error)
    answer.error = failure
    answer.content = "".join(parts)
    answer.citations = [
        c.model_dump(mode="json") for c in find_citations(answer.content, passages, outline)
    ]
    answer.usage = usage.model_dump()
    answer.total_ms = _ms_since(started)
    record_usage(usage, answerer.model_name, "qa")
    outcome = {
        "scope": "course" if scope.course_id else "lecture",
        "outcome": "error" if failure else "done",
    }
    metrics.qa_answers.add(1, outcome)
    if answer.first_token_ms is not None:
        metrics.qa_first_token.record(answer.first_token_ms, outcome)
    async with sessionmaker() as session, session.begin():
        session.add(answer)
        thread = await session.get(QAThread, question.thread_id)
        if thread is not None:
            thread.updated_at = datetime.now(UTC)
        await session.flush()
    metrics.qa_duration.record(_ms_since(started), outcome)
    saved = MessageOut.model_validate(answer)
    if raw_deltas is not None and failure is None:
        yield _sse(_FixtureEvent(raw_deltas=raw_deltas))
    yield _sse(AskError(detail=failure, answer=saved) if failure else AskDone(answer=saved))


async def _passages(session: AsyncSession, hits: Sequence[Hit]) -> list[Passage]:
    """The retrieved segments with their sentences and slides, from the lectures' results."""
    if not hits:
        return []
    sentences = (
        await session.execute(
            select(
                TranscriptSegmentRow.lecture_id,
                TranscriptSegmentRow.start_s,
                TranscriptSegmentRow.text,
            )
            .where(
                or_(
                    *(
                        and_(
                            TranscriptSegmentRow.lecture_id == hit.lecture_id,
                            TranscriptSegmentRow.start_s >= hit.start_s - _SENTENCE_SLACK_S,
                            TranscriptSegmentRow.start_s < hit.end_s,
                        )
                        for hit in hits
                    )
                )
            )
            .order_by(TranscriptSegmentRow.start_s)
        )
    ).all()
    wanted = {(hit.lecture_id, hit.slide_id) for hit in hits if hit.slide_id is not None}
    slides: dict[tuple[uuid.UUID, int], SlideReading] = {}
    if wanted:
        for row in await session.scalars(
            select(SlideRow).where(
                or_(
                    *(
                        and_(SlideRow.lecture_id == lid, SlideRow.slide_id == sid)
                        for lid, sid in wanted
                    )
                )
            )
        ):
            slides[(row.lecture_id, row.slide_id)] = SlideReading(
                slide_id=row.slide_id,
                title=row.title,
                text=row.text,
                figure_description=row.figure_description,
                latex=row.latex,
                code=row.code,
                reader=row.reader,
            )
    passages = []
    for hit in hits:
        said = [
            # The half-second slack can cross a whole-second boundary. Keep a
            # copied time inside the passage even after the prompt rounds it down.
            Sentence(start_s=max(row.start_s, hit.start_s), text=row.text)
            for row in sentences
            if row.lecture_id == hit.lecture_id
            and hit.start_s - _SENTENCE_SLACK_S <= row.start_s < hit.end_s
        ]
        passages.append(
            Passage(
                lecture_id=hit.lecture_id,
                segment_id=hit.segment_id,
                start_s=hit.start_s,
                end_s=hit.end_s,
                chapter=hit.chapter,
                slide=slides.get((hit.lecture_id, hit.slide_id))
                if hit.slide_id is not None
                else None,
                # Results from before sentence-level transcripts: the segment as one line.
                sentences=said or [Sentence(start_s=hit.start_s, text=hit.transcript)],
            )
        )
    return passages


async def _outline(session: AsyncSession, lecture_id: uuid.UUID) -> Outline | None:
    """The lecture's summary and chapters, from its study notes."""
    row = await session.get(SummaryRow, (lecture_id, "study_notes"))
    if row is None:
        return None
    notes = StudyNotes.model_validate(row.content)
    return Outline(lecture_id=lecture_id, summary=notes.tldr, chapters=notes.chapters)


async def _history(session: AsyncSession, thread_id: uuid.UUID, turns: int) -> list[ChatTurn]:
    """The thread's last `turns` answered questions, oldest first."""
    if turns <= 0:
        return []
    # Walk the thread index backwards. A fixed row limit could miss good turns behind
    # failed or disconnected requests. Don't load sources, citations or usage JSON.
    messages = await session.stream(
        select(QAMessage.role, QAMessage.content, QAMessage.error)
        .where(QAMessage.thread_id == thread_id)
        .order_by(QAMessage.created_at.desc(), QAMessage.id.desc())
        .execution_options(yield_per=2 * turns)
    )
    history: list[ChatTurn] = []
    answer: str | None = None
    try:
        async for role, content, error in messages:
            if role == MessageRole.USER:
                if answer is not None:
                    history.append(ChatTurn(question=content, answer=answer))
                    if len(history) == turns:
                        break
                answer = None
            elif error is None and content:
                answer = content
    finally:
        await messages.close()
    return list(reversed(history))


def _source(hit: Hit, lecture_title: str | None, lecture_label: str | None) -> SourceOut:
    return SourceOut(
        lecture_id=hit.lecture_id,
        lecture_title=lecture_title,
        lecture_label=lecture_label,
        segment_id=hit.segment_id,
        start_s=hit.start_s,
        end_s=hit.end_s,
        slide_title=hit.slide_title,
        chapter=hit.chapter,
        score=hit.score,
    )


def _failure_message(stage: str, error: Exception) -> str:
    if stage == "search":
        return "Search is unavailable right now."
    if stage in ("rewrite", "answer"):
        code = None
        if isinstance(error, ModelHTTPError):
            code = error.status_code
        elif isinstance(error, httpx.HTTPStatusError):
            code = error.response.status_code
        if code in (429, 503):
            return "The language model is busy right now. Try again in a minute."
        if code in (408, 504) or isinstance(error, (httpx.TimeoutException, TimeoutError)):
            return "The language model timed out. Please try again."
        if isinstance(error, httpx.HTTPError):
            return "The language model is unavailable. Please try again."
    return "The answer couldn't be generated."


def _title(question: str, limit: int = 80) -> str:
    text = " ".join(question.split())
    return text if len(text) <= limit else text[: limit - 1].rsplit(" ", 1)[0] + "…"


def _ms_since(started: float) -> int:
    return round((time.monotonic() - started) * 1000)


def _sse(event: BaseModel) -> str:
    return f"data: {event.model_dump_json()}\n\n"


async def _just(text: str) -> AsyncGenerator[str, None]:
    yield text
