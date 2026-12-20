"""Start processing and follow its progress (Phase 2b).

POST /v1/lectures/{id}/process   start the ProcessLecture workflow (idempotent)
GET  /v1/lectures/{id}/runs      processing runs, newest first
GET  /v1/lectures/{id}/events    progress as server-sent events, until the run ends
"""

import asyncio
import contextlib
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import timedelta
from weakref import WeakValueDictionary

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from temporalio.client import Client
from temporalio.common import WorkflowIDConflictPolicy, WorkflowIDReusePolicy
from temporalio.service import RPCError

from lecture_api import quotas
from lecture_api.access import lecture_or_404, own_lecture
from lecture_api.auth import SignedInDep, ViewerDep
from lecture_api.deps import SessionDep, SettingsDep, TemporalDep
from lecture_api.schemas import ProgressEvent, RunOut
from lecture_core.models import Lecture, LectureStatus, PipelineRun, RunStatus
from lecture_core.processing import (
    CANCEL_SIGNAL,
    PROGRESS_QUERY,
    QUEUE_CPU,
    WORKFLOW,
    ProcessInput,
    Progress,
    RefreshStage,
    StageInfo,
    workflow_id,
)

router = APIRouter(prefix="/lectures", tags=["processing"])

_PROCESSABLE = {LectureStatus.UPLOADED, LectureStatus.READY, LectureStatus.FAILED}


@router.post("/{lecture_id}/process", status_code=status.HTTP_202_ACCEPTED)
async def process(
    lecture_id: uuid.UUID,
    viewer: SignedInDep,
    session: SessionDep,
    temporal: TemporalDep,
    settings: SettingsDep,
    refresh: RefreshStage | None = None,
) -> RunOut:
    """Idempotent: while a run is in progress, asking again returns that run. Only the
    lecture's owner (or an admin) can start one."""
    lecture = await own_lecture(session, lecture_id, viewer)
    if (running := await _running_run(session, lecture_id)) is not None:
        return RunOut.model_validate(running)
    await quotas.check_processing(session, viewer, settings)
    if lecture.status not in _PROCESSABLE:
        raise HTTPException(status.HTTP_409_CONFLICT, f"Lecture is {lecture.status}.")

    # A targeted refresh stays in effect on later runs. A failed refresh never replaces
    # a successful revision. Versions still change with the model or prompt.
    stages = await session.scalar(
        select(PipelineRun.stages)
        .where(PipelineRun.lecture_id == lecture_id, PipelineRun.status == RunStatus.SUCCEEDED)
        .order_by(PipelineRun.started_at.desc())
        .limit(1)
    )
    revisions = {s["stage"]: s["revision"] for s in stages or [] if s.get("revision")}
    previous_status = lecture.status
    run = PipelineRun(lecture_id=lecture_id, workflow_id=workflow_id(lecture_id), stages=[])
    session.add(run)
    lecture.status = LectureStatus.PROCESSING
    try:
        await session.commit()
    except IntegrityError:
        # Another request started a run between our check and this insert.
        await session.rollback()
        if (running := await _running_run(session, lecture_id)) is not None:
            return RunOut.model_validate(running)
        raise

    max_bytes = quotas.upload_limit(viewer, settings)
    if refresh:
        revisions[refresh] = str(run.id)
    await start_workflow(
        session, temporal, lecture, run, previous_status, max_bytes=max_bytes, revisions=revisions
    )
    await session.refresh(run)
    return RunOut.model_validate(run)


async def start_workflow(
    session: AsyncSession,
    temporal: Client,
    lecture: Lecture,
    run: PipelineRun,
    status_before: LectureStatus,
    *,
    max_bytes: int,
    title_from_source: bool = False,
    revisions: dict[str, str] | None = None,
) -> None:
    """Start the workflow for a run already saved, the lecture marked processing. A lecture
    given as a link is downloaded first, up to `max_bytes`. If Temporal can't be reached, the
    run fails, the lecture goes back to `status_before`, and the caller hears 503."""
    request = ProcessInput(
        lecture_id=lecture.id,
        run_id=run.id,
        source_key=lecture.source_key,
        source_url=lecture.source_url,
        max_bytes=max_bytes,
        title_from_source=title_from_source,
        revisions=revisions or {},
    )
    try:
        await temporal.start_workflow(
            WORKFLOW,
            request,
            id=run.workflow_id,
            task_queue=QUEUE_CPU,
            id_conflict_policy=WorkflowIDConflictPolicy.USE_EXISTING,
            id_reuse_policy=WorkflowIDReusePolicy.ALLOW_DUPLICATE,
        )
    except RPCError as error:
        run.status, run.error = RunStatus.FAILED, f"couldn't start processing: {error}"
        lecture.status = status_before
        await session.commit()
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "Processing is unavailable right now."
        ) from error


@router.post("/{lecture_id}/runs/{run_id}/cancel", status_code=status.HTTP_202_ACCEPTED)
async def cancel_run(
    lecture_id: uuid.UUID,
    run_id: uuid.UUID,
    session: SessionDep,
    temporal: TemporalDep,
    viewer: SignedInDep,
) -> RunOut:
    """Request a stop before the next stage. Index replacement always finishes once started."""
    await own_lecture(session, lecture_id, viewer)
    run = await _running_run(session, lecture_id)
    if run is None or run.id != run_id:
        raise HTTPException(status.HTTP_409_CONFLICT, "This run is no longer active.")
    await session.close()
    try:
        await temporal.get_workflow_handle(run.workflow_id).signal(
            CANCEL_SIGNAL, str(run_id), rpc_timeout=timedelta(seconds=5)
        )
    except RPCError as error:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Could not signal run.") from error
    return RunOut.model_validate(run)


@router.get("/{lecture_id}/runs")
async def list_runs(lecture_id: uuid.UUID, session: SessionDep, viewer: ViewerDep) -> list[RunOut]:
    await lecture_or_404(session, lecture_id, viewer)
    runs = await session.scalars(
        select(PipelineRun)
        .where(PipelineRun.lecture_id == lecture_id)
        .order_by(PipelineRun.started_at.desc())
        .limit(20)
    )
    return [RunOut.model_validate(run) for run in runs]


@dataclass
class _ProgressPoll:
    """One poll per active lecture per API process. The last subscriber owns its lifetime."""

    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    event: ProgressEvent | None = None
    expires: float = 0

    async def read(
        self, maker: async_sessionmaker[AsyncSession], temporal: Client, lecture_id: uuid.UUID
    ) -> ProgressEvent:
        async with self.lock:
            if self.event is not None and time.monotonic() < self.expires:
                return self.event
            event = await _progress_event(maker, temporal, lecture_id)
            # A new stream after a restart must never terminate on an earlier run's outcome.
            self.event = event if event.progress and event.progress.status == "running" else None
            self.expires = time.monotonic() + 1
            return event


@router.get(
    "/{lecture_id}/events",
    response_class=StreamingResponse,
    responses={
        200: {
            "model": ProgressEvent,
            "description": "Server-sent events. Each `data:` line is a ProgressEvent as JSON.",
        }
    },
)
async def events(
    lecture_id: uuid.UUID,
    request: Request,
    session: SessionDep,
    temporal: TemporalDep,
    viewer: ViewerDep,
) -> StreamingResponse:
    """Server-sent events: one JSON ProgressEvent per change, until the run finishes."""
    await lecture_or_404(session, lecture_id, viewer)
    # This request can outlive the entire workflow. Release its authorization connection
    # before the first poll, which needs a connection of its own even with a one-slot pool.
    await session.close()
    sessionmaker: async_sessionmaker[AsyncSession] = request.app.state.sessionmaker
    if not hasattr(request.app.state, "progress_polls"):
        request.app.state.progress_polls = WeakValueDictionary()
    polls: WeakValueDictionary[uuid.UUID, _ProgressPoll] = request.app.state.progress_polls
    poll = polls.setdefault(lecture_id, _ProgressPoll())

    async def stream() -> AsyncIterator[str]:
        last = None
        while not await request.is_disconnected():
            event = await poll.read(sessionmaker, temporal, lecture_id)
            data = event.model_dump_json()
            if data != last:
                yield f"data: {data}\n\n"
                last = data
            if event.progress is None or event.progress.status != "running":
                return
            await asyncio.sleep(1)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


async def _running_run(session: AsyncSession, lecture_id: uuid.UUID) -> PipelineRun | None:
    running: PipelineRun | None = await session.scalar(
        select(PipelineRun).where(
            PipelineRun.lecture_id == lecture_id, PipelineRun.status == RunStatus.RUNNING
        )
    )
    return running


async def _progress_event(
    sessionmaker: async_sessionmaker[AsyncSession],
    temporal: Client,
    lecture_id: uuid.UUID,
    ask_workflow: bool = True,
) -> ProgressEvent:
    async with sessionmaker() as session:
        # Who may watch was checked when the stream opened.
        result = await session.execute(
            select(Lecture.status, PipelineRun)
            .outerjoin(PipelineRun, PipelineRun.lecture_id == Lecture.id)
            .where(Lecture.id == lecture_id)
            .order_by(PipelineRun.started_at.desc())
            .limit(1)
        )
        row = result.one_or_none()
        if row is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Lecture not found.")
        lecture_status, run = row
    if run is None:
        return ProgressEvent(lecture_status=lecture_status, run_id=None, progress=None)
    progress = Progress(
        status=run.status.value,
        done=[StageInfo.model_validate(info) for info in run.stages],
        error=run.error,
    )
    if run.status == RunStatus.RUNNING and ask_workflow:
        # If no worker has picked the workflow up yet, report what the database knows.
        with contextlib.suppress(RPCError):
            progress = await temporal.get_workflow_handle(run.workflow_id).query(
                PROGRESS_QUERY, result_type=Progress, rpc_timeout=timedelta(seconds=2)
            )
        if progress.status != "running":
            # The run ended after the database was read. Its outcome is saved before the
            # workflow completes, so read it again rather than pair it with a stale status.
            fresh = await _progress_event(sessionmaker, temporal, lecture_id, ask_workflow=False)
            if fresh.progress is not None and fresh.progress.status != "running":
                return fresh
    return ProgressEvent(lecture_status=lecture_status, run_id=run.id, progress=progress)
