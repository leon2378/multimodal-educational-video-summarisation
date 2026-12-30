"""Start processing and follow its progress (Phase 2b).

POST /v1/lectures/{id}/process   start the ProcessLecture workflow (idempotent)
GET  /v1/lectures/{id}/runs      processing runs, newest first
GET  /v1/lectures/{id}/events    progress as server-sent events, until the run ends
"""

import asyncio
import contextlib
import logging
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from weakref import WeakValueDictionary

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from starlette.datastructures import State
from temporalio.api.enums.v1 import TaskQueueType
from temporalio.api.taskqueue.v1 import TaskQueue
from temporalio.api.workflowservice.v1 import DescribeTaskQueueRequest
from temporalio.client import Client, WorkflowExecutionStatus
from temporalio.common import WorkflowIDConflictPolicy, WorkflowIDReusePolicy
from temporalio.exceptions import WorkflowAlreadyStartedError
from temporalio.service import RPCError, RPCStatusCode

from lecture_api import quotas
from lecture_api.access import lecture_or_404, own_lecture
from lecture_api.auth import SignedInDep, ViewerDep
from lecture_api.deps import SessionDep, SettingsDep, TemporalDep, connect_temporal
from lecture_api.schemas import ProgressEvent, RunOut, RunSpend
from lecture_core.models import Lecture, LectureStatus, PipelineRun, RunStatus, UsageEvent
from lecture_core.processing import (
    CANCEL_SIGNAL,
    PROGRESS_QUERY,
    QUEUE_CPU,
    QUEUE_GPU,
    QUEUE_LLM,
    WORKFLOW,
    ProcessInput,
    Progress,
    RefreshStage,
    StageInfo,
    workflow_id,
)

logger = logging.getLogger(__name__)
_RPC_TIMEOUT = timedelta(seconds=5)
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
    cache_only: bool = False,
) -> RunOut:
    """Idempotent: while a run is in progress, asking again returns that run. Only the
    lecture's owner (or an admin) can start one."""
    lecture = await own_lecture(session, lecture_id, viewer, lock=True)
    if (running := await _running_run(session, lecture_id)) is not None:
        if cache_only and not (running.dispatch_input or {}).get("cache_only"):
            raise HTTPException(status.HTTP_409_CONFLICT, "A regular run is already active.")
        await session.commit()
        await start_workflow(session, temporal, running)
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
    run = new_run(
        lecture,
        max_bytes=quotas.upload_limit(viewer, settings),
        revisions=revisions,
        refresh=refresh,
        cache_only=cache_only,
    )
    session.add(run)
    await session.commit()
    await start_workflow(session, temporal, run)
    return RunOut.model_validate(run)


def new_run(
    lecture: Lecture,
    *,
    max_bytes: int,
    title_from_source: bool = False,
    revisions: dict[str, str] | None = None,
    refresh: RefreshStage | None = None,
    cache_only: bool = False,
) -> PipelineRun:
    """Save the dispatch intent in the same transaction as the lecture state."""
    run_id = uuid.uuid4()
    selected = dict(revisions or {})
    if refresh:
        selected[refresh] = str(run_id)
    request = ProcessInput(
        lecture_id=lecture.id,
        run_id=run_id,
        source_key=lecture.source_key,
        source_url=lecture.source_url,
        max_bytes=max_bytes,
        title_from_source=title_from_source,
        revisions=selected,
        cache_only=cache_only,
    )
    lecture.status = LectureStatus.PROCESSING
    return PipelineRun(
        id=run_id,
        lecture_id=lecture.id,
        workflow_id=workflow_id(run_id),
        dispatch_input=request.model_dump(mode="json"),
        stages=[],
    )


async def start_workflow(session: AsyncSession, temporal: Client, run: PipelineRun) -> None:
    """An uncertain start stays recoverable. Temporal deduplicates even closed executions."""
    if run.dispatch_input is None or run.dispatched_at is not None:
        return
    request = ProcessInput.model_validate(run.dispatch_input)
    try:
        await temporal.start_workflow(
            WORKFLOW,
            request,
            id=run.workflow_id,
            task_queue=QUEUE_CPU,
            id_conflict_policy=WorkflowIDConflictPolicy.FAIL,
            id_reuse_policy=WorkflowIDReusePolicy.REJECT_DUPLICATE,
            rpc_timeout=_RPC_TIMEOUT,
        )
    except WorkflowAlreadyStartedError:
        pass  # The previous start succeeded but its acknowledgement was lost.
    except RPCError as error:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "Processing start is pending. Retry this lecture."
        ) from error
    await session.execute(
        update(PipelineRun)
        .where(PipelineRun.id == run.id, PipelineRun.dispatched_at.is_(None))
        .values(dispatched_at=datetime.now(UTC))
    )
    await session.commit()
    await session.refresh(run)


async def reconcile_runs(state: State) -> None:
    """Recover after API restarts, even when nobody is watching progress."""
    maker: async_sessionmaker[AsyncSession] = state.sessionmaker
    while True:
        try:
            async with maker() as session:
                runs = (
                    await session.scalars(
                        select(PipelineRun).where(PipelineRun.status == RunStatus.RUNNING)
                    )
                ).all()
            if runs:
                temporal = await connect_temporal(state)
                for run in runs:
                    try:
                        await reconcile_run(maker, temporal, run)
                    except Exception:
                        logger.exception("Could not reconcile processing run %s", run.id)
        except Exception:
            logger.warning("Processing recovery temporarily unavailable")
        await asyncio.sleep(30)


async def reconcile_run(
    maker: async_sessionmaker[AsyncSession], temporal: Client, run: PipelineRun
) -> None:
    if run.dispatch_input is not None and run.dispatched_at is None:
        async with maker() as session:
            pending = await session.get(PipelineRun, run.id)
            if pending is None or pending.status != RunStatus.RUNNING:
                return
            await session.commit()
            await start_workflow(session, temporal, pending)
    handle = temporal.get_workflow_handle(run.workflow_id)
    try:
        execution = await handle.describe(rpc_timeout=_RPC_TIMEOUT)
        matches = True
        if run.dispatch_input is None:
            # Older runs shared an ID. The last workflow for that lecture may be a different run.
            history = handle.fetch_history_events(page_size=1, rpc_timeout=_RPC_TIMEOUT)
            first = await anext(history)
            payloads = first.workflow_execution_started_event_attributes.input.payloads
            request = (await temporal.data_converter.decode(payloads, [ProcessInput]))[0]
            matches = request.run_id == run.id
        if not matches:
            reason = "No matching execution for this legacy run."
        elif execution.status == WorkflowExecutionStatus.RUNNING:
            return
        else:
            outcome = execution.status.name if execution.status else "unknown status"
            reason = f"Workflow ended with {outcome} before saving its outcome."
    except RPCError as error:
        if error.status != RPCStatusCode.NOT_FOUND:
            raise
        reason = "Processing workflow is missing."
    # A worker may have published its outcome while the RPC was in flight.
    async with maker() as session, session.begin():
        current = await session.get(PipelineRun, run.id, with_for_update=True)
        if current is None or current.status != RunStatus.RUNNING:
            return
        current.status = RunStatus.FAILED
        current.finished_at = datetime.now(UTC)
        current.error = f"{reason} Retry processing."
        lecture = await session.get(Lecture, current.lecture_id)
        if lecture is not None:
            lecture.status = LectureStatus.FAILED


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
    runs = (
        await session.scalars(
            select(PipelineRun)
            .where(PipelineRun.lecture_id == lecture_id)
            .order_by(PipelineRun.started_at.desc())
            .limit(20)
        )
    ).all()
    result = [RunOut.model_validate(run) for run in runs]
    # Historical runs only have the cached reference total. Avoid inventing a zero bill.
    spend = {
        item.id: RunSpend(cached_stages=[s.stage for s in item.stages if s.cached])
        for item, run in zip(result, runs, strict=True)
        if run.dispatch_input is not None
    }
    if spend:
        events = await session.scalars(select(UsageEvent).where(UsageEvent.scope_id.in_(spend)))
        for event in events:
            if event.scope_id is None:
                continue
            total = spend[event.scope_id]
            if event.usage is not None:
                total.requests += int(event.usage["requests"])
            if not event.cost_known:
                total.unknown += 1
                continue
            total.cost_usd += event.cost_usd
            if event.attempt and event.attempt > 1:
                total.retry_cost_usd += event.cost_usd
            purpose = event.purpose or "processing"
            total.by_purpose[purpose] = total.by_purpose.get(purpose, 0.0) + event.cost_usd
        for item in result:
            item.spend = spend.get(item.id)
    return result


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
        await _queue_status(temporal, run, progress)
    return ProgressEvent(lecture_status=lecture_status, run_id=run.id, progress=progress)


async def _queue_status(temporal: Client, run: PipelineRun, progress: Progress) -> None:
    """Distinguish an idle queue from a slow stage. Missing pollers are advisory."""
    if progress.status != "running":
        return
    if not progress.running and not progress.done:
        progress.waiting_seconds = max(0, int((datetime.now(UTC) - run.started_at).total_seconds()))
    queues = {
        QUEUE_GPU
        if stage == "asr"
        else QUEUE_LLM
        if stage in {"read_slides", "chapters", "draft_notes"}
        else QUEUE_CPU
        for stage in progress.running
    }
    for queue in sorted(queues or {QUEUE_CPU}):
        kind = (
            TaskQueueType.TASK_QUEUE_TYPE_ACTIVITY
            if progress.running
            else TaskQueueType.TASK_QUEUE_TYPE_WORKFLOW
        )
        with contextlib.suppress(RPCError):
            info = await temporal.workflow_service.describe_task_queue(
                DescribeTaskQueueRequest(
                    namespace=temporal.namespace,
                    task_queue=TaskQueue(name=queue),
                    task_queue_type=kind,
                ),
                timeout=timedelta(seconds=2),
            )
            if not info.pollers:
                progress.missing_pollers.append(queue)
