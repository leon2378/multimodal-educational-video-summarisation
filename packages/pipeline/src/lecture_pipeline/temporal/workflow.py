"""ProcessLecture: one workflow per lecture, orchestrating the stage activities.

Workflow code must be deterministic, so it only sequences activities and tracks progress; all
I/O happens in activities. Speech recognition (GPU queue) runs in parallel with the slides
(detection and OCR on the CPU queue, then reading on the LLM queue), and embedding for search
in parallel with writing the notes.
"""

import asyncio
import uuid
from datetime import timedelta
from typing import Any

from temporalio import workflow
from temporalio.common import RetryPolicy
from temporalio.exceptions import ActivityError, ApplicationError, TimeoutType
from temporalio.exceptions import TimeoutError as TemporalTimeoutError

with workflow.unsafe.imports_passed_through():
    from lecture_core.processing import (
        CANCEL_SIGNAL,
        PROGRESS_QUERY,
        QUEUE_ASR_CACHE,
        QUEUE_CPU,
        QUEUE_GPU,
        QUEUE_LLM,
        WORKFLOW,
        ProcessInput,
        Progress,
        StageInfo,
    )
    from lecture_pipeline.temporal.contracts import (
        AssembleInput,
        DraftInput,
        EmbedInput,
        FailInput,
        FetchInput,
        FinishInput,
        IndexInput,
        IngestOutcome,
        PersistInput,
        ReadSlidesInput,
        SlidesInput,
        StageInput,
        StageOutcome,
        StageRef,
        TimelineInput,
        TranscriptLookup,
    )

# Bad input (not a video, no audio, a link that can't be downloaded) fails the run at once
# instead of retrying.
NON_RETRYABLE = ["MediaError", "FetchError", "CacheMiss"]


class _Stopped(Exception):
    pass


@workflow.defn(name=WORKFLOW)
class ProcessLecture:
    def __init__(self) -> None:
        self._progress = Progress()
        self._stops: set[str] = set()
        self._run_id = ""
        self._revisions: dict[str, str] = {}
        self._cache_only = False
        self._metered_run: uuid.UUID | None = None

    @workflow.signal(name=CANCEL_SIGNAL)
    def cancel_run(self, run_id: str) -> None:
        # A delayed request for an earlier run must never stop its replacement.
        self._stops.add(run_id)

    @workflow.query(name=PROGRESS_QUERY)
    def progress(self) -> Progress:
        return self._progress

    @workflow.run
    async def run(self, request: ProcessInput) -> Progress:
        self._run_id = str(request.run_id)
        self._revisions = request.revisions
        self._cache_only = request.cache_only
        # The entire run uses one accounting boundary, including on replay.
        if workflow.patched("meter-model-operations-v1"):
            self._metered_run = request.run_id
        try:
            await self._pipeline(request)
        except (ActivityError, _Stopped) as error:
            message = str(error.cause or error) if isinstance(error, ActivityError) else str(error)
            self._progress.status, self._progress.error = "failed", message
            self._progress.running = []
            await workflow.execute_activity(
                "mark_failed",
                FailInput(
                    lecture_id=request.lecture_id,
                    run_id=request.run_id,
                    error=message,
                    stages=self._progress.done,
                ),
                task_queue=QUEUE_CPU,
                start_to_close_timeout=timedelta(minutes=2),
            )
            raise ApplicationError(f"processing failed: {message}", non_retryable=True) from error
        self._progress.status = "succeeded"
        return self._progress

    async def _pipeline(self, request: ProcessInput) -> None:
        if request.source_url is not None and not request.cache_only:
            # A lecture given as a link: into storage first, as if it had been uploaded.
            self._progress.done.append(
                await self._step(
                    ["fetch"],
                    "fetch_source",
                    FetchInput(
                        lecture_id=request.lecture_id,
                        url=request.source_url,
                        source_key=request.source_key,
                        max_bytes=request.max_bytes or 0,
                        title_from_source=request.title_from_source,
                    ),
                    StageInfo,
                    QUEUE_CPU,
                    minutes=70,
                    heartbeat_minutes=5,
                )
            )
        ingest = await self._step(
            ["probe", "audio"], "ingest", request, IngestOutcome, QUEUE_CPU, minutes=30
        )
        self._progress.done += ingest.info

        transcript, (slides, readings) = await asyncio.gather(
            self._stage(
                "asr", "transcribe", ingest.audio, QUEUE_GPU, minutes=120, heartbeat_minutes=5
            ),
            self._slides(request, ingest),
        )
        timeline = await self._stage(
            "timeline",
            "build_timeline",
            TimelineInput(transcript=transcript, slides=slides, readings=readings),
            QUEUE_CPU,
            minutes=10,
        )
        # Keep old histories replayable when an in-flight worker is upgraded.
        early = workflow.patched("study-before-search-v1")

        async def study() -> PersistInput:
            chapters, draft, notes = await self._notes(timeline)
            materials = PersistInput(
                lecture_id=request.lecture_id,
                run_id=request.run_id,
                video_sha256=ingest.video_sha256,
                probe=ingest.probe,
                transcript=transcript,
                slides=slides,
                readings=readings,
                timeline=timeline,
                chapters=chapters,
                draft=draft,
                notes=notes,
                stages=self._progress.done,
                preview=early,
                metered=self._metered_run is not None,
            )
            if early:
                started = workflow.now()
                await self._step(
                    ["save"], "persist_results", materials, type(None), QUEUE_CPU, minutes=5
                )
                elapsed = (workflow.now() - started).total_seconds()
                self._progress.done.append(StageInfo(stage="save", seconds=elapsed, cached=False))
            return materials

        embed_input = EmbedInput(
            stage=timeline.stage, key=timeline.key, video_sha256=ingest.video_sha256
        )
        embeddings, materials = await asyncio.gather(
            self._stage("embed", "embed_segments", embed_input, QUEUE_CPU, minutes=30),
            study(),
        )
        # Indexed before the lecture is marked ready, so a ready lecture is searchable.
        self._progress.done.append(
            await self._step(
                ["index"],
                "index_lecture",
                IndexInput(
                    lecture_id=request.lecture_id, embeddings=embeddings, notes=materials.notes
                ),
                StageInfo,
                QUEUE_CPU,
                minutes=10,
            )
        )
        if early:
            finish = FinishInput(
                lecture_id=request.lecture_id,
                run_id=request.run_id,
                stages=self._progress.done,
                revisions=request.revisions,
            )
            await self._step(["finish"], "finish_run", finish, type(None), QUEUE_CPU, minutes=5)
        else:
            materials.stages = self._progress.done
            await self._step(
                ["save"], "persist_results", materials, type(None), QUEUE_CPU, minutes=5
            )

    async def _slides(
        self, request: ProcessInput, ingest: IngestOutcome
    ) -> tuple[StageRef, StageRef]:
        """Find the slides, OCR them, then read them. Reading needs only the slides, so it
        doesn't wait for speech recognition."""
        slides = await self._stage(
            "slides",
            "detect_slides",
            SlidesInput(
                source_key=request.source_key,
                video_sha256=ingest.video_sha256,
                probe=ingest.probe,
            ),
            QUEUE_CPU,
            minutes=30,
        )
        ocr = await self._stage("ocr", "ocr_slides", slides, QUEUE_CPU, minutes=30)
        readings = await self._stage(
            "read_slides",
            "read_slides",
            ReadSlidesInput(slides=slides, ocr=ocr),
            QUEUE_LLM,
            minutes=30,
        )
        return slides, readings

    async def _notes(self, timeline: StageRef) -> tuple[StageRef, StageRef, StageRef]:
        chapters = await self._stage("chapters", "plan_chapters", timeline, QUEUE_LLM, minutes=15)
        draft = await self._stage(
            "draft_notes",
            "draft_notes",
            DraftInput(timeline=timeline, chapters=chapters),
            QUEUE_LLM,
            minutes=30,
        )
        notes = await self._stage(
            "notes",
            "assemble_notes",
            AssembleInput(timeline=timeline, draft=draft),
            QUEUE_CPU,
            minutes=5,
        )
        return chapters, draft, notes

    async def _stage(
        self,
        label: str,
        activity: str,
        arg: StageInput,
        queue: str,
        minutes: int,
        heartbeat_minutes: int | None = None,
    ) -> StageRef:
        if label in self._revisions:
            arg = arg.model_copy(update={"revision": self._revisions[label]})
        if self._cache_only:
            arg = arg.model_copy(update={"cache_only": True})
        if queue == QUEUE_LLM and self._metered_run is not None:
            arg = arg.model_copy(update={"run_id": self._metered_run})
        outcome = None
        if label == "asr" and workflow.patched("asr-cache-lookup-v1"):
            outcome = await self._cached_transcript(arg)
        if outcome is None:
            # Another job may have filled the cache while this one waited for inference.
            # The regular activity checks again, including when replaying old workflows.
            outcome = await self._step(
                [label], activity, arg, StageOutcome, queue, minutes, heartbeat_minutes
            )
        self._progress.done.append(outcome.info)
        return outcome.ref

    async def _cached_transcript(self, audio: StageInput) -> StageOutcome | None:
        try:
            lookup = await self._step(
                ["asr"],
                "lookup_transcript",
                audio,
                TranscriptLookup,
                QUEUE_ASR_CACHE,
                minutes=1,
                schedule_to_start_timeout=timedelta(seconds=5),
            )
        except ActivityError as error:
            # During a rolling upgrade the old speech worker only polls the GPU queue.
            if (
                isinstance(error.cause, TemporalTimeoutError)
                and error.cause.type == TimeoutType.SCHEDULE_TO_START
            ):
                return None
            raise
        return lookup.hit

    async def _step[T](
        self,
        labels: list[str],
        activity: str,
        arg: Any,
        result_type: type[T],
        queue: str,
        minutes: int,
        heartbeat_minutes: int | None = None,
        schedule_to_start_timeout: timedelta | None = None,
    ) -> T:
        # Replacement of the index is the commit point. Once started, always finish it.
        if self._run_id in self._stops and activity != "finish_run":
            raise _Stopped("Processing cancelled at a stage boundary.")
        self._progress.running += labels
        try:
            result: T = await workflow.execute_activity(
                activity,
                arg,
                result_type=result_type,
                task_queue=queue,
                schedule_to_start_timeout=schedule_to_start_timeout,
                start_to_close_timeout=timedelta(minutes=minutes),
                heartbeat_timeout=(
                    timedelta(minutes=heartbeat_minutes) if heartbeat_minutes else None
                ),
                retry_policy=RetryPolicy(
                    maximum_attempts=3, non_retryable_error_types=NON_RETRYABLE
                ),
            )
        finally:
            self._progress.running = [r for r in self._progress.running if r not in labels]
        return result
