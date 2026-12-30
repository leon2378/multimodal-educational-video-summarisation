"""Temporal worker: `lecture-worker --queues cpu,llm` (CPU worker) or `--queues gpu`.

Each queue a process serves gets its own Worker. The GPU queue runs one activity at a time: a
6 GB card holds one speech model, not two.
"""

import argparse
import asyncio
import base64
import binascii
import contextlib
import logging
import sys
import tempfile
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from opentelemetry import metrics
from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor
from opentelemetry.metrics import CallbackOptions, Observation
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from temporalio.client import Client
from temporalio.contrib.opentelemetry import TracingInterceptor
from temporalio.contrib.pydantic import pydantic_data_converter
from temporalio.runtime import OpenTelemetryConfig, Runtime, TelemetryConfig
from temporalio.worker import ResourceBasedSlotConfig, Worker, WorkerTuner

from lecture_core import telemetry
from lecture_core.db import create_engine, create_sessionmaker
from lecture_core.processing import QUEUE_ASR_CACHE, QUEUE_CPU, QUEUE_GPU, QUEUE_LLM
from lecture_core.settings import Settings
from lecture_core.storage import ObjectStorage
from lecture_llm.agents import LectureLLM, Prompts
from lecture_llm.models import make_model
from lecture_llm.settings import LLMSettings
from lecture_llm.telemetry import instrument_agents
from lecture_perception.asr import FasterWhisperTranscriber, ModalTranscriber, WhisperConfig
from lecture_pipeline.settings import PipelineSettings
from lecture_pipeline.temporal.activities import (
    FetchSettings,
    PipelineActivities,
    Resources,
    SearchResources,
)
from lecture_pipeline.temporal.workflow import ProcessLecture
from lecture_rag.services import SearchServices

QUEUES = (QUEUE_CPU, QUEUE_GPU, QUEUE_LLM)


class WorkerSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Source videos are downloaded here once per worker, named by their SHA-256.
    worker_media_dir: Path = Path(tempfile.gettempdir()) / "lecture-media"
    detailed_slides: bool = False
    chunk_overlap_words: int = Field(default=0, ge=0, le=40)
    worker_cpu_concurrency: int = Field(default=4, ge=1)
    worker_autoscale: bool = False
    worker_llm_concurrency: int = 4
    worker_chapter_concurrency: int = Field(default=2, ge=1, le=8)


def build_resources(queues: Sequence[str], traced: bool = False) -> Resources:
    """Only what these queues need: the GPU worker loads no LLM, the CPU worker no speech model."""
    settings = Settings()
    worker = WorkerSettings()
    resources = Resources(storage=ObjectStorage(settings), media_dir=worker.worker_media_dir)
    resources.detailed_slides = worker.detailed_slides
    if QUEUE_CPU in queues or QUEUE_LLM in queues:
        engine = create_engine(settings)
        if traced:
            telemetry.trace_queries(engine.sync_engine)
        resources.sessionmaker = create_sessionmaker(engine)
    if QUEUE_CPU in queues:
        resources.overlap_words = worker.chunk_overlap_words
        search = SearchServices.from_settings(settings)
        resources.search = SearchResources(search.index, search.dense, search.sparse)
        pipeline = PipelineSettings()
        cookies, proxy = pipeline.youtube_cookies_b64, pipeline.youtube_proxy
        resources.fetch = FetchSettings(
            max_duration_s=pipeline.fetch_max_duration_s,
            timeout_s=pipeline.fetch_timeout_s,
            youtube_cookies=_decoded(cookies.get_secret_value()) if cookies else None,
            youtube_proxy=proxy.get_secret_value() or None if proxy else None,
        )
    if QUEUE_LLM in queues:
        resources.slide_reader = PipelineSettings().slide_reader
        # Shared across every lecture on this worker. Separate from the activity pool,
        # since a draft activity waits for its chapters.
        resources.chapter_pool = ThreadPoolExecutor(
            worker.worker_chapter_concurrency, thread_name_prefix="chapter"
        )
        llm_settings = LLMSettings()
        prompts = Prompts.load(llm_settings.prompts_dir)
        resources.make_llm = lambda: LectureLLM(
            make_model(llm_settings), prompts, llm_settings.slides_per_request
        )
    if QUEUE_GPU in queues:
        resources.transcriber = build_transcriber(PipelineSettings())
    return resources


def build_transcriber(pipeline: PipelineSettings) -> FasterWhisperTranscriber | ModalTranscriber:
    config = WhisperConfig(
        model_path=pipeline.whisper_model_path,
        model_id=pipeline.whisper_model_id,
        device=pipeline.whisper_device,
        compute_type=pipeline.whisper_compute_type,
        batch_size=pipeline.whisper_batch_size,
        language=pipeline.whisper_language,
    )
    return (
        ModalTranscriber(config, pipeline.modal_asr_app)
        if pipeline.transcriber == "modal"
        else FasterWhisperTranscriber(config, keep_loaded=pipeline.whisper_keep_loaded)
    )


def _decoded(cookies_b64: str) -> str | None:
    """YOUTUBE_COOKIES_B64's cookies.txt. Unreadable, it's left out with a warning: YouTube
    links still work as far as YouTube lets them without cookies."""
    if not cookies_b64:
        return None
    try:
        return base64.b64decode(cookies_b64, validate=True).decode()
    except (binascii.Error, UnicodeDecodeError):
        logging.getLogger(__name__).warning(
            "YOUTUBE_COOKIES_B64 isn't base64 of a cookies.txt (base64 -w0 cookies.txt): unused"
        )
        return None


def cpu_tuner(settings: WorkerSettings) -> WorkerTuner | None:
    """Scale only CPU activity slots. GPU and paid model queues keep their own limits."""
    if not settings.worker_autoscale:
        return None
    return WorkerTuner.create_resource_based(
        target_cpu_usage=0.75,
        target_memory_usage=0.75,
        activity_config=ResourceBasedSlotConfig(
            minimum_slots=1, maximum_slots=settings.worker_cpu_concurrency
        ),
        workflow_config=ResourceBasedSlotConfig(minimum_slots=2, maximum_slots=16),
    )


def build_workers(
    client: Client, activities: PipelineActivities, queues: Sequence[str]
) -> list[Worker]:
    settings = WorkerSettings()
    workers = []
    if QUEUE_CPU in queues:
        workers.append(
            Worker(
                client,
                task_queue=QUEUE_CPU,
                workflows=[ProcessLecture],
                activities=[
                    activities.fetch_source,
                    activities.ingest,
                    activities.detect_slides,
                    activities.ocr_slides,
                    activities.build_timeline,
                    activities.assemble_notes,
                    activities.embed_segments,
                    activities.index_lecture,
                    activities.persist_results,
                    activities.finish_run,
                    activities.mark_failed,
                ],
                activity_executor=ThreadPoolExecutor(settings.worker_cpu_concurrency),
                tuner=cpu_tuner(settings),
                max_concurrent_activities=(
                    None if settings.worker_autoscale else settings.worker_cpu_concurrency
                ),
            )
        )
    if QUEUE_LLM in queues:
        activities.resources.ledger_loop = asyncio.get_running_loop()
        workers.append(
            Worker(
                client,
                task_queue=QUEUE_LLM,
                activities=[
                    activities.read_slides,
                    activities.plan_chapters,
                    activities.draft_notes,
                ],
                activity_executor=ThreadPoolExecutor(settings.worker_llm_concurrency),
                max_concurrent_activities=settings.worker_llm_concurrency,
            )
        )
    if QUEUE_GPU in queues:
        # A cached lecture can finish while the sole inference slot is busy. Co-locate
        # the lookup with the transcriber so both use the same resolved cache settings.
        workers.append(
            Worker(
                client,
                task_queue=QUEUE_ASR_CACHE,
                activities=[activities.lookup_transcript],
                activity_executor=ThreadPoolExecutor(1),
                max_concurrent_activities=1,
            )
        )
        workers.append(
            Worker(
                client,
                task_queue=QUEUE_GPU,
                activities=[activities.transcribe],
                activity_executor=ThreadPoolExecutor(1),
                max_concurrent_activities=1,
            )
        )
    return workers


async def connect(settings: Settings, traced_as: str | None = None) -> Client:
    """A Temporal client. Traced as a service, it carries trace context into workflows and
    activities, and Temporal's own metrics (task queue latency, slots in use) go to the same
    collector."""
    runtime = None
    if traced_as and settings.otel_endpoint:
        otlp = OpenTelemetryConfig(
            url=f"{settings.otel_endpoint.rstrip('/')}/v1/metrics", http=True
        )
        # Every worker's metrics come from "temporal-core-sdk"; the tag tells them apart.
        telemetry_config = TelemetryConfig(metrics=otlp, global_tags={"worker": traced_as})
        runtime = Runtime(telemetry=telemetry_config)
    return await Client.connect(
        settings.temporal_address,
        namespace=settings.temporal_namespace,
        data_converter=pydantic_data_converter,
        interceptors=[TracingInterceptor()] if traced_as else [],
        runtime=runtime,
    )


async def run(queues: Sequence[str]) -> None:
    settings = Settings()
    service = "lecture-gpu-worker" if QUEUE_GPU in queues else "lecture-cpu-worker"
    observed = telemetry.setup(service, settings)
    if observed.enabled:
        instrument_agents()
        HTTPXClientInstrumentor().instrument()
        if QUEUE_GPU in queues:
            _watch_gpu()
    client = await connect(settings, traced_as=service if observed.enabled else None)
    resources = build_resources(queues, traced=observed.enabled)
    workers = build_workers(client, PipelineActivities(resources), queues)
    logging.info("serving task queues: %s", ", ".join(worker.task_queue for worker in workers))
    try:
        await asyncio.gather(*(worker.run() for worker in workers))
    finally:
        if resources.transcriber is not None:
            resources.transcriber.close()
        if resources.chapter_pool is not None:
            # The chapter threads may still be waiting for ledger writes on this loop.
            await asyncio.to_thread(resources.chapter_pool.shutdown, wait=True, cancel_futures=True)
        observed.shutdown()


def _watch_gpu() -> None:
    """Sample device-wide memory and utilisation when the worker has NVML."""
    try:
        import pynvml

        pynvml.nvmlInit()
        device = pynvml.nvmlDeviceGetHandleByIndex(0)
    except Exception:
        logging.warning("no NVML: GPU memory won't be reported")
        return

    def observe(_options: CallbackOptions) -> Iterable[Observation]:
        yield Observation(pynvml.nvmlDeviceGetMemoryInfo(device).used)

    def utilization(_options: CallbackOptions) -> Iterable[Observation]:
        # Some virtual GPUs expose memory counters but no utilisation data.
        with contextlib.suppress(pynvml.NVMLError):
            yield Observation(pynvml.nvmlDeviceGetUtilizationRates(device).gpu / 100)

    meter = metrics.get_meter("lecture-summariser")
    meter.create_observable_gauge(
        "lecture.gpu.memory.used", callbacks=[observe], unit="By", description="GPU memory in use"
    )
    meter.create_observable_gauge(
        "lecture.gpu.busy_ratio",
        callbacks=[utilization],
        description="Fraction of time GPU is busy",
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="lecture-worker", description=__doc__)
    parser.add_argument(
        "--queues",
        default=f"{QUEUE_CPU},{QUEUE_LLM}",
        help=f"comma-separated task queues to serve, from: {', '.join(QUEUES)}",
    )
    args = parser.parse_args(argv)
    queues = [q.strip() for q in args.queues.split(",") if q.strip()]
    if unknown := [q for q in queues if q not in QUEUES]:
        parser.error(f"unknown queue(s): {', '.join(unknown)}")
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(run(queues))
    return 0


if __name__ == "__main__":
    sys.exit(main())
