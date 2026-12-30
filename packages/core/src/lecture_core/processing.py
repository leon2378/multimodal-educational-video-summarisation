"""What the API and the workers agree on: the workflow, its task queues, input and progress.

Kept in core so the API can start and query workflows by name without importing the pipeline
and its heavy dependencies (PyAV, faster-whisper, Pydantic AI).
"""

import uuid
from typing import Literal

from pydantic import BaseModel

WORKFLOW = "ProcessLecture"
PROGRESS_QUERY = "progress"
CANCEL_SIGNAL = "cancel_run"
RefreshStage = Literal[
    "asr", "slides", "ocr", "read_slides", "timeline", "chapters", "draft_notes", "notes", "embed"
]

# Workflow tasks and CPU activities share a queue. GPU work runs one at a time on a 6 GB card,
# and LLM calls get their own queue so rate limits never block media work.
QUEUE_CPU = "cpu"
QUEUE_GPU = "gpu"
QUEUE_ASR_CACHE = "asr-cache"
QUEUE_LLM = "llm"


def workflow_id(run_id: uuid.UUID) -> str:
    """Retries use the same identity, even if a previous execution is still closing."""
    return f"process-{run_id}"


class ProcessInput(BaseModel):
    lecture_id: uuid.UUID
    run_id: uuid.UUID
    source_key: str
    # A lecture given as a link: downloaded to source_key first, unless it's there already, up
    # to max_bytes. When the title was made up from the link, the video's own replaces it.
    source_url: str | None = None
    max_bytes: int | None = None
    title_from_source: bool = False
    revisions: dict[str, str] = {}
    cache_only: bool = False


class StageInfo(BaseModel):
    stage: str
    seconds: float
    cached: bool


class Progress(BaseModel):
    status: Literal["running", "succeeded", "failed"] = "running"
    running: list[str] = []
    done: list[StageInfo] = []
    error: str | None = None
    waiting_seconds: int | None = None
    missing_pollers: list[str] = []
