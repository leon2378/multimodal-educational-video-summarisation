"""Activity inputs and outputs. Light on purpose: the workflow sandbox imports this module.

Activities hand each other stage-cache refs, not data. A 51-minute transcript with word
timings can pass Temporal's 2 MB payload limit, and the cache already holds every result.
"""

import uuid

from pydantic import BaseModel

from lecture_core.processing import StageInfo


class StageInput(BaseModel):
    revision: str | None = None
    cache_only: bool = False
    # Only LLM stages need the run identity. Legacy workflows omit it.
    run_id: uuid.UUID | None = None


class StageRef(StageInput):
    stage: str
    key: str


class FetchInput(BaseModel):
    lecture_id: uuid.UUID
    url: str
    source_key: str
    max_bytes: int
    title_from_source: bool


class StageOutcome(BaseModel):
    ref: StageRef
    info: StageInfo


class TranscriptLookup(BaseModel):
    hit: StageOutcome | None


class IngestOutcome(BaseModel):
    video_sha256: str
    probe: StageRef
    audio: StageRef
    info: list[StageInfo]


class SlidesInput(StageInput):
    source_key: str
    video_sha256: str
    probe: StageRef


class ReadSlidesInput(StageInput):
    slides: StageRef
    ocr: StageRef


class TimelineInput(StageInput):
    transcript: StageRef
    slides: StageRef
    readings: StageRef


class EmbedInput(StageRef):
    # Activities scheduled before incremental embedding carry only a StageRef.
    video_sha256: str | None = None


class DraftInput(StageInput):
    timeline: StageRef
    chapters: StageRef


class AssembleInput(StageInput):
    timeline: StageRef
    draft: StageRef


class IndexInput(BaseModel):
    lecture_id: uuid.UUID
    embeddings: StageRef
    notes: StageRef


class PersistInput(BaseModel):
    lecture_id: uuid.UUID
    run_id: uuid.UUID
    video_sha256: str
    probe: StageRef
    transcript: StageRef
    slides: StageRef
    readings: StageRef
    timeline: StageRef
    chapters: StageRef
    draft: StageRef
    notes: StageRef
    stages: list[StageInfo]
    preview: bool = False
    metered: bool = False


class FinishInput(BaseModel):
    revisions: dict[str, str] = {}
    lecture_id: uuid.UUID
    run_id: uuid.UUID
    stages: list[StageInfo]


class FailInput(BaseModel):
    lecture_id: uuid.UUID
    run_id: uuid.UUID
    error: str
    stages: list[StageInfo]
