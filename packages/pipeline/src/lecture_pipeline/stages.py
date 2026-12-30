"""Pipeline stages, each a plain function through the stage cache (ADR 0001).

The local CLI calls them in order. In Phase 2b, Temporal activities wrap these same functions,
passing cache keys between them rather than payloads.
"""

import hashlib
import io
import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryFile
from typing import Literal, Protocol

from PIL import Image
from pydantic import BaseModel, JsonValue

from lecture_core.artifacts import file_sha256 as file_sha256
from lecture_core.notes import StudyNotes
from lecture_core.timeline import SlideDeck, SlideImage, SlideReading, Timeline, Transcript
from lecture_llm.agents import ChapterNotes, LectureLLM, Overview, Prompts, Usage
from lecture_llm.telemetry import record_usage
from lecture_perception import media
from lecture_perception.asr import Transcriber
from lecture_perception.ocr import (
    DeckOcr,
    RoutingConfig,
    SlideOCR,
    reading_from_ocr,
    recover_slide,
    route,
)
from lecture_perception.slides import DetectedSlide, DetectorConfig, detect_slides_to
from lecture_pipeline.assemble import ChapterRange, assemble, chapter_ranges
from lecture_pipeline.cache import ArtifactStore, StageCache, StageResult, StageSpec, files_prefix
from lecture_pipeline.fuse import build_timeline
from lecture_rag.chunks import CHUNKING_VERSION, build_chunks
from lecture_rag.encoders import ChunkEmbeddings, DenseEncoder, SparseEncoder, embed_chunks

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Context:
    cache: StageCache
    store: ArtifactStore


class AudioArtifact(BaseModel):
    key: str
    sha256: str
    size_bytes: int


# Who reads the slides: the vision LLM (every slide), OCR (every slide), or OCR with the slides
# it can't handle routed to the vision LLM (lecture_perception.ocr).
SlideReaderMode = Literal["vlm", "routed", "ocr"]


class SlideReadings(BaseModel):
    readings: list[SlideReading]
    usage: Usage
    # Slides sent to the vision LLM when routing, with the reasons.
    routed: dict[int, list[str]] = {}


class ChapterPlan(BaseModel):
    chapters: list[ChapterRange]
    usage: Usage


class ChapterDraft(BaseModel):
    chapter: ChapterRange
    notes: ChapterNotes


class ChapterResult(BaseModel):
    notes: ChapterNotes
    usage: Usage


class NotesDraft(BaseModel):
    """The LLM's output, before assembly. Cached apart from assembly, so changes to how notes
    are put together never re-run the LLM."""

    chapters: list[ChapterDraft]
    overview: Overview
    model: str
    usage: Usage
    # Incremental cost when the stage reused only some chapters. Older drafts record
    # just total usage and are still readable.
    uncached_usage: Usage | None = None


class NotesResult(BaseModel):
    notes: StudyNotes
    # Items the model cited to segments that don't exist.
    dropped: list[str]


PROBE = StageSpec("probe", "1")
SAMPLE_RATE = 16_000
AUDIO = StageSpec("audio", "1", params={"sample_rate": SAMPLE_RATE, "format": "flac"})
NOTES = StageSpec("notes", "4")


def timeline_spec(max_segment_s: float = 90.0) -> StageSpec:
    return StageSpec("timeline", "2", params={"max_segment_s": max_segment_s})


def probe(ctx: Context, video: Path, video_sha256: str) -> StageResult[media.MediaInfo]:
    return ctx.cache.run(
        PROBE,
        {"video": video_sha256},
        media.MediaInfo,
        lambda _key: media.probe(video),
    )


def audio(ctx: Context, video: Path, video_sha256: str) -> StageResult[AudioArtifact]:
    def compute(key: str) -> AudioArtifact:
        data = media.extract_audio(video, SAMPLE_RATE)
        audio_key = f"{files_prefix('audio', key)}/audio.flac"
        ctx.store.put_bytes(audio_key, data, "audio/flac")
        return AudioArtifact(
            key=audio_key, sha256=hashlib.sha256(data).hexdigest(), size_bytes=len(data)
        )

    return ctx.cache.run(AUDIO, {"video": video_sha256}, AudioArtifact, compute)


def transcription_spec(transcriber: Transcriber) -> StageSpec:
    return StageSpec("asr", "1", model=transcriber.model_id, params=transcriber.cache_params())


def transcribe(
    ctx: Context,
    audio: StageResult[AudioArtifact],
    transcriber: Transcriber,
    on_progress: Callable[[float], None] | None = None,
) -> StageResult[Transcript]:
    def compute(_key: str) -> Transcript:
        audio_bytes = _require(ctx.store, audio.output.key)
        return transcriber.transcribe(io.BytesIO(audio_bytes), on_progress)

    return ctx.cache.run(transcription_spec(transcriber), {"audio": audio.key}, Transcript, compute)


def slides(
    ctx: Context,
    video: Path | Callable[[], Path],
    video_sha256: str,
    info: media.MediaInfo,
    config: DetectorConfig,
    fps: float = 1.0,
) -> StageResult[SlideDeck]:
    def compute(key: str) -> SlideDeck:
        path = video() if callable(video) else video
        # Append one JPEG per stable span. A revisit replaces the offset for that ID.
        # Publish only final images, even if two workers compute the same cache key.
        with TemporaryFile() as spool:

            def save(slide: DetectedSlide) -> tuple[SlideImage, int, int]:
                offset = spool.tell()
                slide.image.save(spool, "JPEG", quality=90)
                image_key = f"{files_prefix('slides', key)}/{slide.id:03d}.jpg"
                image = SlideImage(
                    id=slide.id, image_key=image_key, first_seen_s=slide.first_seen_s
                )
                return image, offset, spool.tell() - offset

            detection = detect_slides_to(
                media.sample_frames(path, fps), info.duration_s, config, save
            )
            images = []
            for image, offset, length in detection.slides:
                spool.seek(offset)
                ctx.store.put_bytes(image.image_key, spool.read(length), "image/jpeg")
                images.append(image)
        return SlideDeck(slides=images, spans=detection.spans, slide_share=detection.slide_share)

    return ctx.cache.run(slides_spec(config, fps), {"video": video_sha256}, SlideDeck, compute)


def slides_spec(config: DetectorConfig, fps: float = 1.0) -> StageSpec:
    params = asdict(config)
    if not config.title_changes:
        del params["title_changes"]  # Preserve the original detector's cache keys.
    return StageSpec("slides", "1", params={"fps": fps, **params})


def ocr_spec(ocr: SlideOCR) -> StageSpec:
    return StageSpec("ocr", "2", model=ocr.model_id)


def ocr_slides(ctx: Context, deck: StageResult[SlideDeck], ocr: SlideOCR) -> StageResult[DeckOcr]:
    def compute(_key: str) -> DeckOcr:
        texts = []
        for slide in deck.output.slides:
            image = Image.open(io.BytesIO(_require(ctx.store, slide.image_key)))
            texts.append(ocr.read(slide.id, image))
        return DeckOcr(slides=texts, model=ocr.model_id)

    return ctx.cache.run(ocr_spec(ocr), {"slides": deck.key}, DeckOcr, compute)


def read_slides(
    ctx: Context,
    deck: StageResult[SlideDeck],
    llm: LectureLLM,
    texts: StageResult[DeckOcr] | None = None,
    mode: SlideReaderMode = "vlm",
    routing: RoutingConfig | None = None,
) -> StageResult[SlideReadings]:
    """Slide titles, text, figures, LaTeX and code. `vlm` keeps the cache key it always had, so
    lectures read that way before OCR existed aren't read again."""
    routing = routing or RoutingConfig()
    spec = readings_spec(llm, mode, routing)

    def with_vlm(slide_ids: set[int]) -> tuple[dict[int, SlideReading], Usage]:
        images = [
            (s.id, _require(ctx.store, s.image_key))
            for s in deck.output.slides
            if s.id in slide_ids
        ]
        readings, usage = llm.read_slides(images)
        record_usage(usage, llm.model_name, "read_slides")
        return {reading.slide_id: reading for reading in readings}, usage

    if mode == "vlm":

        def compute_vlm(_key: str) -> SlideReadings:
            readings, usage = with_vlm({s.id for s in deck.output.slides})
            return SlideReadings(readings=[readings[s.id] for s in deck.output.slides], usage=usage)

        return ctx.cache.run(spec, {"slides": deck.key}, SlideReadings, compute_vlm)

    if texts is None:
        raise ValueError(f"slide reader {mode!r} needs the OCR stage's output")
    ocr_texts = texts.output

    def compute(_key: str) -> SlideReadings:
        routed = route(ocr_texts, routing) if mode == "routed" else {}
        readings = {s.slide_id: reading_from_ocr(s) for s in ocr_texts.slides}
        usage = Usage()
        if routed:
            from_vlm, usage = with_vlm(set(routed))
            for ocr in ocr_texts.slides:
                if (vision := from_vlm.get(ocr.slide_id)) is not None:
                    readings[ocr.slide_id] = recover_slide(vision, ocr, readings[ocr.slide_id])
        return SlideReadings(
            readings=[readings[s.id] for s in deck.output.slides], usage=usage, routed=routed
        )

    return ctx.cache.run(spec, {"slides": deck.key, "ocr": texts.key}, SlideReadings, compute)


class ModelConfig(Protocol):
    model_name: str
    prompts: Prompts
    slides_per_request: int


def readings_spec(llm: ModelConfig, mode: SlideReaderMode, routing: RoutingConfig) -> StageSpec:
    vlm_params: dict[str, JsonValue] = {
        "prompt": llm.prompts.read_slides.fingerprint,
        "per_request": llm.slides_per_request,
    }
    if mode == "vlm":
        return StageSpec("read_slides", "1", model=llm.model_name, params=vlm_params)
    params: dict[str, JsonValue] = {"mode": mode}
    if mode == "routed":
        params |= {**vlm_params, **asdict(routing)}
        if not routing.check_symbols:
            del params["check_symbols"]
    return StageSpec(
        "read_slides",
        "6" if mode == "routed" else "5",
        model=llm.model_name if mode == "routed" else None,
        params=params,
    )


def timeline(
    ctx: Context,
    transcript: StageResult[Transcript],
    deck: StageResult[SlideDeck],
    readings: StageResult[SlideReadings],
    max_segment_s: float = 90.0,
) -> StageResult[Timeline]:
    spec = timeline_spec(max_segment_s)
    inputs = {"transcript": transcript.key, "slides": deck.key, "readings": readings.key}
    return ctx.cache.run(
        spec,
        inputs,
        Timeline,
        lambda _key: build_timeline(
            transcript.output, deck.output, readings.output.readings, max_segment_s
        ),
    )


def chapters(
    ctx: Context, timeline: StageResult[Timeline], llm: LectureLLM
) -> StageResult[ChapterPlan]:
    def compute(_key: str) -> ChapterPlan:
        planned, usage = llm.plan_chapters(timeline.output)
        record_usage(usage, llm.model_name, "chapters")
        return ChapterPlan(chapters=chapter_ranges(timeline.output, planned), usage=usage)

    return ctx.cache.run(chapters_spec(llm), {"timeline": timeline.key}, ChapterPlan, compute)


def chapters_spec(llm: ModelConfig) -> StageSpec:
    return StageSpec(
        "chapters", "1", model=llm.model_name, params={"prompt": llm.prompts.chapters.fingerprint}
    )


def draft_notes(
    ctx: Context,
    timeline: StageResult[Timeline],
    plan: StageResult[ChapterPlan],
    llm: LectureLLM,
    *,
    pool: ThreadPoolExecutor | None = None,
    thread_llm: Callable[[], LectureLLM] | None = None,
) -> StageResult[NotesDraft]:
    """Map (notes per chapter), then reduce (TL;DR and quiz across the lecture)."""

    if pool is not None and thread_llm is None:
        raise ValueError("Concurrent chapter calls need a thread-local model")

    def write(chapter: ChapterRange) -> StageResult[ChapterResult]:
        # A retry or a change to the overview prompt can reuse completed chapters.
        spec = StageSpec(
            "chapter_note",
            "1",
            model=llm.model_name,
            params={
                "prompt": llm.prompts.chapter_notes.fingerprint,
                "first": chapter.first,
                "last": chapter.last,
            },
        )

        def generate(_key: str) -> ChapterResult:
            model = thread_llm() if thread_llm is not None else llm
            segments = timeline.output.segments[chapter.first : chapter.last + 1]
            notes, usage = model.chapter_notes(timeline.output, segments)
            record_usage(usage, model.model_name, "draft_notes")
            return ChapterResult(notes=notes, usage=usage)

        return ctx.cache.run(spec, {"timeline": timeline.key}, ChapterResult, generate)

    def compute(_key: str) -> NotesDraft:
        usage = Usage()
        fresh = Usage()
        drafts = []
        chapters = plan.output.chapters
        # map preserves the plan order, even when a later chapter finishes first.
        results = pool.map(write, chapters) if pool else map(write, chapters)
        for chapter, result in zip(chapters, results, strict=True):
            usage = usage + result.output.usage
            if not result.cached:
                fresh = fresh + result.output.usage
            drafts.append(ChapterDraft(chapter=chapter, notes=result.output.notes))
        overview, used = llm.overview(timeline.output, [(d.chapter.title, d.notes) for d in drafts])
        record_usage(used, llm.model_name, "draft_notes")
        return NotesDraft(
            chapters=drafts,
            overview=overview,
            model=llm.model_name,
            usage=usage + used,
            uncached_usage=fresh + used,
        )

    return ctx.cache.run(
        draft_spec(llm), {"timeline": timeline.key, "chapters": plan.key}, NotesDraft, compute
    )


def draft_spec(llm: ModelConfig) -> StageSpec:
    # Version 3 records usage excluding reused chapters as well as the full cost.
    return StageSpec(
        "draft_notes",
        "3",
        model=llm.model_name,
        params={
            "chapter_prompt": llm.prompts.chapter_notes.fingerprint,
            "overview_prompt": llm.prompts.overview.fingerprint,
        },
    )


def notes(
    ctx: Context, timeline: StageResult[Timeline], draft: StageResult[NotesDraft]
) -> StageResult[NotesResult]:
    """Assembly: segment ids to times, word-level concept times, duplicate concepts merged,
    repeated quiz questions dropped."""

    def compute(_key: str) -> NotesResult:
        study_notes, dropped = assemble(
            timeline.output,
            [(d.chapter, d.notes) for d in draft.output.chapters],
            draft.output.overview,
        )
        return NotesResult(notes=study_notes, dropped=dropped)

    # Version 4 favours complete nearby phrases over prefix-only timestamps.
    return ctx.cache.run(
        NOTES,
        {"timeline": timeline.key, "draft": draft.key},
        NotesResult,
        compute,
    )


def embed(
    ctx: Context,
    timeline: StageResult[Timeline],
    dense: DenseEncoder,
    sparse: SparseEncoder,
    overlap_words: int = 0,
    *,
    video_sha256: str | None = None,
) -> StageResult[ChunkEmbeddings]:
    """Dense and BM25 vectors for each segment's chunk, ready to index for search."""
    spec = embed_spec(dense, sparse, overlap_words)
    # A small hint points to one existing artifact per video and encoder configuration.
    # Look up the old timeline through StageCache so even a stale hint cannot bypass
    # model, chunking or explicit refresh invalidation.
    hint = prior = None
    if video_sha256:
        scope = ctx.cache.key_for(spec, {"video": video_sha256})
        hint = f"artifacts/embed-reuse/{scope}.txt"
        try:
            prior = (ctx.store.get_bytes(hint) or b"").decode()
        except Exception:
            logger.warning("Could not read embedding reuse hint", exc_info=True)

    def compute(_key: str) -> ChunkEmbeddings:
        previous = None
        if prior and prior != timeline.key:
            try:
                previous = ctx.cache.get(spec, {"timeline": prior}, ChunkEmbeddings)
            except Exception:
                logger.warning("Could not reuse previous embeddings", exc_info=True)
        return embed_chunks(
            build_chunks(timeline.output, overlap_words),
            dense,
            sparse,
            previous=previous.output.chunks if previous else (),
        )

    result = ctx.cache.run(spec, {"timeline": timeline.key}, ChunkEmbeddings, compute)
    # Seed the hint even for pre-existing hits. Concurrent updates can only affect reuse.
    if hint and prior != timeline.key:
        try:
            ctx.store.put_bytes(hint, timeline.key.encode(), "text/plain")
        except Exception:
            logger.warning("Could not update embedding reuse hint", exc_info=True)
    return result


class EncoderIdentity(Protocol):
    @property
    def model_id(self) -> str: ...


def embed_spec(dense: EncoderIdentity, sparse: EncoderIdentity, overlap_words: int) -> StageSpec:
    return StageSpec(
        "embed",
        "1",
        model=dense.model_id,
        params={
            "sparse": sparse.model_id,
            "chunking": CHUNKING_VERSION,
            **({"overlap_words": overlap_words} if overlap_words else {}),
        },
    )


def _require(store: ArtifactStore, key: str) -> bytes:
    data = store.get_bytes(key)
    if data is None:
        raise FileNotFoundError(f"missing artifact {key}; its cache entry exists without it")
    return data
