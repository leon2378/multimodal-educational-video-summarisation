"""Inspect the stage cache without computing stages or contacting a model provider."""

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from lecture_core.artifacts import ArtifactEnvelope
from lecture_core.storage import LocalStorage
from lecture_core.timeline import SlideDeck, Timeline, Transcript
from lecture_llm.agents import Prompts, Usage
from lecture_llm.pricing import text_cost_usd
from lecture_llm.settings import LLMSettings
from lecture_perception.asr import Transcriber
from lecture_perception.media import MediaInfo
from lecture_perception.ocr import DeckOcr, RoutingConfig, SlideOCR, route
from lecture_perception.slides import DetectorConfig
from lecture_pipeline import stages
from lecture_pipeline.cache import ArtifactStore, CacheMiss, StageCache, StageResult, StageSpec
from lecture_pipeline.settings import PipelineSettings
from lecture_rag.encoders import BM25Encoder, ChunkEmbeddings


@dataclass
class ModelConfig:
    model_name: str
    prompts: Prompts
    slides_per_request: int


@dataclass(frozen=True)
class Encoder:
    model_id: str


class Check(BaseModel):
    stage: str
    status: Literal["hit", "miss", "unknown"]
    key: str
    may_spend: bool = False
    reason: str | None = None


class PriorUsage(BaseModel):
    ocr_model: str
    stage: str
    usage: Usage
    cost_usd: float | None


class Report(BaseModel):
    video_sha256: str
    checks: list[Check]
    prior_usage: list[PriorUsage] = []

    @property
    def may_spend(self) -> bool:
        return any(check.may_spend for check in self.checks)


def inspect_cache(
    store: ArtifactStore,
    video_sha256: str,
    transcriber: Transcriber,
    llm: stages.ModelConfig,
    *,
    mode: stages.SlideReaderMode = "routed",
    detailed_slides: bool = False,
    revisions: dict[str, str] | None = None,
    search: tuple[stages.EncoderIdentity, stages.EncoderIdentity, int] | None = None,
) -> Report:
    """Keys are predictable even after a miss. Only trust hits with a complete parent chain."""
    report = Report(video_sha256=video_sha256, checks=[])
    keys = {"video": video_sha256}
    available = {"video"}

    def check[T: BaseModel](
        spec: StageSpec, output: type[T], parents: dict[str, str], *, paid: bool = False
    ) -> StageResult[T] | None:
        cache = StageCache(store, (revisions or {}).get(spec.name), cache_only=True)
        inputs = {role: keys[parent] for role, parent in parents.items()}
        key = keys[spec.name] = cache.key_for(spec, inputs)
        item = Check(stage=spec.name, key=key, status="unknown", may_spend=paid)
        report.checks.append(item)
        if not available.issuperset(parents.values()):
            item.reason = "Missing upstream artifact"
            return None
        item.status = "miss"
        try:
            result = cache.get(spec, inputs, output)
        except CacheMiss as error:
            item.reason = str(error)
            return None
        if result is not None:
            item.status = "hit"
            item.may_spend = False
            available.add(spec.name)
        return result

    video = {"video": "video"}
    check(stages.PROBE, MediaInfo, video)
    check(stages.AUDIO, stages.AudioArtifact, video)
    check(stages.transcription_spec(transcriber), Transcript, {"audio": "audio"})
    deck = check(
        stages.slides_spec(DetectorConfig(title_changes=detailed_slides)), SlideDeck, video
    )
    texts = check(stages.ocr_spec(SlideOCR()), DeckOcr, {"slides": "slides"})
    routing = RoutingConfig(check_symbols=detailed_slides)
    parents = {"slides": "slides"}
    if mode != "vlm":
        parents["ocr"] = "ocr"
    vision = mode == "vlm" and (deck is None or bool(deck.output.slides))
    if mode == "routed":
        vision = texts is None or bool(route(texts.output, routing))
    check(stages.readings_spec(llm, mode, routing), stages.SlideReadings, parents, paid=vision)
    check(
        stages.timeline_spec(),
        Timeline,
        {"transcript": "asr", "slides": "slides", "readings": "read_slides"},
    )
    timeline = {"timeline": "timeline"}
    check(stages.chapters_spec(llm), stages.ChapterPlan, timeline, paid=True)
    check(
        stages.draft_spec(llm), stages.NotesDraft, {**timeline, "chapters": "chapters"}, paid=True
    )
    check(stages.NOTES, stages.NotesResult, {**timeline, "draft": "draft_notes"})
    if search is not None:
        check(stages.embed_spec(*search), ChunkEmbeddings, timeline)
    return report


def prior_usage(root: Path, report: Report, llm: stages.ModelConfig) -> list[PriorUsage]:
    """Price old routed artifacts for this video as a reference, never as new cache hits."""
    checks = {item.stage: item for item in report.checks}
    if checks["ocr"].status != "miss" or checks["asr"].status != "hit":
        return []
    cache = StageCache(LocalStorage(root))
    slides = checks["slides"].key
    readings_spec = stages.readings_spec(llm, "routed", RoutingConfig())
    results = []
    for path in sorted((root / "artifacts" / "ocr").glob("*.json")):
        entry = ArtifactEnvelope.model_validate_json(path.read_bytes())
        if not entry.matches("ocr", path.stem) or entry.inputs != {"slides": slides}:
            continue
        if entry.version != "2" or not entry.model:
            continue
        readings = cache.get(
            readings_spec, {"slides": slides, "ocr": entry.key}, stages.SlideReadings
        )
        if readings is None:
            continue
        timeline = cache.key_for(
            stages.timeline_spec(),
            {"transcript": checks["asr"].key, "slides": slides, "readings": readings.key},
        )
        chapters = cache.get(stages.chapters_spec(llm), {"timeline": timeline}, stages.ChapterPlan)
        if chapters is None:
            continue
        draft = cache.get(
            stages.draft_spec(llm),
            {"timeline": timeline, "chapters": chapters.key},
            stages.NotesDraft,
        )
        if draft is None:
            continue
        for stage, usage in (
            ("read_slides", readings.output.usage),
            ("chapters", chapters.output.usage),
            ("draft_notes", draft.output.usage),
        ):
            results.append(
                PriorUsage(
                    ocr_model=entry.model,
                    stage=stage,
                    usage=usage,
                    cost_usd=text_cost_usd(llm.model_name, usage.input_tokens, usage.output_tokens),
                )
            )
    return results


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video_sha256")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--worker", action="store_true", help="inspect the worker's object store")
    source.add_argument("--archive", type=Path, help="report only, from a restored worker cache")
    parser.add_argument("--embedding-model", help="served model ID and revision for --archive")
    parser.add_argument("--allow-paid-processing", action="store_true", help="permit paid misses")
    args = parser.parse_args(argv)
    settings = PipelineSettings()
    config = LLMSettings()
    llm = ModelConfig(config.llm_model, Prompts.load(config.prompts_dir), config.slides_per_request)
    from lecture_pipeline.temporal.worker import build_transcriber

    if args.archive:
        if not args.embedding_model:
            parser.error("--archive requires --embedding-model")
        settings.whisper_device = "cpu"
    elif not args.worker:
        # The local CLI always uses the local transcriber even if the cloud worker uses Modal.
        settings.transcriber = "local"
    speech = build_transcriber(settings)
    store: ArtifactStore = LocalStorage(settings.pipeline_store)
    search: tuple[stages.EncoderIdentity, stages.EncoderIdentity, int] | None = None
    detailed = False
    if args.archive:
        store = LocalStorage(args.archive)
        search = (Encoder(args.embedding_model), BM25Encoder(), 0)
    elif args.worker:
        from lecture_core.settings import Settings
        from lecture_core.storage import ObjectStorage
        from lecture_pipeline.temporal.worker import WorkerSettings
        from lecture_rag.services import SearchServices

        worker = WorkerSettings()
        stack = Settings()
        store = ObjectStorage(stack)
        services = SearchServices.from_settings(stack)
        search = (services.dense, services.sparse, worker.chunk_overlap_words)
        detailed = worker.detailed_slides
    report = inspect_cache(
        store,
        args.video_sha256,
        speech,
        llm,
        mode=settings.slide_reader,
        detailed_slides=detailed,
        search=search,
    )
    if args.archive and settings.slide_reader == "routed":
        report.prior_usage = prior_usage(args.archive, report, llm)
    print(report.model_dump_json(indent=2))
    if report.may_spend and not args.allow_paid_processing and not args.archive:
        print("Paid processing possible. Explicitly allow it before continuing.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
