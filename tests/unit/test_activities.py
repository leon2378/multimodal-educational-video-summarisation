from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from lecture_core.processing import StageInfo
from lecture_core.storage import LocalStorage, ObjectStorage
from lecture_core.timeline import Transcript
from lecture_llm.agents import LectureLLM, Prompts, Usage
from lecture_perception.asr import FasterWhisperTranscriber, ModalTranscriber, WhisperConfig
from lecture_pipeline.cache import StageCache, StageSpec, artifact_path
from lecture_pipeline.temporal.activities import PipelineActivities, Resources, spent_usd
from lecture_pipeline.temporal.contracts import StageRef
from tests.unit.fakes import TRANSCRIPT, FakeLLM

PROMPTS = Path(__file__).resolve().parents[2] / "prompts" / "pipeline"


def test_transcript_lookup_reuses_existing_keys_without_reading_audio(tmp_path: Path) -> None:
    config = WhisperConfig("unused", "model@v1", device="cuda")
    model = FasterWhisperTranscriber(config)
    store = LocalStorage(tmp_path)
    storage = Mock(spec=ObjectStorage, wraps=store)
    worker = PipelineActivities(Resources(storage=storage, media_dir=tmp_path, transcriber=model))
    audio = StageRef(stage="audio", key="input")
    spec = StageSpec("asr", "1", model=model.model_id, params=model.cache_params())
    inputs = {"audio": audio.key}
    original = StageCache(store).run(spec, inputs, Transcript, lambda _: TRANSCRIPT)

    hit = worker.lookup_transcript(audio).hit
    assert hit is not None
    assert hit.info.cached
    assert hit.info.stage == "asr"
    assert hit.ref == StageRef(stage="asr", key=original.key)
    storage.get_bytes.assert_called_once_with(artifact_path("asr", original.key))
    assert worker.lookup_transcript(StageRef(stage="audio", key="other")).hit is None

    refresh = audio.model_copy(update={"revision": "new"})
    assert worker.lookup_transcript(refresh).hit is None
    revised = StageCache(store, "new").run(spec, inputs, Transcript, lambda _: TRANSCRIPT)
    retry = worker.lookup_transcript(refresh).hit
    assert retry is not None
    assert retry.ref.key == revised.key != original.key
    worker.resources.transcriber = ModalTranscriber(config)
    assert worker.lookup_transcript(audio).hit is not None
    for changed in (
        replace(config, model_id="model@v2"),
        replace(config, device="cpu"),
        replace(config, compute_type="float16"),
        replace(config, language="en"),
        replace(config, batch_size=16),
        replace(config, beam_size=1),
        replace(config, vad=False),
    ):
        worker.resources.transcriber = FasterWhisperTranscriber(changed)
        assert worker.lookup_transcript(audio).hit is None
    storage.put_bytes.assert_not_called()


def test_each_activity_thread_has_its_own_llm_client(tmp_path: Path) -> None:
    """A client's pooled connections belong to the event loop that opened them, and each
    activity thread runs its own loop, so threads mustn't share one."""
    made: list[LectureLLM] = []

    def make_llm() -> LectureLLM:
        made.append(LectureLLM(FakeLLM().model, Prompts.load(PROMPTS)))
        return made[-1]

    storage = ObjectStorage.__new__(ObjectStorage)  # never used: no stage runs here
    activities = PipelineActivities(
        Resources(storage=storage, media_dir=tmp_path, make_llm=make_llm)
    )
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(lambda: (activities._llm(), activities._llm())).result()
        second = pool.submit(_in_new_thread, activities).result()

    assert first[0] is first[1]
    assert second is not first[0]
    assert len(made) == 2


def _in_new_thread(activities: PipelineActivities) -> LectureLLM:
    with ThreadPoolExecutor(1) as pool:
        return pool.submit(activities._llm).result()


def test_a_run_is_charged_only_for_the_llm_stages_it_computed() -> None:
    # A million input tokens is $0.30 at flash-lite's paid-tier price.
    million = Usage(requests=1, input_tokens=1_000_000)
    by_stage = {"read_slides": million, "chapters": million, "draft_notes": million}

    def infos(*computed: str) -> list[StageInfo]:
        return [StageInfo(stage=s, seconds=1.0, cached=s not in computed) for s in by_stage]

    model = "google:gemini-3.5-flash-lite"
    assert spent_usd(model, by_stage, infos("chapters")) == pytest.approx(0.30)
    assert spent_usd(model, by_stage, infos("read_slides", "draft_notes")) == pytest.approx(0.60)
    # Everything from the cache: the usage the entries carry was paid for by an earlier run.
    assert spent_usd(model, by_stage, infos()) == 0.0


def test_each_slide_request_is_metered_only_for_its_own_run() -> None:
    fake = FakeLLM(drop_slide=1)
    client = LectureLLM(fake.model, Prompts.load(PROMPTS))
    calls: list[tuple[str, Usage]] = []

    @contextmanager
    def meter(model: str, purpose: str) -> Iterator[Usage]:
        assert model == client.model_name
        usage = Usage()
        yield usage
        calls.append((purpose, usage))

    images = [(0, b"first"), (1, b"second")]
    _, total = client.with_meter(meter).read_slides(images)
    # The same thread's next run must not inherit this meter.
    client.read_slides(images)
    assert [purpose for purpose, _ in calls] == ["read_slides", "read_slides"]
    assert [used.requests for _, used in calls] == [1, 1]
    assert calls[0][1] + calls[1][1] == total
