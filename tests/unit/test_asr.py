import io
import sys
from collections.abc import Iterator
from typing import Any
from unittest.mock import Mock

import pytest

from lecture_core.timeline import Transcript, TranscriptSegment
from lecture_perception.asr import FasterWhisperTranscriber, ModalTranscriber, WhisperConfig

CONFIG = WhisperConfig(model_path="data/models/whisper", model_id="whisper@abc", device="auto")


@pytest.mark.parametrize(("keep", "loads"), [(False, 2), (True, 1)])
def test_whisper_model_lifetime(monkeypatch: pytest.MonkeyPatch, keep: bool, loads: int) -> None:
    library = Mock()
    monkeypatch.setitem(sys.modules, "faster_whisper", library)
    recognise = library.BatchedInferencePipeline.return_value.transcribe
    recognise.return_value = ([], Mock(language="en", duration=2.0))
    config = WhisperConfig("x", "test", device="cuda", batch_size=4)
    model = FasterWhisperTranscriber(config, keep_loaded=keep)
    for _ in range(2):
        model.transcribe(io.BytesIO())
    assert library.WhisperModel.call_count == loads
    assert recognise.call_args.kwargs["batch_size"] == 4
    assert model.cache_params() == config.resolved().cache_params()
    model.close()
    model.transcribe(io.BytesIO())
    assert library.WhisperModel.call_count == loads + 1
    model.close()


class FakeModal:
    """Stands in for the deployed function: progress, then the transcript."""

    def __init__(self, events: list[dict[str, Any]]) -> None:
        self.events = events
        self.calls: list[tuple[bytes, str, dict[str, Any]]] = []

    def remote_gen(
        self, audio: bytes, model_id: str, params: dict[str, Any]
    ) -> Iterator[dict[str, Any]]:
        self.calls.append((audio, model_id, params))
        yield from self.events


def test_modal_transcription_shares_the_local_gpu_workers_cache_key() -> None:
    local_gpu = FasterWhisperTranscriber(WhisperConfig("x", "whisper@abc", device="cuda"))
    remote = ModalTranscriber(CONFIG, function=FakeModal([]))

    assert remote.model_id == local_gpu.model_id
    assert remote.cache_params() == local_gpu.cache_params()
    assert remote.cache_params()["compute_type"] == "int8_float16"


def test_modal_transcription_reports_progress_and_returns_the_transcript() -> None:
    transcript = Transcript(
        language="en",
        duration_s=4.0,
        segments=[TranscriptSegment(start_s=0.0, end_s=4.0, text="Hello", words=[])],
    )
    fake = FakeModal(
        [
            {"progress": 0.0},
            {"progress": 0.5},
            {"transcript": transcript.model_dump(mode="json")},
        ]
    )
    progress: list[float] = []

    result = ModalTranscriber(CONFIG, function=fake).transcribe(
        io.BytesIO(b"flac"), progress.append
    )

    assert result == transcript
    assert progress == [0.0, 0.5]
    assert fake.calls == [(b"flac", "whisper@abc", ModalTranscriber(CONFIG).cache_params())]


def test_modal_transcription_without_a_transcript_fails() -> None:
    transcriber = ModalTranscriber(CONFIG, function=FakeModal([{"progress": 0.3}]))
    with pytest.raises(RuntimeError, match="without a transcript"):
        transcriber.transcribe(io.BytesIO(b"flac"))
