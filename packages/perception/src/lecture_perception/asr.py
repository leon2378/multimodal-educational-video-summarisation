"""Speech recognition behind a Transcriber interface, so the model is a config choice.

faster-whisper is an optional extra (`lecture-perception[asr]`), imported only when a model
actually loads: the CPU worker and the tests never need it. So is Modal's client
(`lecture-perception[modal]`), for running the model on a GPU in Modal instead.
"""

import gc
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, BinaryIO, Protocol, cast

from lecture_core.timeline import Transcript, TranscriptSegment, Word

if TYPE_CHECKING:
    from faster_whisper import WhisperModel


class Transcriber(Protocol):
    @property
    def model_id(self) -> str: ...

    @property
    def device(self) -> str: ...

    def cache_params(self) -> dict[str, Any]:
        """Settings that can change the transcript, for the stage cache key."""
        ...

    def transcribe(
        self, audio: BinaryIO, on_progress: Callable[[float], None] | None = None
    ) -> Transcript: ...

    def close(self) -> None:
        """Release the model, e.g. to free VRAM for the next stage."""
        ...


@dataclass(frozen=True)
class WhisperConfig:
    # Local directory or a faster-whisper model name (downloaded on first use).
    model_path: str
    # What goes in the stage cache key: model plus pinned revision.
    model_id: str
    device: str = "auto"
    # "auto" is int8 weights with float16 compute on a GPU (about 1 GB of VRAM for
    # large-v3-turbo) and plain int8 on a CPU.
    compute_type: str = "auto"
    beam_size: int = 5
    batch_size: int = 8
    language: str | None = None
    vad: bool = True

    def resolved(self) -> "WhisperConfig":
        device = self.device
        if device == "auto":
            device = "cuda" if _cuda_available() else "cpu"
        compute_type = self.compute_type
        if compute_type == "auto":
            compute_type = "int8_float16" if device == "cuda" else "int8"
        return WhisperConfig(
            self.model_path,
            self.model_id,
            device,
            compute_type,
            self.beam_size,
            self.batch_size,
            self.language,
            self.vad,
        )

    def cache_params(self) -> dict[str, Any]:
        """Settings that can change the transcript. The device only changes the speed."""
        return {
            "compute_type": self.compute_type,
            "beam_size": self.beam_size,
            "batch_size": self.batch_size,
            "language": self.language,
            "vad": self.vad,
        }


class FasterWhisperTranscriber:
    """Loads the model on first use and keeps it until `close()`, which frees the VRAM for the
    next stage on a 6 GB card."""

    def __init__(self, config: WhisperConfig, *, keep_loaded: bool = True) -> None:
        self.config = config.resolved()
        self._keep_loaded = keep_loaded
        self._model: WhisperModel | None = None

    @property
    def model_id(self) -> str:
        return self.config.model_id

    @property
    def device(self) -> str:
        return self.config.device

    def cache_params(self) -> dict[str, Any]:
        return self.config.cache_params()

    def transcribe(
        self, audio: BinaryIO, on_progress: Callable[[float], None] | None = None
    ) -> Transcript:
        try:
            return self._recognise(audio, on_progress)
        finally:
            if not self._keep_loaded:
                self.close()

    def _recognise(
        self, audio: BinaryIO, on_progress: Callable[[float], None] | None
    ) -> Transcript:
        from faster_whisper import BatchedInferencePipeline, WhisperModel

        config = self.config
        if self._model is None:
            self._model = WhisperModel(
                config.model_path, device=config.device, compute_type=config.compute_type
            )
        segments, info = BatchedInferencePipeline(self._model).transcribe(
            audio,
            language=config.language,
            beam_size=config.beam_size,
            batch_size=config.batch_size,
            vad_filter=config.vad,
            word_timestamps=True,
        )
        transcript: list[TranscriptSegment] = []
        for segment in segments:
            transcript.append(
                TranscriptSegment(
                    start_s=segment.start,
                    end_s=segment.end,
                    text=segment.text.strip(),
                    words=[
                        Word(
                            start_s=word.start,
                            end_s=word.end,
                            text=word.word.strip(),
                            probability=word.probability,
                        )
                        for word in segment.words or []
                    ],
                )
            )
            if on_progress is not None and info.duration:
                on_progress(min(segment.end / info.duration, 1.0))
        return Transcript(language=info.language, duration_s=info.duration, segments=transcript)

    def close(self) -> None:
        if self._model is not None:
            self._model = None
            gc.collect()


class RemoteTranscription(Protocol):
    """The `transcribe` function deployed to Modal (infra/modal/asr.py), or a stand-in."""

    def remote_gen(
        self, audio: bytes, model_id: str, params: dict[str, Any]
    ) -> Iterator[dict[str, Any]]: ...


class ModalTranscriber:
    """The same model on a GPU in Modal (infra/modal/asr.py), for a worker on a host without one.

    It asks for what a local GPU worker runs (int8 weights with float16 compute) with the same
    settings, so the stage cache key is the same and a transcript made by either is reused by
    the other. Progress arrives as the transcription goes, so the activity's heartbeats go on.
    """

    def __init__(
        self,
        config: WhisperConfig,
        app_name: str = "lecture-asr",
        function: RemoteTranscription | None = None,
    ) -> None:
        compute_type = "int8_float16" if config.compute_type == "auto" else config.compute_type
        self.config = replace(config, device="cuda", compute_type=compute_type)
        self._app_name = app_name
        self._function = function

    @property
    def model_id(self) -> str:
        return self.config.model_id

    @property
    def device(self) -> str:
        return "modal"

    def cache_params(self) -> dict[str, Any]:
        return self.config.cache_params()

    def transcribe(
        self, audio: BinaryIO, on_progress: Callable[[float], None] | None = None
    ) -> Transcript:
        function = self._function or self._lookup()
        transcript: Transcript | None = None
        for event in function.remote_gen(audio.read(), self.model_id, self.cache_params()):
            if "transcript" in event:
                transcript = Transcript.model_validate(event["transcript"])
            elif on_progress is not None:
                on_progress(float(event["progress"]))
        if transcript is None:
            raise RuntimeError("Modal's transcription ended without a transcript")
        return transcript

    def close(self) -> None:
        """Nothing is held here: Modal stops the GPU once it's idle."""

    def _lookup(self) -> RemoteTranscription:
        import modal

        self._function = cast(
            RemoteTranscription, modal.Function.from_name(self._app_name, "transcribe")
        )
        return self._function


def _cuda_available() -> bool:
    try:
        import ctranslate2
    except ImportError:
        return False
    return bool(ctranslate2.get_cuda_device_count())
