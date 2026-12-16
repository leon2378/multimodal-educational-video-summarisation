"""Read-only probes sent on stdin to the two isolated benchmark worker containers."""

import io
import sys
import wave
from itertools import islice
from pathlib import Path

VIDEO = Path("/app/benchmark-lecture.mp4")


def slide() -> None:
    from lecture_llm.agents import LectureLLM, Prompts
    from lecture_llm.models import make_model
    from lecture_llm.settings import LLMSettings
    from lecture_perception.media import sample_frames
    from lecture_perception.slides import detect_slides

    settings = LLMSettings()
    llm = LectureLLM(make_model(settings), Prompts.load(settings.prompts_dir), 1)
    slides = detect_slides(islice(sample_frames(VIDEO), 360), 360.0).slides
    if not slides:
        raise RuntimeError("No sample slide detected")
    sample = slides[min(1, len(slides) - 1)]
    jpeg = io.BytesIO()
    sample.image.save(jpeg, "JPEG", quality=90)
    readings, usage = llm.read_slides([(sample.id, jpeg.getvalue())])
    if (
        not usage.requests
        or not readings
        or not any(r.title or r.text or r.figure_description or r.latex or r.code for r in readings)
    ):
        raise RuntimeError("Empty slide reading")


def speech() -> None:
    import av

    from lecture_perception.asr import FasterWhisperTranscriber, WhisperConfig
    from lecture_pipeline.settings import PipelineSettings

    # Decode a short excerpt of real speech without writing audio or transcripts to disk.
    audio = io.BytesIO()
    with av.open(str(VIDEO)) as source, wave.open(audio, "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        resample = av.AudioResampler(format="s16", layout="mono", rate=16000)
        for frame in source.decode(audio=0):
            if frame.time is None or frame.time < 60:
                continue
            if frame.time >= 90:
                break
            for mono in resample.resample(frame):
                wav.writeframesraw(mono.to_ndarray().tobytes())
        for mono in resample.resample(None):
            wav.writeframesraw(mono.to_ndarray().tobytes())
    audio.seek(0)
    settings = PipelineSettings()
    config = WhisperConfig(
        model_path=settings.whisper_model_path,
        model_id=settings.whisper_model_id,
        device=settings.whisper_device,
        compute_type=settings.whisper_compute_type,
        batch_size=settings.whisper_batch_size,
        language=settings.whisper_language,
    )
    model = FasterWhisperTranscriber(config, keep_loaded=False)
    if model.device != "cuda":
        raise RuntimeError("GPU worker not configured for CUDA")
    if not any(s.text.strip() for s in model.transcribe(audio).segments):
        raise RuntimeError("Empty speech transcript")


if __name__ == "__main__":
    {"cpu-worker": slide, "gpu-worker": speech}[sys.argv[1]]()
    print("WORKER_CHECK_PASSED", flush=True)
