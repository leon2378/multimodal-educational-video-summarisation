"""Speech recognition timings, run inside the GPU worker image, where CUDA and faster-whisper are.

    python asr_worker.py AUDIO OUT_JSON cuda:int8_float16 --batches 8 16 24

Each variant is `device:compute_type`, transcribed with the pipeline's own transcriber and
settings. A second of silence first loads the model, so the timing is recognition alone. GPU
memory is sampled for the whole card while it runs. Imports only what the image has.
"""

import argparse
import io
import json
import threading
import time
import wave
from pathlib import Path

from lecture_perception.asr import FasterWhisperTranscriber, WhisperConfig

MODEL_PATH = "data/models/faster-whisper-large-v3-turbo"
MODEL_ID = "faster-whisper-large-v3-turbo@0a363e9"


def gpu_used_mb() -> float | None:
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            return float(pynvml.nvmlDeviceGetMemoryInfo(handle).used) / 2**20
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        return None


def silence(seconds: float = 1.0, rate: int = 16_000) -> io.BytesIO:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(rate)
        audio.writeframes(bytes(2 * int(seconds * rate)))  # 16-bit zeros
    buffer.seek(0)
    return buffer


def run(audio: Path, variant: str, batch_size: int = 8) -> dict[str, object]:
    device, compute_type = variant.split(":")
    before = gpu_used_mb()
    transcriber = FasterWhisperTranscriber(
        WhisperConfig(
            MODEL_PATH, MODEL_ID, device=device, compute_type=compute_type, batch_size=batch_size
        )
    )
    peak: list[float | None] = [None]
    done = threading.Event()

    def sample() -> None:
        while not done.wait(0.1):
            used = gpu_used_mb()
            if used is not None and (peak[0] is None or used > peak[0]):
                peak[0] = used

    try:
        started = time.monotonic()
        transcriber.transcribe(silence())
        load_s = time.monotonic() - started
        peak[0] = gpu_used_mb()
        sampler = threading.Thread(target=sample, daemon=True)
        sampler.start()
        try:
            started = time.monotonic()
            with audio.open("rb") as f:
                transcript = transcriber.transcribe(f)
            seconds = time.monotonic() - started
        finally:
            done.set()
            sampler.join()
    finally:
        transcriber.close()
    return {
        "variant": variant,
        "batch_size": batch_size,
        "load_s": load_s,
        "seconds": seconds,
        "audio_s": transcript.duration_s,
        "gpu_mb_before": before,
        "gpu_mb_peak": peak[0],
        "text": " ".join(segment.text for segment in transcript.segments),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("variants", nargs="+")
    parser.add_argument("--batches", nargs="+", type=int, choices=range(1, 33), default=[8])
    args = parser.parse_args()
    results = []
    for variant in args.variants:
        for batch in dict.fromkeys(args.batches):
            row = run(args.audio, variant, batch)
            results.append(row)
            args.out.write_text(json.dumps(results, indent=1), encoding="utf-8")
            print(f"{variant} batch {batch}: {row['seconds']:.1f} s", flush=True)


if __name__ == "__main__":
    main()
