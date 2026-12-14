import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from lecture_bench import asr, asr_worker, cli
from lecture_bench.embeddings import aligned
from lecture_bench.rerank import Case, benchmark
from lecture_bench.tei import image_tag
from lecture_core.timeline import Transcript


def test_speech_batch_sweep_uses_the_selected_sizes_and_releases_each_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio, out = tmp_path / "lecture.flac", tmp_path / "results.json"
    audio.write_bytes(b"fLaC")
    monkeypatch.setattr(
        sys,
        "argv",
        ["asr_worker.py", str(audio), str(out), "cuda:int8_float16", "--batches", "8", "16", "24"],
    )
    with (
        mock.patch.object(asr_worker, "gpu_used_mb", return_value=None),
        mock.patch.object(asr_worker, "FasterWhisperTranscriber") as factory,
    ):
        transcriber = factory.return_value
        transcriber.transcribe.return_value = Transcript(language="en", duration_s=10, segments=[])
        asr_worker.main()
        assert [call.args[0].batch_size for call in factory.call_args_list] == [8, 16, 24]
        assert transcriber.transcribe.call_count == 6
        assert transcriber.close.call_count == 3
    assert [row["batch_size"] for row in json.loads(out.read_text())] == [8, 16, 24]


def test_speech_benchmark_closes_on_recognition_failure(tmp_path: Path) -> None:
    audio = tmp_path / "lecture.flac"
    audio.write_bytes(b"fLaC")
    with (
        mock.patch.object(asr_worker, "gpu_used_mb", return_value=None),
        mock.patch.object(asr_worker, "FasterWhisperTranscriber") as factory,
    ):
        factory.return_value.transcribe.side_effect = [None, RuntimeError("out of memory")]
        with pytest.raises(RuntimeError, match="out of memory"):
            asr_worker.run(audio, "cuda:int8_float16", 24)
        factory.return_value.close.assert_called_once()


def test_speech_benchmark_passes_batch_sizes_to_docker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli, "OUT", tmp_path)
    with (
        mock.patch.object(asr, "extract_audio", return_value=Path("data/audio.flac")),
        mock.patch.object(asr, "score_runs", return_value=[]),
        mock.patch.object(subprocess, "run") as docker,
    ):
        assert (
            cli.main(["asr", "--variants", "cuda:int8_float16", "--batches", "8", "16", "24"]) == 0
        )
        assert docker.call_args.args[0][-5:] == ["cuda:int8_float16", "--batches", "8", "16", "24"]
    with pytest.raises(SystemExit):
        cli.main(["asr", "--batches", "0"])


def test_rerank_experiment_measures_only_the_selected_depth() -> None:
    class ByValue:
        def rerank(self, query: str, texts: Sequence[str]) -> list[float]:
            return [float(text) for text in texts]

    cases = [
        Case("early", ["1", "2", "3"], [True, False, False]),
        Case("late", ["1", "2", "3"], [False, False, True]),
    ]
    short = benchmark(ByValue(), cases, depth=2, clients=1)
    assert short.questions == 2
    assert short.recall_at_5 == 0.5
    assert short.mrr_at_10 == 0.25
    full = benchmark(ByValue(), cases, depth=3, clients=2)
    assert full.recall_at_5 == 1.0
    assert full.mrr_at_10 == pytest.approx(2 / 3)
    assert full.latency_ms["p95_ms"] >= full.latency_ms["p50_ms"]
    with pytest.raises(ValueError, match="candidates"):
        benchmark(ByValue(), cases, depth=4, clients=1)


def test_compose_and_bench_select_the_matching_gpu_build() -> None:
    assert image_tag("12.0") == "120-1.9.4"
    assert image_tag("8.9") == "89-1.9.4"
    assert image_tag("8.6") == "86-1.9.4"
    assert image_tag("8.0") == "1.9.4"
    assert image_tag("unknown") == "cuda-1.9.4"


def test_a_single_swapped_pair_fails_the_device_comparison() -> None:
    reference = np.eye(256)
    mixed = reference.copy()
    mixed[[10, 11]] = mixed[[11, 10]]
    assert aligned(reference, reference)
    assert not aligned(mixed, reference)
    assert not aligned(reference[:-1], reference)
