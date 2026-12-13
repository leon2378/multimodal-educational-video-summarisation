from collections.abc import Sequence

import numpy as np
import pytest

from lecture_bench.embeddings import aligned
from lecture_bench.rerank import Case, benchmark
from lecture_bench.tei import image_tag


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
