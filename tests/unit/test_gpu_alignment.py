import numpy as np

from lecture_bench.embeddings import aligned
from lecture_bench.tei import image_tag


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
