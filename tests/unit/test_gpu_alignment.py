import numpy as np

from lecture_bench.embeddings import aligned


def test_a_single_swapped_pair_fails_the_device_comparison() -> None:
    reference = np.eye(256)
    mixed = reference.copy()
    mixed[[10, 11]] = mixed[[11, 10]]
    assert aligned(reference, reference)
    assert not aligned(mixed, reference)
    assert not aligned(reference[:-1], reference)
