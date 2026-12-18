"""Check the per-lecture slide metrics without media downloads or model inference."""

from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import pytest

from lecture_perception.ocr import DeckOcr, OcrLine, SlideOcr

benchmark = import_module("scripts.benchmark_slides")


def test_vision_candidates_still_count_toward_ocr_scores() -> None:
    line = OcrLine(
        text="one two three four five",
        score=0.99,
        box=[(20, 20), (300, 20), (300, 50), (20, 50)],
    )
    slides = [
        SlideOcr(slide_id=i, area=(0, 0, 480, 360), lines=lines, ink_outside_text=0.0)
        for i, lines in enumerate(([line], []))
    ]
    with patch.object(benchmark, "stages") as stages:
        stages.probe.return_value.output.duration_s = 90
        stages.ocr_slides.return_value.output = DeckOcr(slides=slides, model="fake")
        entry = benchmark.LectureSet.load(benchmark.MANIFEST).lectures[0]
        pages = ["one two three four six seven eight nine"]
        row = benchmark.measure(entry, Path("unused.mp4"), pages, False, benchmark.SlideOCR())
        stages.read_slides.assert_not_called()

    assert row["slides"] == 2
    assert row["would_route_to_vision"] == 1
    # Four matching words on the first slide. The empty slide scores zero.
    assert row["word_precision"] == pytest.approx(4 / 5 / 2)
    assert row["word_recall"] == pytest.approx(4 / 8 / 2)
    assert row["word_f1"] == pytest.approx(4 / 13)
