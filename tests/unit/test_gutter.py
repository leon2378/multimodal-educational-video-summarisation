"""OCR of a code editor can join the line number to the first identifier."""

import pytest

from lecture_perception.gutter import strip_line_numbers
from lecture_perception.ocr import OcrLine


def _line(text: str, row: int, x: int = 10) -> OcrLine:
    y = row * 15
    end = x + 6 * len(text)
    return OcrLine(text=text, score=0.95, box=[(x, y), (end, y), (end, y + 12), (x, y + 12)])


def test_numbers_are_removed_only_from_the_gutter_and_only_on_copies() -> None:
    output = _line("1234", 2, x=240)
    lines = [
        _line("8# count", 0, x=14),
        _line("9i = 103", 1, x=14),
        output,
        _line("10while i > 0:", 2),
        _line("11", 3),
        _line("print(101)", 3, x=55),
        _line("12 i -= 1", 4),
        _line("13", 5),
    ]
    cleaned = strip_line_numbers(lines)
    assert [line.text for line in cleaned] == [
        "# count",
        "i = 103",
        "1234",
        "while i > 0:",
        "print(101)",
        "i -= 1",
    ]
    assert cleaned[2] is output
    assert lines[1].text == "9i = 103"
    assert cleaned[1].box == lines[1].box
    assert cleaned[1].score == lines[1].score


@pytest.mark.parametrize(
    "template",
    [
        "{}. print(x)",
        "{} print(x)",
        "{}:00",
        "{}x = 6",
        "{}",
        "{} 3.14159",
    ],
)
def test_lists_timestamps_equations_and_tables_are_unchanged(template: str) -> None:
    lines = [_line(template.format(i), i) for i in range(1, 7)]
    assert strip_line_numbers(lines) == lines


def test_numbers_must_be_consecutive_aligned_and_nearby() -> None:
    cases = [
        [_line(f"{i}print(x)", i) for i in (1, 2, 4, 5, 6)],
        [_line(f"{i}print(x)", i * 3) for i in range(1, 6)],
        [_line(f"{i}print(x)", i, x=10 * i) for i in range(1, 6)],
    ]
    for lines in cases:
        assert strip_line_numbers(lines) == lines


@pytest.mark.parametrize("literal", ["6.01", "6e-3", "6j", "6:00", "6 23", "6_000"])
def test_a_numeric_value_after_the_gutter_is_preserved(literal: str) -> None:
    lines = [_line(f"{i}print({i})", i) for i in range(1, 6)]
    lines.append(_line(literal, 6))
    assert [line.text for line in strip_line_numbers(lines)] == [
        *(f"print({i})" for i in range(1, 6)),
        literal,
    ]
