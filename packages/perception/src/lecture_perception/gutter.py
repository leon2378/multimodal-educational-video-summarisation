"""Separate editor line numbers from code in slide OCR."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .ocr import OcrLine


# A decimal point or exponent is part of a numeric literal, even next to a gutter.
_NUMBER = re.compile(r"^([1-9][0-9]{0,5})(?![eE][+-]?[0-9]|[jJ]\b|_[0-9])(?=\s*[A-Za-z_#]|$)")
_STATEMENT = re.compile(r"^#*(?:(?:if|while|for|def)\b.*[:(<>=]|else:|print\s*\()")
_ASSIGNMENT = re.compile(r"^#*[A-Za-z_]\w*\s*=")


def strip_line_numbers(lines: list[OcrLine]) -> list[OcrLine]:
    """Remove an aligned run of editor numbers, leaving the original OCR intact.

    OCR can attach a gutter number to the first token or give it a box of its own.
    Require several consecutive rows and code fused to at least two numbers. Assignments
    alone are ambiguous with algebra such as 2x = 4.
    """
    edge = min((line.left for line in lines), default=0.0)
    runs: list[list[tuple[int, int, str]]] = [[]]
    for index in sorted(range(len(lines)), key=lambda i: lines[i].top):
        line = lines[index]
        if line.left - edge > line.height or abs(line.angle) > 5:
            continue
        match = _NUMBER.match(line.text)
        if match is None:
            continue
        number = int(match[1])
        if runs[-1]:
            prev_index, last, _ = runs[-1][-1]
            prev = lines[prev_index]
            if (
                number != last + 1
                or abs(line.left - prev.left) > 0.5 * prev.height
                or not 0.5 * prev.height < line.top - prev.top < 1.75 * prev.height
            ):
                runs.append([])
        runs[-1].append((index, number, line.text[match.end() :]))

    replacements: dict[int, str] = {}
    for run in runs:
        if len(run) < 5:
            continue
        statements = sum(bool(_STATEMENT.match(text)) for _, _, text in run)
        code = sum(bool(_STATEMENT.match(text) or _ASSIGNMENT.match(text)) for _, _, text in run)
        if statements and code >= 2:
            replacements.update({i: text.lstrip() for i, _, text in run})

    if not replacements:
        return lines
    return [
        line.model_copy(update={"text": replacements[i]}) if i in replacements else line
        for i, line in enumerate(lines)
        if replacements.get(i) != ""
    ]
