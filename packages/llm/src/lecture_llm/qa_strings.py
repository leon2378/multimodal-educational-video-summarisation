"""Check string examples against the fitted code and the cited speech."""

import re
from collections.abc import Sequence

from lecture_core.notes import format_timestamp
from lecture_core.qa import Passage
from lecture_llm.qa_claims import TIME, Check


def _reverse(question: str, passages: Sequence[Passage]) -> Check | None:
    """Reverse only the unique example for the requested variable and full slice."""
    query = re.search(r"\b([a-zA-Z_]\w*)\s*\[\s*:\s*:\s*-\s*1\s*\]", question)
    if not query:
        return None
    name = re.escape(query[1])
    expression = rf"\b{name}\s*\[\s*:\s*:\s*-\s*1\s*\]"
    assignment = rf"""(?m)^\s*{name}\s*=\s*(['"])([a-zA-Z]{{2,64}})\1\s*$"""
    examples: set[str] = set()
    anchors = set()
    for passage in passages:
        if not passage.slide:
            continue
        slide = f"{passage.slide.text}\n{passage.slide.code}"
        if not re.search(expression, slide):
            continue
        words = {word for _, word in re.findall(assignment, slide)}
        if not words:
            continue
        examples.update(words)
        if len(examples) > 1:
            return None
        for line in passage.sentences:
            if re.search(r"\brevers(?:e|es|ing) (?:the|this|a) string\b", line.text, re.I):
                anchors.add(f"[{format_timestamp(line.start_s)}]")
    if not examples or not anchors:
        return None
    word = examples.pop()
    result = word[::-1]
    claim = re.compile(
        rf"{expression}`?[^`\n]*?\b(?:evaluat(?:es?|ing) to|returns?|gives?|yields?) "
        r"`([a-zA-Z]{2,64})`"
    )

    def correct(text: str) -> str:
        if not (match := claim.search(text)) or not anchors.intersection(re.findall(TIME, text)):
            return text
        if sorted(match[1]) != sorted(word) or re.search(
            r"\b(?:if|would|could|slide|suppose|quoted?|transcript)\b|\?", text, re.I
        ):
            return text
        return text[: match.start(1)] + result + text[match.end(1) :]

    return correct


def _article(question: str, passages: Sequence[Passage]) -> Check | None:
    """In a membership test, distinguish the output article from a spoken 'an a'."""
    if not re.search(r"\b(?:letter|character)\b", question, re.I) or not all(
        re.search(rf"""['"`]{word}['"`]""", question) for word in ("a", "an")
    ):
        return None
    # Require both print branches on the same slide. An interleaved console
    # transcript can put a line of output between each pair of code lines.
    branches = re.compile(
        r"""(?m)^\s*if (\w+) in \w+:\s*\n(?:[^\n]*\n)?"""
        r"""\s*print\(["']([^"'\n]+) an ["']\s*\+\s*\1\b[^\n]*\n"""
        r"""(?:[^\n]*\n)?\s*else:\s*\n(?:[^\n]*\n)?"""
        r"""\s*print\(["']\2 a ["']\s*\+\s*\1\b"""
    )
    anchors = set()
    for passage in passages:
        if not passage.slide:
            continue
        slide = f"{passage.slide.text}\n{passage.slide.code}"
        if not branches.search(slide):
            continue
        for line in passage.sentences:
            if re.search(r"\botherwise,? use (?:just )?an a\b", line.text, re.I):
                anchors.add(f"[{format_timestamp(line.start_s)}]")
    if not anchors:
        return None
    claim = re.compile(
        rf"\botherwise,? (?:it |the program )?(?:uses?|prints?) "
        rf"""(?P<output>(?P<quote>["'`])an a(?P=quote)) (?P<link>{TIME})[.!]?$""",
        re.I,
    )

    def correct(text: str) -> str:
        if not (match := claim.search(text)) or match["link"] not in anchors:
            return text
        if re.search(r"\b(?:quoted?|transcript|slide|says?|said|would|could)\b|\?", text, re.I):
            return text
        return text[: match.start("output")] + "`a`" + text[match.end("output") :]

    return correct


def string_checks(question: str, passages: Sequence[Passage]) -> list[Check]:
    checks = (_reverse(question, passages), _article(question, passages))
    return [check for check in checks if check]
