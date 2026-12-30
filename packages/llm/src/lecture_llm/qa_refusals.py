"""Recover a refused answer only from a complete, directly supported explanation.

Use only fitted evidence and issued speech IDs. Never run slide code or copy arbitrary
text into the answer. Unsupported, compound and ambiguous requests stay refused.
"""

import re
from collections.abc import Sequence

from lecture_core.notes import format_timestamp
from lecture_core.qa import Passage

_Lines = list[tuple[str, str]]
_DISPUTED = re.compile(
    r"\b(?:not|never|cannot|wrong|incorrect|false|might|perhaps|unless)\b|n['\u2019]t\b", re.I
)
_LANGUAGE = re.compile(r"\b(?:another|any other|other|different) (?:programming )?language\b", re.I)
_SOURCE = re.compile(
    r"\b(?:compute\w*|program)\b(?: [a-z]+){0,6} in ([a-z][a-z0-9+#-]{0,31})(?=[\s,.]|$)",
    re.I | re.ASCII,
)
_EQUIVALENCE = re.compile(
    r"\bcomputes? (?:the )?(?:exact )?same (?:thing|result|value|output) "
    r"in any other (?:programming )?language\b",
    re.I,
)


def _equivalence(question: str, lines: _Lines) -> str | None:
    """Keep the premise and conclusion together when a spoken sentence is split."""
    if (
        not _LANGUAGE.search(question)
        or not re.search(r"\b(?:same|equivalen\w*|theoretical)\b", question, re.I)
        or not re.search(r"\b(?:comput\w*|programs?|results?|outputs?)\b", question, re.I)
    ):
        return None
    for i, (ref, premise) in enumerate(lines):
        if not (source := _SOURCE.search(premise)) or not re.search(
            rf"\bin {re.escape(source[1])}(?!\w)", question, re.I
        ):
            continue
        statement = premise
        links = f"[{ref}]"
        if i + 1 < len(lines) and not _EQUIVALENCE.search(statement):
            following, conclusion = lines[i + 1]
            statement += " " + conclusion
            links += f" [{following}]"
        if (
            _EQUIVALENCE.search(statement)
            and re.search(r"\b(?:in theory|theoretically)\b.*\bcan\b", statement, re.I)
            and re.search(r"\bif\b", premise, re.I)
            and not _DISPUTED.search(statement)
            and "?" not in statement
        ):
            return (
                "In theory, a program in any other language can compute the same result "
                f"as one in {source[1]} {links}."
            )
    return None


# Recognise only two direct equality tests on the same variable per condition.
# A literal single letter is safe to present as code. Never evaluate the expression.
_PRINT = re.compile(
    r"""(?m)^[ \t]*if +(\w+(?:\[\w+\])?) *== *['"]([a-zA-Z])['"] +or +"""
    r"""\1 *== *['"]([a-zA-Z])['"] *:\s*print\(([^\n()]*)\)[ \t]*$"""
)
_LETTER = re.compile(r"""\b(?:is|equals?|equal to) (?:an? )?['"]?([a-zA-Z])['"]?\b""")


def _print_letters(question: str, passage: Passage, lines: _Lines) -> str | None:
    if not passage.slide or not all(
        re.search(term, question, re.I)
        for term in (r"\b(?:which|what) (?:letters|characters)\b", r"\bprint\b", r"\bboth\b")
    ):
        return None
    slide = f"{passage.slide.text}\n{passage.slide.code}"
    tests = _PRINT.findall(slide)
    if len(tests) != 2 or len(re.findall(r"\bprint\s*\(", slide)) != 2:
        return None
    (first, x, y, output), (second, a, b, other) = tests
    if first == second or x == y or {x, y} != {a, b} or output != other:
        return None
    # The slide may be repeated over several passages. Require two spoken tests
    # on this one, rather than citing an unrelated sentence on the same slide.
    matches = []
    for ref, text in lines:
        condition = re.split(r"\bprint\b", text, maxsplit=1, flags=re.I)
        if (
            len(condition) == 2
            and re.search(r"\bif\b.*\bor\b", condition[0], re.I)
            and not _DISPUTED.search(text)
            and "?" not in text
            and set(_LETTER.findall(condition[0])) == {x, y}
        ):
            matches.append(ref)
    if len(matches) != 2:
        return None
    return f"Both versions print when they encounter `{x}` or `{y}` [{matches[0]}] [{matches[1]}]."


def _lookup_cost(question: str, lines: _Lines) -> str | None:
    if not all(
        re.search(term, question, re.I)
        for term in (
            r"\b(?:comparison|inequality|condition)\b",
            r"\bsort(?:ing)?\b",
            r"\b(?:one|single) (?:lookup|search)\b",
        )
    ):
        return None
    for i, (first, setup) in enumerate(lines):
        if not re.search(r"\b(?:cost|time) of sorting\b", setup, re.I):
            continue
        comparison = setup
        links = f"[{first}]"
        if i + 1 < len(lines) and not re.search(r"\bplus\b", setup, re.I):
            second, comparison = lines[i + 1]
            links += f" [{second}]"
        if (
            re.search(
                r"\b(?:cost|time|sorting)(?: of sorting)? plus\b.*\b(?:log n|logarithmic)\b.*"
                r"\bless than\b.*\b(?:order n|linear)\b",
                comparison,
                re.I,
            )
            and re.search(r"\b(?:search|lookup)\b", comparison, re.I)
            and not _DISPUTED.search(setup + " " + comparison)
        ):
            return (
                "Sorting once plus a logarithmic search would have to cost less "
                f"than a linear scan {links}."
            )
    return None


def recover_refusal(
    question: str, passages: Sequence[Passage], references: dict[str, str]
) -> str | None:
    """Return a narrowly supported answer with the same raw IDs as the model."""
    if (
        not passages
        or question.count("?") > 1
        or _DISPUTED.search(question)
        or re.search(
            r"\band (?:why|how|what|which|when|where|explain|show|describe)\b", question, re.I
        )
    ):
        return None
    answers = set()
    index = 0
    for passage in passages:
        if passage.label or passage.lecture_id != passages[0].lecture_id:
            return None
        lines = []
        for sentence in passage.sentences:
            index += 1
            ref = f"S{index}"
            if references.get(ref) != format_timestamp(sentence.start_s):
                return None
            lines.append((ref, sentence.text))
        answer = (
            _equivalence(question, lines)
            or _print_letters(question, passage, lines)
            or _lookup_cost(question, lines)
        )
        if answer:
            answers.add(answer)
    return answers.pop() if len(answers) == 1 else None
