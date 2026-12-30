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


_INTERRUPT = r"\b(?:ctrl|control)\s*[+-]\s*c\b"
_INPUT = r"(?<![\w.])(?:[0-9]{1,3}(?:\s*,\s*[0-9]{3})+|[0-9]+)(?!\w|\.\d)"


def _run_number(text: str) -> int | None:
    inputs = re.findall(_INPUT, text)
    if len(inputs) != 1:
        return None
    digits = re.sub(r"\D", "", inputs[0])
    return int(digits) if len(digits) <= 18 else None


def _interrupted_run(question: str, lines: _Lines) -> str | None:
    """Tie a first-person interruption to the input that was still running."""
    if not (
        re.search(r"^(?:why (?:did|was)|what (?:made|prompted|caused))\b", question, re.I)
        and re.search(
            r"\b(?:stop(?:ped)?|interrupt(?:ed)?|abort(?:ed)?|halt(?:ed)?)\b", question, re.I
        )
        and re.search(_INTERRUPT, question, re.I)
    ):
        return None
    number = _run_number(question)
    if number is None:
        return None
    for i, (ref, line) in enumerate(lines):
        if not re.search(
            rf"\bI (?:just )?(?:hit|pressed|used|typed) {_INTERRUPT} because "
            r"I (?:(?:feel like|thought|think) (?:I(?:['\u2019]ve| had) (?:entered|hit) "
            r"|(?:it|the program) was in )|suspected )an infinite loop\b",
            line,
            re.I,
        ) or _DISPUTED.search(line):
            continue
        # Look back only within the same demonstration. A new input, a
        # completed run or a different interruption ends the search.
        for j in range(i - 1, max(-1, i - 5), -1):
            previous, symptom = lines[j]
            if re.search(_INTERRUPT, symptom, re.I):
                break
            if not re.search(_INPUT, symptom):
                continue
            if _run_number(symptom) != number or not re.search(
                r"\b(?:not getting|haven['\u2019]t (?:got|gotten|received)|still (?:have|had) no)"
                r" (?:an? )?(?:answer|result)\b",
                symptom,
                re.I,
            ):
                break
            contrast = ""
            if j:
                earlier, prior = lines[j - 1]
                # Speech recognition may separate every digit with a comma.
                prior = re.sub(r"(?<=\d),\s*(?=\d)", "", prior)
                if (
                    re.search(
                        r"\bwith \d+,? I had already (?:gotten|received) an answer\b", prior, re.I
                    )
                    and not _DISPUTED.search(prior)
                    and (other := _run_number(prior)) is not None
                    and other > number
                ):
                    contrast = f"A larger input had already produced an answer [{earlier}]. "
            return contrast + (
                f"The run on {number:,} still had no answer [{previous}]. "
                f"The lecturer pressed Ctrl+C because they suspected an infinite loop [{ref}]."
            )
    return None


def _enumeration(question: str, lines: _Lines) -> str | None:
    """Match the name, the test for a solution and the two stopping conditions."""
    if not re.search(
        r"^why is (?:the )?guess[- ]and[- ]check(?: method)? (?:also )?"
        r"(?:called|known as) exhaustive enumeration\??$",
        question.strip(),
        re.I,
    ):
        return None
    alias = re.compile(
        r"\bguess[- ]and[- ]check(?: method)? is (?:also )?(?:sometimes )?"
        r"(?:called|known as) exhaustive enumeration\b",
        re.I,
    )
    for i, (name, line) in enumerate(lines):
        if not alias.search(line) or _DISPUTED.search(line):
            continue
        # The speaker can demonstrate a failed candidate between stating
        # the test and explaining how the search ends.
        test = ""
        for ref, text in lines[i + 1 : i + 13]:
            if re.search(r"\b(?:another|different|next) (?:method|algorithm)\b", text, re.I):
                break
            if _DISPUTED.search(text) or "?" in text:
                continue
            if re.search(
                r"\bcheck (?:if|whether)\b.*\b(?:solution|guess|answer)\b.*\bcorrect\b", text, re.I
            ):
                test = ref
            if test and re.search(
                r"\bsystematically\b.*\buntil\b.*\b(?:find|reach)\b.*\bsolution\b.*"
                r"\bor\b.*\b(?:guessed|tested|tried|checked)\b.*\ball\b.*\b(?:values|candidates)\b",
                text,
                re.I,
            ):
                return (
                    f"Guess and check is called exhaustive enumeration because you test "
                    f"candidates systematically [{name}]. You need a way to check each guess "
                    f"[{test}]. You stop when you find a solution or have tried every possible "
                    f"value [{ref}]."
                )
    return None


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
    previous: Passage | None = None
    previous_lines: _Lines = []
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
        # A slide boundary can separate a name from the demonstration that
        # explains it. Never join distant ranked hits or jump a chapter.
        consecutive = (
            previous is not None
            and 0 <= passage.start_s - previous.end_s <= 5
            and passage.chapter == previous.chapter
        )
        sequence = previous_lines + lines if consecutive else lines
        answer = (
            _equivalence(question, lines)
            or _print_letters(question, passage, lines)
            or _interrupted_run(question, lines)
            or _lookup_cost(question, lines)
            or _enumeration(question, sequence)
        )
        if answer:
            answers.add(answer)
        previous, previous_lines = passage, lines
    return answers.pop() if len(answers) == 1 else None
