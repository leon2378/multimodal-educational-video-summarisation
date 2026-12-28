"""Local checks for cited explanations. Only enable a check with matching fitted evidence."""

import re
from collections.abc import Callable, Mapping, Sequence
from itertools import pairwise

from lecture_core.notes import format_timestamp
from lecture_core.qa import Passage, Sentence, asks_for_setup
from lecture_llm.qa_focus import requested_count

TIME = r"\[\d{1,3}:\d\d(?::\d\d)?\]"
LINKS = rf"(?:[ \t]+{TIME})+"
Check = Callable[[str], str]


def _link(line: Sentence) -> str:
    return f"[{format_timestamp(line.start_s)}]"


def _slide(p: Passage) -> str:
    return f"{p.slide.text}\n{p.slide.code}" if p.slide else ""


_COMMON = frozenset(
    [
        "this",
        "that",
        "with",
        "from",
        "which",
        "they",
        "were",
        "then",
        "there",
        "into",
        "have",
        "what",
        "some",
        "would",
        "will",
        "these",
        "when",
        "about",
        "because",
    ]
)


def _terms(text: str) -> set[str]:
    return set(re.findall(r"[a-z]{4,}", text.lower())) - _COMMON


def _procedure(question: str, passages: Sequence[Passage], refs: Mapping[str, str]) -> Check | None:
    """Trim a mixed cluster only with a direct definition AND the listed steps on its slide."""
    subject = _terms(question)
    steps = {}
    previews = set()
    speech: dict[str, set[str]] = {}
    for p in passages:
        slide = _slide(p)
        numbered = len(re.findall(r"(?m)^\s*\d+[.)] ", slide)) >= 2
        relevant = subject & _terms(slide)
        for s in p.sentences:
            speech.setdefault(_link(s), set()).update(_terms(s.text))
            if re.match(r"let['\u2019]s (?:go into|talk about|look at)\b", s.text, re.I):
                previews.add(_link(s))
            if (
                numbered
                and relevant & _terms(s.text)
                and re.search(r"\b(?:is|are|gives?|means?|describes?)\b", s.text, re.I)
                and re.search(r"\b(?:steps|procedure|instructions)\b", s.text, re.I)
            ):
                steps[_link(s)] = _terms(slide)
    if not steps:
        return None
    chapters = {f"[{time}]" for ref, time in refs.items() if ref.startswith("C")}

    def check(text: str) -> str:
        match = re.search(rf"({LINKS})(?=[.!?]\s*$)", text)
        if not match or not re.search(r"\b(?:steps|procedure|instructions)\b", text, re.I):
            return text
        links = re.findall(TIME, match[1])
        claim = _terms(text[: match.start()])
        anchors = [
            t
            for t in links
            if t in steps and len(speech[t] & claim) >= 2 and len(steps[t] & claim) >= 4
        ]
        if len(anchors) != 1 or len(links) < 2:
            return text
        # Keep any other link with distinct supporting terms. No invented replacement.
        rest = claim - speech[anchors[0]]
        kept = [
            t
            for t in links
            if t in anchors or t in chapters or (t not in previews and speech.get(t, set()) & rest)
        ]
        return text[: match.start()] + " " + " ".join(kept) + text[match.end() :]

    return check


def _list_extra(question: str, passages: Sequence[Passage]) -> Check | None:
    """Drop an unasked-for rationale after a complete list only for a filler-only citation."""
    count = requested_count(question)
    if not count or re.search(
        r"\b(?:why|explain|describe|justify|advantages?|differences?)\b", question, re.I
    ):
        return None
    lines: dict[str, set[str]] = {}
    for p in passages:
        for s in p.sentences:
            lines.setdefault(_link(s), set()).add(s.text)
    filler = {
        t
        for t, contents in lines.items()
        if len(contents) == 1
        and re.fullmatch(
            r"(?i)(?:and |so )?(?:you get the idea|okay|right|there it is)[.!?]?",
            next(iter(contents)),
        )
    }
    focus = {
        t
        for t, contents in lines.items()
        if len(contents) == 1
        and re.fullmatch(
            r"(?i)this is the one we(?:'re| are) going to focus on[.!]?", next(iter(contents))
        )
    }
    if not filler and not focus:
        return None
    bullets = 0

    def check(text: str) -> str:
        nonlocal bullets
        if re.match(r"^\s*(?:[-*+]|\d+[.)])\s+", text) and re.search(TIME, text):
            bullets += 1
        elif bullets == count and (links := set(re.findall(TIME, text))):
            if links <= filler and re.search(
                r"\b(?:better|worse|faster|slower|more \w+) than\b.*\bbecause\b", text, re.I
            ):
                return ""
            if links <= focus and re.search(
                r"\b(?:most (?:appropriate|effective)|best) (?:way|method|approach)\b", text, re.I
            ):
                return ""
        return text

    return check


def _successive_changes(question: str, passages: Sequence[Passage]) -> Check | None:
    if not (
        re.search(r"\b(?:growth|increase|rate|ratio)\b", question, re.I)
        and re.search(r"\b(?:better|worse|faster|slower|versus|vs|than)\b", question, re.I)
    ):
        return None
    changes = {}
    for p in passages:
        for a, b in pairwise(p.sentences):
            first = re.search(r"\bby (\d{1,6})[:, ]+.*?factor of (\d{1,6})\b(?!\.\d)", a.text, re.I)
            second = re.search(
                r"\banother (\d{1,6})\b.*?increases?\b.*?(?<![.\d])(\d{1,6})%", b.text, re.I
            )
            if (
                first
                and second
                and first[1] == second[1]
                and b.start_s - a.start_s <= 15
                and int(first[2]) * 100 != 100 + int(second[2])
                and not re.search(r"\b(?:not|never|instead)\b", a.text + " " + b.text, re.I)
            ):
                changes[_link(a)] = (first[2], second[2], _link(b))
    if len(changes) != 1:
        return None
    at, (factor, percent, following) = next(iter(changes.items()))
    scale = rf"(?:factor of {factor}|doubles?)" if factor == "2" else rf"factor of {factor}"
    claim = re.compile(rf"\b({scale}) {re.escape(at)}(?=[,.;]|$)", re.I)

    def correct(text: str) -> str:
        if re.search(r"\b(?:example|first|then|initially|every|each)\b|%", text, re.I):
            return text
        match = claim.search(text)
        if not match or not re.search(r"\b(?:growth|time|cost|rate)\b", text, re.I):
            return text
        before = text[: match.start()]
        before = re.sub(r"\balways (?=increases? by a $|$)", "", before, flags=re.I)
        if re.search(r"\balways\b", before, re.I):
            return text
        next_change = "increases by" if "double" in match[1].lower() else "by"
        return (
            f"{before}{match[1]} in the first step of this example {at} "
            f"and {next_change} {percent}% in the next {following}{text[match.end() :]}"
        )

    return correct


def _formula(question: str, passages: Sequence[Passage]) -> Check | None:
    """Swap a competing rule's citation only for a formula reproduced in full."""
    rule = re.compile(r"\b(?:law|rule) of \w+\b", re.I)
    requested = rule.findall(question.lower())
    if len(requested) != 1:
        return None
    name = requested[0]

    def normalise(value: str) -> str:
        return re.sub(r"[\s$]", "", value.replace(r"\times", "*").replace("\u00d7", "*"))

    candidates = set()
    competing = set()
    for p in passages:
        slide = _slide(p)
        for s in p.sentences:
            names = rule.findall(s.text.lower())
            if len(names) != 1 or re.search(r"\b(?:not|never|incorrect)\b", s.text, re.I):
                continue
            if names[0] != name:
                competing.add(_link(s))
            elif rule.findall(slide.lower()) == [name]:
                for line in slide.splitlines():
                    if re.search(r"\(.*\).*(?: is |=).*\(.*\)", line):
                        candidates.add((_link(s), normalise(line.lstrip("- "))))
    if not candidates or not competing:
        return None

    def correct(text: str) -> str:
        links = re.findall(TIME, text)
        if len(links) != 1 or links[0] not in competing or "$" not in text:
            return text
        expression = re.sub(r"^(?:Mathematically|In symbols), ", "", text, flags=re.I)
        formula = normalise(expression.replace(links[0], "").rstrip("."))
        matches = {at for at, value in candidates if value == formula}
        if len(matches) != 1:
            return text
        return text.replace(links[0], matches.pop())

    return correct


def _passes(question: str, passages: Sequence[Passage]) -> Check | None:
    if not re.search(r"\b(?:quadratic|worst.case|complexity)\b", question, re.I):
        return None
    named = re.search(r"\b([a-z]+) sort\b", question.lower())
    evidence = set()
    stops = {
        _link(s)
        for p in passages
        for s in p.sentences
        if re.search(r"\b(?:done|stop|finish)\b.*\bwithout (?:doing )?a swap\b", s.text, re.I)
    }
    for p in passages:
        slide = _slide(p)
        if named and named[1] not in {"this", "the", "a"} and named[1] not in _terms(slide):
            continue
        if not (
            re.search(r"\bwhile\b", slide) and re.search(r"until no more\s+swaps", slide, re.I)
        ):
            continue
        for a, b in pairwise(p.sentences):
            if (
                re.search(r"\border n\b.*\bloop\b", a.text, re.I)
                and re.search(r"\bloop n times\b", b.text, re.I)
                and b.start_s - a.start_s <= 12
            ):
                evidence.add((_link(a), _link(b)))
    if len(evidence) != 1:
        return None
    inner, outer = evidence.pop()
    amount = r"[`$]?(?:len\(\w+\)|n)\s*-\s*1[`$]?"
    exact = re.compile(
        rf"(?:Specifically, )?(?:it|the (?:algorithm|sort)|bubble sort) (?:requires|takes|needs) "
        rf"(?:performing )?(?:{amount} comparisons and )?(?:exactly )?{amount} passes"
        rf"(?: in the worst case)?(?:{LINKS})?\.?",
        re.I,
    )

    stop = stops.pop() if len(stops) == 1 else inner
    cited = False

    def correct(text: str) -> str:
        nonlocal cited
        previous, cited = (
            cited,
            inner in text and re.search(r"\b(?:pass|loop)\b", text, re.I) is not None,
        )
        if not exact.fullmatch(text.strip()) or not (previous or inner in text or outer in text):
            return text
        detail = "" if previous else f"Each pass does linear work {inner}. "
        return text.replace(
            text.strip(),
            detail + f"The number of passes is linear in the worst case {outer}. "
            f"The loop stops after a pass with no swaps {stop}.",
        )

    return correct


def _midpoint(question: str, passages: Sequence[Passage]) -> Check | None:
    if not asks_for_setup(question) or not re.search(r"\b(?:guess|midpoint)\b", question, re.I):
        return None
    formula = re.compile(r"(?im)^\s*\w+\s*=\s*(\((?:low *\+ *high|high *\+ *low)\) */ *2\.0)\s*$")
    options = set()
    bounds = set()
    exceptions = set()
    for p in passages:
        for line in p.sentences:
            if re.search(r"\broot\b.*less than (?:1|one)\b.*outside .*bound", line.text, re.I):
                exceptions.add(_link(line))
        expressions = set(formula.findall(_slide(p)))
        if len(expressions) != 1:
            continue
        expr = expressions.pop()
        if upper := re.search(r"(?m)^low *= *0\s+high *= *([a-z]+)\s*$", _slide(p)):
            for line in p.sentences:
                if re.search(rf"\blow\b.*\b0\b.*\bhigh\b.*\b{upper[1]}\b", line.text, re.I):
                    bounds.add((upper[1], _link(line)))
        for i, s in enumerate(p.sentences):
            if not re.search(r"\b(?:halfway|midpoint)\b", s.text, re.I):
                continue
            for line in p.sentences[i + 1 : i + 5]:
                if line.start_s - s.start_s <= 25 and re.search(
                    r"\b(?:use|using|do|doing) floating[ -]point division\b", line.text, re.I
                ):
                    options.add((expr, _link(s), _link(line)))
    if len(options) != 1:
        return None
    expression, at, division = options.pop()

    def correct(text: str) -> str:
        if len(bounds) == len(exceptions) == 1 and re.search(r"\broot\b", question, re.I):
            high, setup = next(iter(bounds))
            if setup in text and re.fullmatch(
                rf"(?:The lecturer|We) sets? the low boundary to `?0`? and the high boundary "
                rf"to `?{high}`? because [^.!?]+cannot be (?:any )?greater than [^\[]+{LINKS}\.",
                text,
                re.I,
            ):
                return (
                    f"The first version starts with `low = 0` and `high = {high}` {setup}. "
                    f"For positive inputs below one the root can fall outside these bounds "
                    f"{next(iter(exceptions))}."
                )
        if (
            text.rstrip(". ").endswith(at)
            and re.search(r"\b(?:halfway|midpoint)\b", text, re.I)
            and not re.search(r"division|float|/|always", text, re.I)
        ):
            return text.replace(
                at,
                f"{at}. This example uses floating-point division, `{expression}` {division}",
                1,
            )
        return text

    return correct


def _positions(question: str, passages: Sequence[Passage]) -> Check | None:
    if not (
        re.search(r"\bpasses\b", question, re.I)
        and re.search(r"position|guarantee", question, re.I)
    ):
        return None
    explicit = set()
    pointing = set()
    for p in passages:
        for a, b in pairwise(p.sentences):
            if b.start_s - a.start_s > 12:
                continue
            if re.search(r"after the first\b.*largest\b.*at the end", a.text, re.I) and re.search(
                r"after the second\b.*largest\b.*next place", b.text, re.I
            ):
                explicit.add((_link(a), _link(b)))
            if re.search(r"first pass.*biggest.*here", a.text, re.I) and re.search(
                r"second pass.*second biggest.*there", b.text, re.I
            ):
                pointing.add((_link(a), _link(b)))
    if len(explicit) != 1 or len(pointing) != 1:
        return None
    first, second = explicit.pop()
    here, there = pointing.pop()

    def correct(text: str) -> str:
        if not re.search(r"largest\b.*end.*second largest\b.*(?:end|last)", text, re.I):
            return text
        if not re.search(
            rf"end\b[^[]*{re.escape(here)}.*second largest\b[^[]*{re.escape(there)}", text, re.I
        ):
            return text
        return text.replace(f"{there} {here}", there).replace(here, first).replace(there, second)

    return correct


def claim_checks(
    question: str, passages: Sequence[Passage], refs: Mapping[str, str]
) -> list[Check]:
    return [
        c
        for c in (
            _procedure(question, passages, refs),
            _list_extra(question, passages),
            _successive_changes(question, passages),
            _formula(question, passages),
            _passes(question, passages),
            _midpoint(question, passages),
            _positions(question, passages),
        )
        if c is not None
    ]
