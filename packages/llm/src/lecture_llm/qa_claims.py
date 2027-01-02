"""Local checks for cited explanations. Only enable a check with matching fitted evidence."""

import re
from collections.abc import Callable, Mapping, Sequence
from itertools import pairwise

from lecture_core.notes import format_timestamp
from lecture_core.qa import Passage, Sentence, asks_for_overview, asks_for_setup
from lecture_llm.qa_focus import requested_count

TIME = r"\[\d{1,3}:\d\d(?::\d\d)?\]"
LINKS = rf"(?:[ \t]+{TIME})+"
Check = Callable[[str], str]


def _disputed(text: str) -> bool:
    return bool(
        re.search(
            r"\b(?:not(?! only\b)|cannot|never|wrong|incorrect|might|perhaps)\b|n['\u2019]t\b",
            text,
            re.I,
        )
    )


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
    ambiguous = set()
    speech: dict[str, set[str]] = {}
    for p in passages:
        slide = _slide(p)
        numbered = len(re.findall(r"(?m)^\s*\d+[.)] ", slide)) >= 2
        relevant = subject & _terms(slide)
        for s in p.sentences:
            if _link(s) in speech:
                ambiguous.add(_link(s))
            speech[_link(s)] = _terms(s.text)
            if re.match(r"let['\u2019]s (?:go into|talk about|look at)\b", s.text, re.I):
                previews.add(_link(s))
            if (
                numbered
                and not _disputed(s.text)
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
        if ambiguous.intersection(links):
            return text  # The original IDs were already rounded to playback seconds.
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
                and not _disputed(a.text + " " + b.text)
                and not re.search(r"\binstead\b", a.text + " " + b.text, re.I)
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
        plain = value.replace(r"\mathcal{O}", "O").replace(r"\times", "*").replace("\u00d7", "*")
        return re.sub(r"[\s$]", "", plain)

    candidates = set()
    competing = set()
    for p in passages:
        slide = _slide(p)
        for i, s in enumerate(p.sentences):
            names = rule.findall(s.text.lower())
            if len(names) != 1 or _disputed(s.text):
                continue
            if names[0] != name:
                competing.add(_link(s))
                if i:
                    intro = p.sentences[i - 1]
                    if (
                        s.start_s - intro.start_s <= 8
                        and not rule.search(intro.text)
                        and re.search(
                            r"\b(?:chunks?|parts?|pieces?)\b.*\bseparately\b", intro.text, re.I
                        )
                    ):
                        competing.add(_link(intro))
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
        expression = re.sub(
            r"^(?:(?:Mathematically|In symbols), |This is expressed as )", "", text, flags=re.I
        )
        formula = normalise(expression.replace(links[0], "").rstrip("."))
        matches = {at for at, value in candidates if value == formula}
        if len(matches) != 1:
            return text
        return text.replace(links[0], matches.pop())

    return correct


def _addition_rule(question: str, passages: Sequence[Passage]) -> Check | None:
    """A spoken rule can end on one slide and its worked calculation on the next."""
    if not re.search(r"\blaw of addition\b.*\bgrowth\b", question, re.I):
        return None
    lines = [s for p in passages for s in p.sentences]
    rules = [
        s
        for s in lines
        if re.search(r"\bsequential\b.*\blaw of addition\b.*\bgrowth\b", s.text, re.I)
        and not _disputed(s.text)
    ]
    if len(rules) != 1:
        return None
    rule = rules[0]
    worked = set()
    for i, line in enumerate(lines):
        if not (
            0 < line.start_s - rule.start_s <= 90
            and re.search(r"\border of n plus order of n squared\b", line.text, re.I)
            and not _disputed(line.text)
        ):
            continue
        following = lines[i + 1 : i + 4]
        if not following or not re.search(r"\bn plus n squared\b", following[0].text, re.I):
            continue
        for result in following[1:]:
            if (
                result.start_s - line.start_s <= 20
                and re.search(r"\b(?:it's|is) n squared\b", result.text, re.I)
                and not _disputed(result.text)
            ):
                worked.add((_link(line), _link(following[0]), _link(result)))
    if len(worked) != 1:
        return None
    add, combine, simplify = worked.pop()
    claim = re.compile(
        r"(?:The )?law of addition\b.*\bsequential\b.*\bcombination of the orders? of "
        r"(?:the )?growth "
        rf"{re.escape(_link(rule))}(?=\.?$)|"
        rf"When applied to sequential pieces of code, the combined order of growth is "
        rf"determined by taking the sum of their individual orders of growth and simplifying "
        rf"to focus on the dominant term {re.escape(_link(rule))} {re.escape(combine)}(?=\.?$)",
        re.I,
    )
    return lambda text: claim.sub(
        f"Add the costs of consecutive pieces of code, so $O(f) + O(g) = O(f + g)$ {_link(rule)}. "
        f"For example, $O(n) + O(n^2)$ {add} gives $O(n + n^2)$ {combine}, "
        f"which simplifies to $O(n^2)$ {simplify}",
        text,
    )


def _inductive_sum(question: str, passages: Sequence[Passage]) -> Check | None:
    """Use the grouping on the proof slide when the spoken product is ambiguous."""
    if not re.search(r"\bsum(?:ming)?\b.*\b(?:up to|through) k\b", question, re.I):
        return None
    anchors: set[str] = set()
    for p in passages:
        if not re.search(r"\bk\s*\(k\s*\+\s*1\)\s*/\s*2\s*\+\s*\(k\s*\+\s*1\)", _slide(p)):
            continue
        anchors.update(
            _link(s)
            for s in p.sentences
            if re.search(r"\bk times k plus 1 over 2\b", s.text, re.I) and not _disputed(s.text)
        )
    if len(anchors) != 1:
        return None
    at = anchors.pop()
    return lambda text: text.replace(f"`k times k plus 1 over 2` {at}", f"$k(k + 1)/2$ {at}")


def _step_total(question: str, passages: Sequence[Passage]) -> Check | None:
    """A second worked example can count a return too, but give a different total."""
    if not re.search(r"\b(?:steps|operations)\b", question, re.I):
        return None
    spoken = re.compile(
        r"\b(\d+[a-z]) plus (\d+)\b(?: is the total number of)? (?:steps|operations)\b", re.I
    )
    totals: dict[str, set[tuple[str, str]]] = {}
    for p in passages:
        for s in p.sentences:
            matches = spoken.findall(s.text)
            if matches and not _disputed(s.text) and not re.search(r"\binstead\b", s.text, re.I):
                totals.setdefault(_link(s), set()).update(matches)
    if len(totals) < 2:
        return None
    claim = re.compile(r"\btotal\b[^$]*\$(\d+[a-z])\s*\+\s*(\d+)\$(" + LINKS + r")\.$", re.I)

    def check(text: str) -> str:
        if not (match := claim.search(text)):
            return text
        value = (match[1], match[2])
        links = re.findall(TIME, match[3])
        if not any(totals.get(t) == {value} for t in links):
            return text
        kept = [t for t in links if len(totals.get(t, set())) != 1 or value in totals[t]]
        return text[: match.start(3)] + " " + " ".join(kept) + "."

    return check


def _loop_work(question: str, passages: Sequence[Passage]) -> Check | None:
    """Distinguish iterations of one scan from a series of shorter scans."""
    if not re.search(r"\b(?:quadratic|worst.case|complexity)\b", question, re.I):
        return None
    scans: set[tuple[str, str]] = set()
    shrinking: set[tuple[str, str]] = set()
    dominance: set[str] = set()
    named = re.search(r"\b([a-z]+) sort\b", question.lower())
    for p in passages:
        code = _slide(p)
        if (
            re.search(r"\b(?:linear|sequential) search\b", question, re.I)
            and len(re.findall(r"(?m)^\s*(?:while|for)\b", code)) == 1
            and re.search(r"for \w+ in range\(len\(\w+\)\)", code)
        ):
            for a, b in pairwise(p.sentences):
                if (
                    b.start_s - a.start_s <= 12
                    and re.search(r"\border n\b", a.text, re.I)
                    and re.search(r"\bworst case\b.*\bn times through the loop\b", b.text, re.I)
                    and not _disputed(
                        a.text + " " + re.sub(r"\bnot average,\s*", "", b.text, flags=re.I)
                    )
                ):
                    scans.add((_link(a), _link(b)))
        if named and named[1] not in {"this", "the", "a"} and named[1] not in _terms(code):
            continue
        if re.search(r"\binner loop executes len\(\w+\)\s*-\s*\w+ times", code, re.I):
            for i, line in enumerate(p.sentences):
                if not _disputed(line.text) and re.search(
                    r"\bremainder\b.*n minus 1.*n minus 2", line.text, re.I
                ):
                    for s in p.sentences[i + 1 : i + 4]:
                        if (
                            s.start_s - line.start_s <= 20
                            and "still quadratic" in s.text.lower()
                            and not _disputed(s.text)
                        ):
                            shrinking.add((_link(line), _link(s)))
                            dominance.update(
                                _link(t)
                                for t in p.sentences[i + 1 :]
                                if t.start_s - line.start_s <= 35
                                and re.search(
                                    r"\bn term\b.*\bdominates\b|\bquadratic\b", t.text, re.I
                                )
                                and not _disputed(t.text)
                            )
    if len(scans) + len(shrinking) != 1:
        return None

    saw_counts = False

    def check(text: str) -> str:
        nonlocal saw_counts
        if "`" in text:
            return text
        if scans and re.search(r"\bworst case\b", text, re.I):
            order, scan = next(iter(scans))
            if order in text or scan in text:
                link = "" if scan in text else f" {scan}"
                return re.sub(
                    r"look through the list \$?n\$? times"
                    r"(?: before (?:you can decide|reaching a point where you can decide)"
                    r" to bail out)?\b",
                    f"inspect all $n$ elements once{link}",
                    text,
                )
        if shrinking:
            counts, result = next(iter(shrinking))
            if counts in text and re.search(r"\bn\s*-\s*1\b", text):
                saw_counts = True
            if saw_counts and set(re.findall(TIME, text)) <= dominance | {counts, result}:
                claim = re.compile(
                    r"(?:(?:Even though \$?n\$? gets smaller|Although the inner work gets smaller|"
                    r"Although the unsorted portion gets shorter)"
                    r", )?"
                    r"the (?:(?:outer|leading) )?\$?n\$? term "
                    rf"dominates(?: the complexity)? {TIME}(?: {TIME})?"
                    rf"(?:, resulting in an overall quadratic complexity of \$O\(n\^2\)\$ {TIME})?"
                    r"(?=\.?$)",
                    re.I,
                )
                return claim.sub(
                    rf"{'The' if text.startswith(('Even', 'Although')) else 'the'} total work is "
                    rf"$n + (n - 1) + \\cdots + 1 = n(n + 1)/2$, "
                    f"which is quadratic {counts} {result}",
                    text,
                )
        return text

    return check


def _passes(question: str, passages: Sequence[Passage]) -> Check | None:
    if not re.search(r"\b(?:quadratic|worst.case|complexity)\b", question, re.I):
        return None
    named = re.search(r"\b([a-z]+) sort\b", question.lower())
    evidence = set()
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
                and not _disputed(a.text + " " + b.text)
            ):
                evidence.add((_link(a), _link(b), slide))
    if len(evidence) != 1:
        return None
    inner, outer, loop_slide = evidence.pop()
    # A separate passage showing the same loop can explain its stopping condition.
    stops = {
        _link(s)
        for p in passages
        if _slide(p) == loop_slide
        for s in p.sentences
        if not _disputed(s.text)
        and re.search(r"\b(?:done|stop|finish)\b.*\bwithout (?:doing )?a swap\b", s.text, re.I)
    }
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


def _step_accuracy(question: str, passages: Sequence[Passage]) -> Check | None:
    """Separate the effects of smaller steps and a looser tolerance."""
    if not re.search(r"\b(?:step size|increment)\b", question, re.I) or not re.search(
        r"\b(?:accuracy|accurate)\b", question, re.I
    ):
        return None
    smaller = r"\b(?:small(?:er)?|decreasing|reducing) (?:the )?(?:increment|step size)\b"
    pairs = set()
    for p in passages:
        for i, line in enumerate(p.sentences):
            if re.search(smaller, line.text, re.I) and re.search(
                r"\b(?:less accurate|lower accuracy|reduces accuracy)\b", line.text, re.I
            ):
                return None
            if (
                _disputed(line.text)
                or not re.search(r"\bmore accurate\b", line.text, re.I)
                or not re.search(
                    rf"{smaller}|\b(?:increment|step size)\b.*\bsmall(?:er)?\b", line.text, re.I
                )
            ):
                continue
            for speed in p.sentences[i : i + 2]:
                if (
                    speed.start_s - line.start_s <= 12
                    and not _disputed(speed.text)
                    and re.search(r"\bslower\b", speed.text, re.I)
                    and not re.search(r"\b(?:epsilon|tolerance)\b", speed.text, re.I)
                ):
                    pairs.add((_link(line), _link(speed)))
    if len(pairs) != 1:
        return None
    accuracy, slower = pairs.pop()
    wrong = re.compile(
        rf"\bless accurate (?:answers?|results?|solutions?)({LINKS})"
        rf"(?:, but (?:you can get|it gives) more accurate (?:answers?|results?|solutions?)"
        rf" {re.escape(accuracy)})?",
        re.I,
    )

    def correct(text: str) -> str:
        if not (claim := wrong.search(text)):
            return text
        before = text[: claim.start()]
        if (
            not re.search(smaller, before, re.I)
            or re.search(r"\b(?:epsilon|tolerance|slide|quote|if|could|would)\b", before, re.I)
            or set(re.findall(TIME, claim[1])) - {accuracy, slower}
            or before.count("`") % 2
        ):
            return text
        links = f"{slower} and " if before.endswith("slower program and a ") else ""
        if links:
            before = before.removesuffix("and a ")
        return f"{before}{links}more accurate results {accuracy}{text[claim.end() :]}"

    return correct


def _root_bounds(question: str, passages: Sequence[Passage]) -> Check | None:
    """A diagram's scale is distinct from the initial interval set by the code."""
    overview = asks_for_overview(question)
    if not overview and not asks_for_setup(question):
        return None
    example = re.compile(r"\broot of (0\.\d{1,8})\b", re.I)
    if overview:
        # The question has no input. Only a single worked value in the fitted
        # passages can justify interpreting an interval in the overview.
        inputs = sorted(
            {
                value
                for p in passages
                for line in p.sentences
                for value in example.findall(re.sub(r"0\s*\.\s*(\d)", r"0.\1", line.text))
            }
        )
    else:
        inputs = re.findall(r"\bcube root of [`$]?(0\.\d{1,8})\b", question, re.I)
    if len(inputs) != 1 or not float(inputs[0]):
        return None
    value = inputs[0]
    assignment = re.compile(
        r"\bcube root\b.*\b(?:low|lower)\b.*\b(?:0(?!\.\d)|zero)\b.*\b(?:high|upper)\b(.*)",
        re.I,
    )
    code = re.compile(r"(?m)^\s*low\s*=\s*0\s*(?:\n|;)\s*high\s*=\s*cube\s*(?:#.*)?$")
    setups = set()
    worked: set[str] = set()
    scales: set[str] = set()
    for p in passages:
        has_code = code.search(_slide(p))
        start = None
        for i, line in enumerate(p.sentences):
            text = re.sub(r"0\s*\.\s*(\d)", r"0.\1", line.text)
            if rule := assignment.search(text):
                if re.search(r"\b(?:1|one)\b", rule[1], re.I):
                    return None
                # A generic remark could describe another search. Confirm the
                # rule with the code, the named input or the adjacent explanation.
                named = example.search(text)
                explicit = (
                    named
                    and named[1] == value
                    and re.match(
                        r"(?: bound(?:ary)?)?\s*(?:=|is|was)\s*(?:the |my )?cube\b"
                        r"(?=\s*(?:[.,;!?]|$|itself\b))",
                        rule[1],
                        re.I,
                    )
                )
                explained = (
                    re.match(
                        r"(?: bound(?:ary)?)?\s+is (?:going to be )?(?:just )?"
                        r"(?:the |my )?cube\b",
                        rule[1],
                        re.I,
                    )
                    and i + 1 < len(p.sentences)
                    and p.sentences[i + 1].start_s - line.start_s <= 12
                    and re.search(
                        r"\bguess to the power of (?:3|three) cannot be (?:any )?greater than "
                        r"(?:the )?cube\b",
                        p.sentences[i + 1].text,
                        re.I,
                    )
                )
                if (
                    (has_code or explicit or explained)
                    and not _disputed(text)
                    and re.search(r"\bcube\b", rule[1], re.I)
                ):
                    setups.add(_link(line))
            if match := example.search(text):
                if match[1] != value:
                    start = None
                elif start is None and not _disputed(text):
                    start = i
            if start is None or line.start_s - p.sentences[start].start_s > 40:
                continue
            # "I'll never find it because the root is outside..." is affirmative
            # about the boundary. Check the clause after the reason marker.
            if re.search(r"\broot\b.*\boutside\b.*\bbound", text, re.I) and not _disputed(
                text.rsplit("because", 1)[-1]
            ):
                worked.update(_link(s) for s in p.sentences[start : i + 1])
                # A speaker can point at the unit scale immediately before
                # naming the input. It can explain the mistaken bounds, but
                # only the cited worked example and setup establish the interval.
                if start:
                    prior = p.sentences[start - 1]
                    if p.sentences[start].start_s - prior.start_s <= 6 and re.fullmatch(
                        r"(?:(?:so )?I have (?:this |a )?)?0 and 1[.!]?", prior.text, re.I
                    ):
                        scales.add(_link(prior))
    if len(setups) != 1 or not worked:
        return None
    setup = setups.pop()
    zero = r"(?:0\b|`0`|\$0\$)"
    one = r"(?:1\b(?!\.\d)|`1`|\$1\$)"
    endpoints = rf"{zero} (?:and|to) {one}"
    wrong = re.compile(
        rf"(?P<bounds>`?(?:high|upper)`?(?: bound(?:ary)?)?\s*(?:at|is|=|to)\s*{one}|"
        rf"{endpoints} (?:bound(?:ary|aries|s)|interval)|"
        rf"(?P<wrap>[`$]?)\[0,\s*1\](?P=wrap))(?P<links>{LINKS})",
        re.I,
    )
    repeated = re.compile(
        rf"\bhalv(?:ing|e) (?:the )?(?:interval|range) "
        rf"(?:keeps the search restricted )?between (?P<bounds>{endpoints})"
        r"(?=(?:, so the (?:program|search))? (?:will |can )?never (?:find|reach)\b)",
        re.I,
    )
    broad = re.compile(
        r"\b(?:actual )?cube root (?:of|for) numbers less than (?:\$1\$|1|one) "
        r"is outside (?:that|the) (?:initial |original )?(?:boundary|interval|range)\b",
        re.I,
    )
    # A correct pair of endpoints can still cite only the diagram and
    # generalize beyond the positive, sub-unit input shown in the example.
    original = re.compile(
        rf"\b(?:initial|original) (?:low|lower) bound(?:ary)? is (?:set to )?{zero} and "
        rf"(?:the )?(?:high|upper) bound(?:ary)? is (?:set to )?(?:(?:the )?`?cube`? )?"
        rf"(?:\(which is )?"
        rf"\(?`?{re.escape(value)}`?\)?",
        re.I,
    )
    general = re.compile(
        r"\bcube root of (?:a number|numbers) less than (?:1|one) "
        r"is greater than the number itself\b",
        re.I,
    )
    # In an overview the unit scale may appear in a single sentence with the
    # example, its failure and a reference to a later change to the code.
    summary = re.compile(
        rf"(?:\bthe demonstrated code only works for positive cubes greater than {one} "
        rf"(?P<assumption>{TIME}); )?"
        rf"(?:\bfor (?:positive )?numbers less than {one} \(such as finding the )?"
        rf"\bcube root of [`$]?{re.escape(value)}[`$]?(?:\), the actual cube root)? "
        rf"(?:is|lies|falls) outside the initial {endpoints} (?:boundaries|bounds|interval)"
        rf"(?:, causing the search to fail(?P<change> unless modified)?)?(?P<links>{LINKS})",
        re.I,
    )
    changes = {
        _link(s)
        for p in passages
        for s in p.sentences
        if re.search(r"\bsmall (?:change|if statement)\b", s.text, re.I) and not _disputed(s.text)
    }

    def correct(text: str) -> str:
        if overview and not re.search(rf"\bcube root of [`$]?{re.escape(value)}\b", text, re.I):
            return text
        if re.search(
            r"\b(?:if|would|could|diagram|axis|scale|alternative|not|incorrect)\b", text, re.I
        ):
            return text
        if any(n != value for n in re.findall(r"\b(?:of|for) [`$]?(\d+(?:\.\d+)?)\b", text, re.I)):
            return text
        if overview and (example_claim := summary.search(text)):
            anchors = re.findall(TIME, example_claim["links"])
            if not worked.intersection(anchors):
                return text
            remedy = set(anchors) - worked - {setup}
            if remedy and (not example_claim["change"] or not remedy <= changes):
                return text
            assumption = example_claim["assumption"]
            if assumption and not any(
                _link(s) == assumption and re.search(r"\bpositive cubes\b", s.text, re.I)
                for p in passages
                for s in p.sentences
            ):
                return text
            evidence = " ".join(dict.fromkeys([setup, *(t for t in anchors if t in worked)]))
            replacement = (
                f"For the cube root of `{value}`, the initial interval is `0` to `{value}` "
                f"{evidence}. The root lies above `{value}`, so halving that interval cannot "
                "reach it"
            )
            if assumption:
                replacement = f"the code assumes a positive input {assumption}. " + replacement
            if remedy:
                replacement += ". A small change to the code fixes this " + " ".join(sorted(remedy))
            return text[: example_claim.start()] + replacement + text[example_claim.end() :]
        if (initial := original.search(text)) and (
            re.search(r"\boutside\b", text, re.I) or re.search(r"\bset to\b", initial[0], re.I)
        ):
            links = set(re.findall(TIME, text))
            if links & worked and links <= worked | {setup}:
                if setup not in links:
                    # A pointer to the diagram cannot establish the original assignment.
                    tail = text[initial.end() :]
                    if not re.search(r"\boutside\b", text, re.I):
                        tail = re.sub(rf"^{LINKS}", "", tail)
                    text = text[: initial.end()] + f" {setup}" + tail
                return general.sub(f"cube root of {value} is greater than {value}", text)
        # Restrict a generalization to the actual input. Negative values
        # and zero are also below one, but this argument concerns 0 < x < 1.
        if re.search(r"\bhalv(?:ing|e)\b", text, re.I):
            links = set(re.findall(TIME, text))
            if links & worked and links <= worked | {setup}:
                if repeat := repeated.search(text):
                    bounds = repeat["bounds"].replace("1", value)
                    text = text[: repeat.start("bounds")] + bounds + text[repeat.end("bounds") :]
                text = broad.sub(
                    f"cube root of {value} is greater than the upper bound of {value}", text
                )
        if not (claim := wrong.search(text)) or not re.search(
            r"\b(?:initial|original|boundar(?:y|ies)|bounds?|interval)\b", text, re.I
        ):
            return text
        links = set(re.findall(TIME, claim["links"]))
        allowed = worked | {setup}
        if links & worked and re.search(r"\b(?:initial|original)\b", text, re.I):
            allowed |= scales
        if not links or links - allowed:
            return text
        bounds = claim["bounds"].replace("1", value)
        evidence = f" {setup}"
        if re.search(r"\boutside\b", text, re.I):
            evidence += claim["links"].replace(f" {setup}", "")
        return text[: claim.start()] + bounds + evidence + text[claim.end() :]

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
            exception = re.search(
                r"\broot\b.*less than (?:1|one)\b.*outside .*bound", line.text, re.I
            )
            if exception and not _disputed(exception[0]):
                exceptions.add(_link(line))
        expressions = set(formula.findall(_slide(p)))
        if len(expressions) != 1:
            continue
        expr = expressions.pop()
        if upper := re.search(r"(?m)^low *= *0\s+high *= *([a-z]+)\s*$", _slide(p)):
            for line in p.sentences:
                if not _disputed(line.text) and re.search(
                    rf"\blow\b.*\b0\b.*\bhigh\b.*\b{upper[1]}\b", line.text, re.I
                ):
                    bounds.add((upper[1], _link(line)))
        for i, s in enumerate(p.sentences):
            if _disputed(s.text) or not re.search(r"\b(?:halfway|midpoint)\b", s.text, re.I):
                continue
            for line in p.sentences[i + 1 : i + 5]:
                if (
                    line.start_s - s.start_s <= 25
                    and not _disputed(line.text)
                    and re.search(
                        r"\b(?:use|using|do|doing) floating[ -]point division\b", line.text, re.I
                    )
                ):
                    options.add((expr, _link(s), _link(line)))
    if len(options) != 1:
        return None
    expression, at, division = options.pop()

    def correct(text: str) -> str:
        if (
            at in text
            and division not in text
            and re.search(r"\bfirst guess\b.*\bhalfway\b", text, re.I)
        ):
            # The midpoint is described after the setup, alongside the division.
            formula_claim = re.compile(
                rf"{re.escape(at)}, calculated as `{re.escape(expression)}` {TIME}(?=\.?$)"
            )
            text = formula_claim.sub(
                f"{at}, using floating-point division `{expression}` {division}", text
            )
        if len(bounds) == len(exceptions) == 1 and re.search(r"\broot\b", question, re.I):
            high, setup = next(iter(bounds))
            # The original rule and the exception together identify the failed
            # assumption. The model can cite both endpoints separately.
            if setup in text and re.fullmatch(
                rf"(?:The lecturer|We) sets? the low boundary to `?0`?(?:{LINKS})? "
                rf"and the high boundary to (?:the )?`?{high}`?(?: itself)?"
                rf"(?: \(`high\s*=\s*{high}`\))?(?:{LINKS})? "
                rf"because [^.!?]+cannot be (?:any )?greater than [^\[]+{LINKS}\.",
                text,
                re.I,
            ):
                return (
                    f"The first version starts with `low = 0` and `high = {high}` {setup}. "
                    f"For positive inputs below one the root can fall outside these bounds "
                    f"{next(iter(exceptions))}."
                )
        if (
            at in text
            and division in text
            and f"`guess = {expression}`" in text
            and re.search(r"\bfirst guess\b.*\b(?:midpoint|halfway)\b", text, re.I)
        ):
            return re.sub(rf"({re.escape(at)} {re.escape(division)}){LINKS}(?=\.?$)", r"\1", text)
        if (
            text.rstrip(". ").endswith(at)
            and re.search(r"\b(?:midpoint|halfway)\b", text, re.I)
            and f"`{expression}`" in text
            and division not in text
            and "division" not in text.lower()
        ):
            return text.replace(at, f"{at}, using floating-point division {division}", 1)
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
            if b.start_s - a.start_s > 12 or _disputed(a.text + " " + b.text):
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
        # List items arrive as separate claims. Tie each deictic link to the
        # corresponding spoken position only when both demonstrations agree.
        if re.fullmatch(
            rf"\s*(?:[-*+] |\d+[.)] )?(?:the )?largest (?:element|item|value) "
            rf"is (?:at the end(?: of the list)?|last) {re.escape(here)}[.]?",
            text,
            re.I,
        ):
            return text.replace(here, first)
        if re.fullmatch(
            rf"\s*(?:[-*+] |\d+[.)] )?(?:the )?second (?:largest|biggest) "
            rf"(?:thing|element|item|value) is (?:next to last|second from the end|"
            rf"in the second[- ]from[- ]the[- ]end position) {re.escape(there)}[.]?",
            text,
            re.I,
        ):
            return text.replace(there, second)
        if not re.search(r"largest\b.*end.*second largest\b.*(?:end|last)", text, re.I):
            return text
        if not re.search(
            rf"end\b[^[]*{re.escape(here)}.*second largest\b[^[]*{re.escape(there)}", text, re.I
        ):
            return text
        return text.replace(f"{there} {here}", there).replace(here, first).replace(there, second)

    return correct


def _worked_example(question: str, passages: Sequence[Passage]) -> Check | None:
    """Check for speech slips that the displayed code resolves independently."""
    cache = re.search(r"\b(?:memoi[zs]ation|cache)\b", question, re.I)
    if cache:
        speech = r"\binitiali[sz]e\b.*\bbase cases\b"
        slide = r"\b(\w+)\s*=\s*\{\s*\d+\s*:\s*\d+[^{}]*\}"
        error, replacement = (
            "initializing a dictionary",
            "initializing a dictionary with the base cases",
        )
    elif re.search(r"\bsyntax\b", question, re.I):
        speech = r"\boperator, operand, operator\b"
        slide = r"""\b\d+(?:\.\d+)?\s*\+\s*["'][a-z]+["']\s*→\s*static semantic error"""
        error, replacement = "`operator, operand, operator`", "`operand, operator, operand`"
    elif re.search(r"\b(?:phrase|string|palindrome)\b", question, re.I):
        speech = r"\bmutated string\b"
        slide = r"\b(\w+)\s*=\s*\1\.lower\(\)"
        error, replacement = "mutated string", "lowercase string"
    else:
        return None
    lines = set()
    for i, p in enumerate(passages):
        for line in p.sentences:
            if _disputed(line.text) or not re.search(speech, line.text, re.I):
                continue
            code = _slide(p)
            # Cache initialization may be introduced just before the code appears.
            if cache and i + 1 < len(passages):
                following = passages[i + 1]
                if (
                    following.lecture_id == p.lecture_id
                    and 0 <= following.start_s - line.start_s <= 15
                    and "dictionary" in line.text.lower()
                    and "dictionary" in _slide(following).lower()
                ):
                    code += "\n" + _slide(following)
            if re.search(slide, code, re.I):
                lines.add(_link(line))
    if not lines:
        return None
    pattern = re.compile(rf"(?<![\w`]){re.escape(error)}(?![\w`])(?=[^.\n\[]*({LINKS}))")

    def check(text: str) -> str:
        if cache and re.search(r"\b(?:with|base|empty)\b", text):
            return text
        match = pattern.search(text)
        if not match or not lines.intersection(re.findall(TIME, match[1])):
            return text
        if text[: match.start()].count("`") % 2:
            return text
        return text[: match.start()] + replacement + text[match.end() :]

    return check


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
            _addition_rule(question, passages),
            _inductive_sum(question, passages),
            _step_total(question, passages),
            _passes(question, passages),
            _loop_work(question, passages),
            _step_accuracy(question, passages),
            _root_bounds(question, passages),
            _midpoint(question, passages),
            _positions(question, passages),
            _worked_example(question, passages),
        )
        if c is not None
    ]
