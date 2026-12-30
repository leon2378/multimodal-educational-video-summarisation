"""Check that small, cited walkthroughs include their source's essential steps."""

import re
from collections.abc import Sequence

from lecture_core.qa import Passage
from lecture_llm.qa_claims import LINKS, TIME, Check, _disputed, _link, _slide


def _accumulator(question: str, passages: Sequence[Passage]) -> Check | None:
    """Require the same named loop, an explicit initial value and a spoken return."""
    name = re.search(r"^how does ([a-z]\w*)\b", question, re.I)
    if not name:
        return None
    # The function can be shown again in a later comparison with another version.
    bodies = {}
    for p in passages:
        slide = _slide(p)
        if match := re.search(rf"(?m)^\s*def {name[1]}\s*\([^\n]+\n", slide):
            bodies[slide] = re.split(r"(?m)^\s*def ", slide[match.end() :], maxsplit=1)[0]
    if not bodies:
        return None
    loop = re.compile(
        r"(?m)"
        r"^\s*(\w+) *= *(\d{1,6}) *$\n(?:[^\n]*\n){0,4}?"
        r"^\s*while (\w+) *> *0 *: *$\n"
        r"\s*\1 *\+= *(\w+) *\n\s*\3 *-= *1 *\n\s*return \1\b"
    )
    rules = {match.groups() for body in bodies.values() if (match := loop.search(body))}
    if len(rules) != 1:
        return None
    total, start, counter, added = rules.pop()
    if any(re.findall(rf"(?m)^\s*{total} *= *(.+)$", body) != [start] for body in bodies.values()):
        return None
    starts = set()
    returns = set()
    for p in passages:
        if _slide(p) not in bodies:
            continue
        for s in p.sentences:
            # A tentative variable name is harmless when the code confirms it.
            if _disputed(s.text.lower().replace("might call it", "call it")):
                continue
            if re.search(rf"\b{total}(?:, which)? starts at {start}\b(?![.,]\d)", s.text, re.I):
                starts.add(_link(s))
            if re.search(rf"\breturn (?:the )?{total}\b", s.text, re.I) and re.search(
                rf"\badd {added} to {total}\b.*\b{counter} by 1\b", s.text, re.I
            ):
                returns.add(_link(s))
    if len(starts) != 1 or len(returns) != 1:
        return None
    initial, result = starts.pop(), returns.pop()
    # Match the short form of a trace. Keep any other explanation or code intact.
    update = re.compile(
        rf"In each iteration, it adds `?{added}`? to `?{total}`? "
        rf"and decreases `?{counter}`? by 1 {re.escape(result)}\.",
        re.I,
    )
    previous = ""
    seen_setup = False

    def complete(text: str) -> str:
        nonlocal previous, seen_setup
        prior, previous = previous, text
        if initial in text or re.search(r"\b(?:initiali[sz]\w*|starts? at|returns?)\b", text, re.I):
            seen_setup = True
        if seen_setup or not update.fullmatch(text.strip()):
            return text
        if not all(re.search(rf"\b{term}\b", prior) for term in (name[1], "while", counter)):
            return text
        seen_setup = True
        return (
            f"It starts `{total}` at `{start}` {initial}. "
            f"{text} It returns `{total}` when the loop ends {result}."
        )

    return complete


def _stack(passages: Sequence[Passage]) -> Check | None:
    """The middle call moves a one-item stack. Its count is not a disk measurement."""
    levels = r"\b(\w+)\(n\s*-\s*1,[^\n]+\n\s*\1\(1,[^\n]+\n\s*\1\(n\s*-\s*1,"
    sources = {
        _link(s)
        for p in passages
        if re.search(levels, _slide(p), re.I)
        for s in p.sentences
        if re.search(r"\b(?:tower|stack) (?:of )?size (?:one|1)\b", s.text, re.I)
        and not _disputed(s.text)
    }
    if not sources:
        return None
    phrase = re.compile(rf"(?<!`)\bbottom (?:single )?disk of size 1\b(?!`)(?=[^.\n\[]*({LINKS}))")

    def correct(text: str) -> str:
        match = phrase.search(text)
        if not match or text[: match.start()].count("`") % 2:
            return text
        if not sources.intersection(re.findall(TIME, match[1])):
            return text
        return text[: match.start()] + "single remaining bottom disk" + text[match.end() :]

    return correct


def _examples(passages: Sequence[Passage]) -> dict[str, str]:
    """Match an expression or a pair of loops verbatim to the displayed example."""
    lines: dict[str, set[str]] = {}
    for p in passages:
        slide = _slide(p)
        if "law of multiplication" not in slide.lower():
            continue
        formulas = re.findall(r"(?m)^\s*(?:- )?(O\(.+?\) is O\(.+\))\s*$", slide)
        code = re.findall(r"(?m)^\s*(for \w+ in range\(n\):|print\([^)]+\))\s*$", slide)
        for i, s in enumerate(p.sentences):
            if _disputed(s.text):
                continue
            if "law of multiplication" in s.text.lower():
                for expression in formulas:
                    lines.setdefault(re.sub(r"\s+", "", expression), set()).add(_link(s))
            if len(code) != 3 or i + 1 >= len(p.sentences):
                continue
            inner = p.sentences[i + 1]
            if _disputed(inner.text) or inner.start_s - s.start_s > 12:
                continue
            outer_var, inner_var = code[0].split()[1], code[1].split()[1]
            if (
                code[2].startswith("print(")
                and re.search(rf"\bfor {outer_var} from 0 up to n\b", s.text, re.I)
                and re.search(rf"\bfor {inner_var} from 0 up to n\b", inner.text, re.I)
            ):
                example = f"{code[0]} nested with {code[1]} {code[2]}"
                lines.setdefault(re.sub(r"\s+", "", example), set()).add(
                    f"{_link(s)} {_link(inner)}"
                )
    return {key: links.pop() for key, links in lines.items() if len(links) == 1}


def _nested(passages: Sequence[Passage]) -> Check | None:
    """Use the worked example's counts and result instead of the rule's introduction."""
    evidence = set()
    general = set()
    for p in passages:
        if len(re.findall(r"(?m)^\s*for \w+ in range\(n\):", _slide(p))) != 2:
            continue
        for i, outer in enumerate(p.sentences):
            if _disputed(outer.text):
                continue
            if re.search(r"\bnested (?:statements|loops)\b", outer.text, re.I):
                general.add(_link(outer))
            if not re.search(r"\bouter\b.*\bn times\b", outer.text, re.I):
                continue
            following = p.sentences[i + 1 : i + 4]
            if not following or following[-1].start_s - outer.start_s > 16:
                continue
            inner = following[0]
            if _disputed(inner.text) or not re.search(
                r"\bfor each\b.*\border n\b", inner.text, re.I
            ):
                continue
            for result in following[1:]:
                if not _disputed(result.text) and re.search(
                    r"\bn times n\b.*\bn squared\b", result.text, re.I
                ):
                    evidence.add((_link(outer), _link(inner), _link(result)))
    if len(evidence) != 1:
        return None
    outer_at, inner_at, result_at = evidence.pop()
    examples = _examples(passages)
    slide_label = re.compile(
        rf"^\s*[-*] (?:Formula|Worked example): (.+) ({TIME} \(or slide \d{{1,3}}\))\.?$",
        re.I,
    )
    formula = r"\$O\(n\) *\* *O\(n\) *= *(?:O\(n\*n\) *= *)?O\(n\^2\)\$"
    expression = re.compile(rf"{formula} ({TIME})(?=\.|$)")
    comparison = re.compile(
        rf"({re.escape(outer_at)} and the inner loop goes \$n\$ times [^[]+)"
        rf"(?P<stray>{TIME} \(or slide \d{{1,3}}\))"
        rf"(, resulting in {formula}) (?P=stray)",
        re.I,
    )

    def correct(text: str) -> str:
        if match := slide_label.fullmatch(text):
            key = re.sub(r"[\s$`]", "", match[1])
            if key in examples:
                return text.replace(match[2], examples[key])
        if not re.search(r"\bouter loop\b.*\binner loop\b", text, re.I):
            return text
        if match := comparison.search(text):
            return text.replace(match["stray"], inner_at, 1).replace(match["stray"], result_at, 1)
        if (found := expression.search(text)) and found[1] in general:
            return (
                text[: found.start(1)] + f"{outer_at} {inner_at} {result_at}" + text[found.end() :]
            )
        return text

    return correct


def _search(passages: Sequence[Passage]) -> Check | None:
    """For an ordered list, a missing target can still trigger an early exit."""
    evidence = set()
    for p in passages:
        if not re.search(r"if \w+\[\w+\] *> *\w+ *:\s*return False\b", _slide(p)):
            continue
        for i, line in enumerate(p.sentences):
            if _disputed(line.text) or not re.search(
                r"\b(?:bigger|greater|larger) than\b", line.text, re.I
            ):
                continue
            for j, first in enumerate(p.sentences[i + 1 :], i + 1):
                if first.start_s - line.start_s > 24:
                    break
                if not re.search(r"\bworst.case\b", first.text, re.I):
                    continue
                phrase = first.text
                if j + 1 < len(p.sentences) and p.sentences[j + 1].start_s - first.start_s <= 12:
                    phrase += " " + p.sentences[j + 1].text
                if not _disputed(phrase) and re.search(r"\b(?:entire|whole) list\b", phrase, re.I):
                    evidence.add((_link(line), _link(first)))
    if len(evidence) != 1:
        return None
    stop, scan = evidence.pop()
    missing = re.compile(
        r"\bbecause the (?:element|target) is (?:absent|not there)(?= \[\d+:\d\d)", re.I
    )

    def correct(text: str) -> str:
        if (
            scan in text
            and re.search(r"\bsorted list\b.*\bworst.case\b.*\b(?:entire|whole) list\b", text, re.I)
            and not re.search(r"\b(?:larger|greater|bigger|exceeds?)\b", text, re.I)
        ):
            return missing.sub(f"when the target is absent and larger than every item {stop}", text)
        return text

    return correct


def completeness_checks(question: str, passages: Sequence[Passage]) -> list[Check]:
    """Each check applies only to one cited example in the fitted lecture."""
    check = None
    if re.search(r"\b(?:tower|stack) of\b", question, re.I):
        check = _stack(passages)
    elif re.search(
        r"\b(?:nested loops?|loop inside another loop|law of multiplication)\b", question, re.I
    ):
        check = _nested(passages)
    elif re.search(r"\bsorted list\b", question, re.I) and re.search(
        r"\blinear search\b", question, re.I
    ):
        check = _search(passages)
    elif re.search(r"\b(?:addition|accumulat\w*|sums?)\b", question, re.I):
        check = _accumulator(question, passages)
    return [check] if check else []
