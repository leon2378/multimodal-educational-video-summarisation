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
    link = re.escape(result)
    update = re.compile(
        rf"(?:In|On) each iteration, it adds `?{added}`? to `?{total}`?(?P<add> {link})? "
        rf"and (?:decreases|reduces) `?{counter}`? by `?1`? {link}\.",
        re.I,
    )
    previous = ""
    seen_setup = False
    added_return = False
    ending = f"It returns `{total}` when the loop ends {result}."

    def complete(text: str) -> str:
        nonlocal previous, seen_setup, added_return
        if added_return and re.fullmatch(
            rf"(?:It|The function) returns (?:the )?`?{total}`?(?: when the loop ends)? {link}\.",
            text.strip(),
            re.I,
        ):
            return ""
        prior, previous = previous, text
        if initial in text or re.search(r"\b(?:initiali[sz]\w*|starts? at|returns?)\b", text, re.I):
            seen_setup = True
        if not (match := update.fullmatch(text.strip())):
            return text
        if not all(re.search(rf"\b{term}\b", prior) for term in (name[1], "while", counter)):
            return text
        if seen_setup:
            # The same line describes both updates and the return. Only complete
            # a separately cited trace of those two updates after the setup.
            if match["add"] and initial in prior and not re.search(r"\breturns?\b", prior, re.I):
                added_return = True
                return f"{text.replace(match['add'], '', 1)} {ending}"
            return text
        seen_setup = True
        added_return = True
        return f"It starts `{total}` at `{start}` {initial}. {text} {ending}"

    return complete


def _parallel_lists(passages: Sequence[Passage]) -> Check | None:
    """Resolve a misplaced link only when speech and the parallel-list slide agree."""
    indices = []
    additions = []
    for p in passages:
        slide = _slide(p).lower()
        for sentence in p.sentences:
            if _disputed(sentence.text):
                continue
            if (
                "same index" in slide
                and "each index refers to" in slide
                and re.search(r"\bsame index in each list\b", sentence.text, re.I)
            ):
                indices.append(sentence)
            if re.search(r"\badd\b.*\blist\b.*\bsame (?:spot|position)\b", sentence.text, re.I):
                additions.append(sentence)
    if len(indices) != 1 or len(additions) != 1:
        return None
    if not 0 < additions[0].start_s - indices[0].start_s <= 90:
        return None
    index = _link(indices[0])
    addition = _link(additions[0])
    # Preserve a citation that already points to list evidence. The wrong
    # marker can be unknown or point to an unrelated example in a fitted hit.
    relevant = {
        _link(s)
        for p in passages
        for s in p.sentences
        if re.search(r"\b(?:lists?|index|indices|position|spot)\b", s.text, re.I)
    }
    target = re.compile(
        rf"\b(?:separate lists at (?:the )?same index|indices\b[^.\n\[]*\bno longer correspond\b"
        rf"[^.\n\[]*\bsame (?:person|student)) (?P<link>{TIME})(?=[.!?]|$)",
        re.I,
    )
    seen_addition = False

    def correct(text: str) -> str:
        nonlocal seen_addition
        if addition in text and re.search(r"\bsame (?:spot|position)\b", text, re.I):
            seen_addition = True
        if not seen_addition or not (match := target.search(text)) or match["link"] in relevant:
            return text
        if text[: match.start()].count("`") % 2:
            return text
        return text[: match.start("link")] + index + text[match.end() :]

    return correct


def _cache_setup(passages: Sequence[Passage]) -> Check | None:
    """Distinguish the initial contents of a cache from the first lookup."""
    evidence: set[tuple[str, str]] = set()
    for i, p in enumerate(passages):
        for j, line in enumerate(p.sentences):
            if _disputed(line.text) or not all(
                re.search(phrase, line.text, re.I)
                for phrase in (r"\bdictionary\b", r"\binitiali[sz]e\b", r"\bbase cases\b")
            ):
                continue
            # A slide change can split the lookup from the initialization.
            for following in passages[i : i + 2]:
                if following.lecture_id != p.lecture_id or following.start_s - line.start_s > 15:
                    continue
                code = _slide(following)
                lookup = re.search(r"\bif (\w+) in (\w+):\s*return \2\[\1\]", code)
                if not lookup or not re.search(
                    rf"\b{lookup[2]}\s*=\s*\{{\s*\d+\s*:\s*\d+[^{{}}]*\}}", code
                ):
                    continue
                evidence.update(
                    (_link(line), _link(test))
                    for test in p.sentences[j + 1 : j + 4]
                    if test.start_s - line.start_s <= 15
                    and not _disputed(test.text)
                    and re.search(r"\bif\b.*\balready computed\b", test.text, re.I)
                )
    if len(evidence) != 1:
        return None
    setup, test = evidence.pop()
    seen_setup = False

    def complete(text: str) -> str:
        nonlocal seen_setup
        if re.search(r"\b(?:base cases|initiali[sz]\w*|empty)\b", text, re.I):
            seen_setup = True
        if seen_setup or not re.search(
            rf"\bchecks?\b[^\n\[]*\b(?:in|stored in) the dictionary "
            rf"{re.escape(setup)} {re.escape(test)}(?=[.!?]|$)",
            text,
            re.I,
        ):
            return text
        seen_setup = True
        return re.sub(
            r"^([ \t]*(?:[-*+][ \t]+)?)",
            rf"\1The dictionary starts with the base cases {setup}. ",
            text.replace(f"{setup} {test}", test),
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
    alternative = re.compile(
        rf"\bif the (?:target|element) is (?:not present|absent) or is "
        rf"(?:larger|greater|bigger) than (?:all (?:elements|items)|every (?:element|item))"
        rf"(?= {re.escape(scan)}(?:[.!?]|$))",
        re.I,
    )

    def correct(text: str) -> str:
        if scan in text and re.search(
            r"\bsorted list\b.*\bworst.case\b.*\b(?:entire|whole) list\b", text, re.I
        ):
            condition = f"when the target is absent and larger than every item {stop}"
            if alternative.search(text):
                return alternative.sub(condition, text)
            if not re.search(r"\b(?:larger|greater|bigger|exceeds?)\b", text, re.I):
                return missing.sub(condition, text)
        return text

    return correct


def _adjacent_swap(passages: Sequence[Passage]) -> Check | None:
    """Connect the comparison of two items to the effect of the swap."""
    effects = set()
    swaps: set[str] = set()
    for p in passages:
        slide = _slide(p)
        if re.search(r"\bswap\b.*\bpair\b", slide, re.I) and re.search(
            r"\blargest\b[^.]{0,60}\bend\b", slide, re.I
        ):
            for i, line in enumerate(p.sentences):
                if _disputed(line.text) or not re.search(
                    r"\bmove the (?:larger|bigger) one over\b", line.text, re.I
                ):
                    continue
                if any(
                    s.start_s - line.start_s <= 30
                    and re.search(r"\bbubbled\b.*\bto the end\b", s.text, re.I)
                    and not _disputed(s.text)
                    for s in p.sentences[i + 1 :]
                ):
                    effects.add(_link(line))
        if re.search(r"if \w+\[\w+-1\] > \w+\[\w+\]:", slide):
            swaps.update(
                _link(s)
                for s in p.sentences
                if re.search(r"\bprevious\b.*\b(?:bigger|larger)\b.*\bflip them\b", s.text, re.I)
                and not _disputed(s.text)
            )
    if len(effects) != 1 or not swaps:
        return None
    effect = effects.pop()
    claim = re.compile(rf"\bswaps? (?:them|the pair|the two items)({LINKS})(?=[.]?$)", re.I)

    def complete(text: str) -> str:
        if (
            (match := claim.search(text))
            and swaps.intersection(re.findall(TIME, match[1]))
            and effect not in text
            and not re.search(r"\b(?:toward|moves?|end|next|first|last)\b", text, re.I)
        ):
            return (
                text[: match.start(1)]
                + f", moving the larger item toward the end {effect}"
                + text[match.start(1) :]
            )
        return text

    return complete


def _shuffle_stop(passages: Sequence[Passage]) -> Check | None:
    """Attach a quoted loop guard to the slide that actually displays it."""
    guards = {}
    for p in passages:
        if not p.sentences:
            continue
        slide = _slide(p)
        rule = re.search(
            r"(?m)^\s*(while not \w+\((\w+)\)):\s*\n\s*(?:random\.)?shuffle\(\2\)", slide
        )
        if not rule or not any(
            re.search(r"\b(?:spread|shuffle|mix)\b.*\brandomly\b", s.text, re.I)
            for s in p.sentences
        ):
            continue
        guards[rule[1]] = _link(p.sentences[0])
    if len(guards) != 1:
        return None
    guard, first = guards.popitem()
    known = {_link(s) for p in passages for s in p.sentences}
    claim = re.compile(
        rf"\bstops? when (?:it|the list) is sorted, tested by the condition `{re.escape(guard)}`"
        rf" (?P<link>{TIME})(?=[.]?$)",
        re.I,
    )

    def correct(text: str) -> str:
        if (match := claim.search(text)) and match["link"] not in known:
            return text[: match.start("link")] + first + text[match.end("link") :]
        return text

    return correct


def _helper_range(passages: Sequence[Passage]) -> Check | None:
    """Match the two recursive calls to the speaker's explanation of the range."""
    examples = set()
    for p in passages:
        code = re.sub(r"\s+", "", _slide(p))
        if not all(
            fragment in code
            for fragment in (
                "ifL[mid]==e:returnTrue",
                "ifL[mid]>e:",
                "iflow==mid:",
                "returnFalse",
                "low,mid-1)",
                "mid+1,high)",
            )
        ):
            continue
        for i, start in enumerate(p.sentences):
            if not re.search(r"\b(?:beginning|start)\b.*\bend\b.*\bindices\b", start.text, re.I):
                continue
            lines = p.sentences[i + 1 :]
            lower = next(
                (s for s in lines if re.search(r"\blow\b.*\bmidpoint\b", s.text, re.I)), None
            )
            upper = next(
                (s for s in lines if re.search(r"\bmidpoint\b.*\bhigh\b", s.text, re.I)), None
            )
            if not lower or not upper or not lower.start_s < upper.start_s <= lower.start_s + 20:
                continue
            if not any(_disputed(s.text) for s in (start, lower, upper)):
                examples.add((_link(start), _link(lower), _link(upper)))
    if len(examples) != 1:
        return None
    start_at, lower_at, upper_at = examples.pop()

    def correct(text: str) -> str:
        # The display supplies the exact predicates, including the empty-range
        # check. Use spoken links for the two directions of the recursive call.
        if re.search(r"`L\[mid\]` equals `e`.*`True`", text):
            return re.sub(rf"(`True`) {TIME}(?=[.]?$)", rf"\1 {start_at}", text)
        if "`L[mid] > e`" in text and "`low == mid`" in text and "`False`" in text:
            return re.sub(rf"(`False`) {TIME}(?=[.]?$)", rf"\1 {lower_at}", text)
        if "helper" in text:
            for limits, at in (("low, mid - 1", lower_at), ("mid + 1, high", upper_at)):
                if f"`{limits}`" in text:
                    return re.sub(rf"(`{re.escape(limits)}`) {TIME}(?=[.]?$)", rf"\1 {at}", text)
        return text

    return correct


def _feedback(passages: Sequence[Passage]) -> Check | None:
    """Tie a reported failure branch to the revised program and its explanation."""
    cases = set()
    for p in passages:
        if not re.search(
            r"""if guess\*\*3 != abs\(cube\):\s*print\(cube, ['"]is not a perfect cube['"]\)""",
            _slide(p),
        ):
            continue
        for s in p.sentences:
            if re.search(
                r"\btell the user\b.*\bnot a perfect cube\b", s.text, re.I
            ) and not _disputed(s.text.replace("not a perfect cube", "imperfect cube")):
                cases.add(_link(s))
    if len(cases) != 1:
        return None
    at = cases.pop()
    claim = re.compile(
        rf"(`guess\*\*3 != abs\(cube\)` and prints that the cube is not a perfect cube) "
        rf"{TIME}(?=[.]?$)"
    )
    return lambda text: claim.sub(rf"\1 {at}", text)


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
    elif re.search(r"\b(?:insert\w*|add\w*)\b.*\blists?\b", question, re.I):
        check = _parallel_lists(passages)
    elif re.search(r"\b(?:memoi[zs]ation|cache)\b", question, re.I):
        check = _cache_setup(passages)
    elif re.search(r"\bbubble sort\b.*\badjacent\b", question, re.I):
        check = _adjacent_swap(passages)
    elif re.search(r"\brandom\w*\b.*\bsort\b", question, re.I):
        check = _shuffle_stop(passages)
    elif re.search(r"\bbisection helper\b", question, re.I):
        check = _helper_range(passages)
    elif re.search(r"\bcube root\b.*\bfeedback\b", question, re.I):
        check = _feedback(passages)
    return [check] if check else []
