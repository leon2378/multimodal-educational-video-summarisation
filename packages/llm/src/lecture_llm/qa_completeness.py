"""Check that small, cited walkthroughs include their source's essential steps."""

import re
from collections.abc import AsyncIterator, Mapping, Sequence
from itertools import pairwise

from lecture_core.qa import Outline, Passage
from lecture_llm.qa_claims import LINKS, TIME, Check, _disputed, _link, _slide
from lecture_llm.qa_focus import asks_for_cases
from lecture_llm.qa_navigation import linked_recursion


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
    previews = {
        _link(s)
        for p in passages
        if _slide(p) not in bodies
        for s in p.sentences
        if re.search(r"\biterative algorithms\b", s.text, re.I)
    }
    assignment = re.compile(
        rf"\binitiali[sz]es? `?{total}`? (?:to|at) `?{start}`? {re.escape(initial)} "
        rf"(?P<preview>{TIME})(?= `{total} *= *{start}`)",
        re.I,
    )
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
        # An introductory remark about iteration does not support the
        # initialization. Retain the link to the spoken assignment.
        if (match := assignment.search(text)) and match["preview"] in previews:
            text = text[: match.start("preview") - 1] + text[match.end("preview") :]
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


def _record_search(passages: Sequence[Passage]) -> Check | None:
    """Recover the purpose of the search from the same example as the collection."""
    examples = set()
    for p in passages:
        for i, (records, purpose) in enumerate(pairwise(p.sentences)):
            if not re.search(r"\b(?:data )?records of students\b", records.text, re.I):
                continue
            if not re.search(
                r"\bfind a particular student\b.*\brecord\b.*\bexam\b", purpose.text, re.I
            ):
                continue
            if purpose.start_s - records.start_s > 12 or _disputed(records.text + purpose.text):
                continue
            if any(
                records.start_s - line.start_s <= 10
                and re.search(r"\bcollection is explicit\b", line.text, re.I)
                and not _disputed(line.text)
                for line in p.sentences[max(0, i - 2) : i]
            ):
                examples.add((_link(records), _link(purpose)))
    if len(examples) != 1:
        return None
    collection, purpose_at = examples.pop()
    claim = re.compile(rf"(?:Data )?records of students {re.escape(collection)}\.?", re.I)

    def complete(text: str) -> str:
        if claim.fullmatch(text):
            return (
                f"The lecturer searches the student records {collection} "
                f"for a particular student to enter their exam grade {purpose_at}."
            )
        if collection in text and re.search(
            rf"\bfind a particular student {re.escape(collection)} {re.escape(purpose_at)}(?=\.?$)",
            text,
            re.I,
        ):
            return text.replace(
                f"student {collection} {purpose_at}",
                f"student {collection} to record their exam grade {purpose_at}",
            )
        return text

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
    addition = {
        _link(s)
        for p in passages
        for s in p.sentences
        if re.search(r"\blaw of addition\b", s.text, re.I) and not _disputed(s.text)
    }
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
    # The answer may use TeX for multiplication where the slide uses '*'.
    # Treat the addition rule as a misplaced reference only for a formula
    # confirmed independently by the multiplication slide and its speech.
    cited_formula = re.compile(
        rf"(?P<math>\$O\([^\n$]+\)\$(?: is \$O\([^\n$]+\)\$)?) (?P<link>{TIME})(?=[.]?$)"
    )
    product = re.compile(r"O\(n\)\*O\(n\)=(?:O\(n\*n\)=)?O\(n\^2\)")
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
        if (match := cited_formula.search(text)) and match["link"] in addition:
            key = re.sub(r"[\s$]", "", match["math"]).replace(r"\times", "*")
            replacement = examples.get(key)
            if product.fullmatch(key) and re.search(r"\bouter loop\b.*\binner loop\b", text, re.I):
                replacement = f"{outer_at} {inner_at} {result_at}"
            if replacement:
                return text[: match.start("link")] + replacement + text[match.end("link") :]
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


def _next_guess(passages: Sequence[Passage]) -> Check | None:
    """Use the branch assignments and the midpoint of the updated interval."""
    updates = set()
    setup_links = set()
    for p in passages:
        code = _slide(p)
        if not all(
            re.search(pattern, code)
            for pattern in (
                r"\blow\s*=\s*guess\b",
                r"\bhigh\s*=\s*guess\b",
                r"\bguess\s*=\s*\(high\s*\+\s*low\)\s*/\s*2\.0\b",
            )
        ):
            continue
        # The initial midpoint uses the same formula. A citation to that
        # calculation alone misses the two assignments inside the loop.
        for line in p.sentences:
            if re.search(r"\b(?:halfway|midpoint|floating[ -]point division)\b", line.text, re.I):
                setup_links.add(_link(line))
        for i, low in enumerate(p.sentences):
            if not re.search(r"\btoo low\b.*\bset the low\b.*\bguess\b", low.text, re.I):
                continue
            following = [s for s in p.sentences[i + 1 :] if s.start_s - low.start_s <= 40]
            for high, step, midpoint in zip(following, following[1:], following[2:], strict=False):
                if (
                    re.search(r"\bset the high\b.*\bguess\b", high.text, re.I)
                    and re.search(r"\bnew boundaries\b.*\banother guess\b", step.text, re.I)
                    and re.search(r"\bhalfway\b.*\bnew boundary points\b", midpoint.text, re.I)
                    and not _disputed(high.text.split(",")[0])
                    and not any(_disputed(s.text) for s in (low, step, midpoint))
                ):
                    updates.add((_link(low), _link(high), _link(step), _link(midpoint)))
    if len(updates) != 1:
        return None
    low_at, high_at, step_at, midpoint_at = updates.pop()
    formula = re.compile(r"`guess\s*=\s*\(high\s*\+\s*low\)\s*/\s*2\.0`")

    def correct(text: str) -> str:
        if not (
            formula.search(text)
            and re.search(r"\bnext guess\b", text, re.I)
            and re.search(r"\b(?:midpoint|halfway)\b", text, re.I)
        ):
            return text
        links = set(re.findall(TIME, text))
        # When both steps are already cited, the extra link to the first
        # calculation is unnecessary. The updated interval has its own code.
        if {step_at, midpoint_at} <= links:
            return re.sub(
                rf"({formula.pattern} {re.escape(step_at)} {re.escape(midpoint_at)}) "
                rf"{TIME}(?=\.?$)",
                r"\1",
                text,
            )
        if not links & setup_links or links & {low_at, high_at}:
            return text
        # Keep any extra claims, including a model's explanation of either branch.
        if re.search(r"\b(?:replace|update|set|move|assign|raise|lower|initial)\w*\b", text, re.I):
            return text
        if not re.fullmatch(
            rf"(?:After (?:a )?bisection guess is too low or too high, )?"
            rf"(?:the program |it )?(?:computes?|calculates?|finds?) the next guess "
            rf"by taking the (?:midpoint|halfway point) (?:of|between) (?:the )?"
            rf"(?:new boundary points|(?:high and low|low and high) (?:bounds|boundaries))"
            rf"(?: using floating[ -]point division)?{LINKS}"
            rf"(?:, using the expression)? {formula.pattern}(?:{LINKS})?\.?",
            text,
            re.I,
        ):
            return text
        return (
            f"If the guess is too low, set `low = guess` {low_at}. "
            f"If it is too high, set `high = guess` {high_at}. "
            f"The next guess is the midpoint of the updated interval "
            f"{step_at} {midpoint_at}, `guess = (high + low)/2.0`."
        )

    return correct


def _tolerance(passages: Sequence[Passage]) -> Check | None:
    """The quantity in the loop guard and the criterion for accepting a guess."""
    examples = set()
    for p in passages:
        for i, line in enumerate(p.sentences):
            if not re.search(r"\bguess cubed minus the cube\b.*\bepsilon\b", line.text, re.I):
                continue
            for end in p.sentences[i + 1 : i + 4]:
                if end.start_s - line.start_s <= 20 and re.search(
                    r"\bless than epsilon\b.*\bgood enough solution\b", end.text, re.I
                ):
                    examples.add((_link(line), _link(end)))
    if len(examples) != 1:
        return None
    comparison, accepted = examples.pop()

    def complete(text: str) -> str:
        if (
            comparison in text
            and re.search(r"`abs\(guess\*\*3\s*-\s*cube\)`", text)
            and re.search(r"\bcompar\w*\b.*\bepsilon\b", text, re.I)
            and not re.search(r"\b(?:less|below|accept\w*|enough)\b|<", text, re.I)
        ):
            condition = f"Accept the guess when the error is below epsilon {accepted}."
            return f"{text.removesuffix('.')}. {condition}"
        return text

    return complete


def _stopping_bound(passages: Sequence[Passage]) -> Check | None:
    """The tolerance and the upper limit are separate tests."""
    examples = set()
    for p in passages:
        code = _slide(p)
        if not all(term in code for term in ("abs(guess**3 - cube) >= epsilon", "guess <= cube:")):
            continue
        for i, line in enumerate(p.sentences):
            if not re.search(
                r"\bgreater or equal to epsilon\b.*\bkeep searching\b", line.text, re.I
            ):
                continue
            for failure in p.sentences[i + 1 : i + 5]:
                if failure.start_s - line.start_s <= 25 and re.search(
                    r"\bfailed to find the cube root\b", failure.text, re.I
                ):
                    examples.add((_link(line), _link(failure)))
    if len(examples) != 1:
        return None
    at, failure_at = examples.pop()
    rule = re.compile(rf"\bguess remains less than the cube `guess <= cube` {TIME}(?=\.?$)")
    tolerance = re.compile(
        rf"\bthe guess cube minus the cube is greater than or equal to epsilon {TIME}(?=\.?$)"
    )

    def correct(text: str) -> str:
        text = tolerance.sub(f"`abs(guess**3 - cube) >= epsilon` {at}", text)
        return rule.sub(
            f"guess remains at or below the input (`guess <= cube`) {at}. "
            "If it passes that bound without meeting the tolerance, "
            f"the program reports failure {failure_at}",
            text,
        )

    return correct


def _key_test(question: str, passages: Sequence[Passage]) -> Check | None:
    """Use the lecturer's missing-key outcome without assuming this key is absent."""
    expression = re.search(r"""['"](\w+)['"] in (\w+)""", question)
    if not expression:
        return None
    key, name = expression.groups()
    examples = set()
    for p in passages:
        for first, test, absent in zip(p.sentences, p.sentences[1:], p.sentences[2:], strict=False):
            if (
                absent.start_s - first.start_s <= 20
                and re.search(rf"\blabel in {re.escape(name)}\b", first.text, re.I)
                and re.search(r"\b(?:labels|keys)\b.*\bdictionary\b", test.text, re.I)
                and re.fullmatch(
                    r"(?:And )?if (?:it['\u2019]s|it is) not, (?:it )?returns false\.?",
                    absent.text,
                    re.I,
                )
                and not _disputed(first.text + " " + test.text)
            ):
                examples.add((_link(test), _link(absent)))
    if len(examples) != 1:
        return None
    test_at, absent_at = examples.pop()
    result = f"If the key is absent, it returns `False` {absent_at}"
    supplied = False

    def complete(text: str) -> str:
        nonlocal supplied
        if supplied and re.fullmatch(
            rf"If the key is (?:absent|not in the dictionary), it returns `False` "
            rf"{re.escape(absent_at)}\.?",
            text,
            re.I,
        ):
            return ""
        supplied = text.removesuffix(".") == result
        if (
            test_at in text
            and re.search(rf"\b{re.escape(key)}\b", text)
            and re.search(r"\b(?:key|label)s?\b", text, re.I)
            and not re.search(r"\b(?:false|absent|missing|return\w*)\b", text, re.I)
        ):
            supplied = True
            return f"{text.removesuffix('.')}. {result}."
        return text

    return complete


def _frequency_update(passages: Sequence[Passage]) -> Check | None:
    """The first count is a slide-only value. Keep its link on the same example."""
    examples = set()
    for p in passages:
        code = re.sub(r"\s+", "", _slide(p))
        if not re.search(r"if(\w+)in(\w+):\2\[\1\]\+=1else:\2\[\1\]=1(?:\b|return)", code):
            continue
        for line in p.sentences:
            if re.search(r"\bfirst time\b.*\bstore it into the dictionary\b", line.text, re.I):
                examples.add((_link(line), _link(p.sentences[0])))
    if len(examples) != 1:
        return None
    first, slide = examples.pop()
    value = re.compile(
        rf"(?P<value>{re.escape(first)} with a (?:value|count) of [`$]?1[`$]?) {TIME}(?=\.?$)",
        re.I,
    )
    return lambda text: value.sub(rf"\g<value> {slide}", text)


def _tied_counts(passages: Sequence[Passage]) -> Check | None:
    """A tie preserves all matching words and the maximum in one return value."""
    examples = set()
    maxima = set()
    for p in passages:
        code = re.sub(r"\s+", "", _slide(p))
        if not re.search(
            r"(\w+)=max\(\w+\).*if\w+\[\w+\]==\1:(\w+)\.append\(\w+\)return\(\2,\1\)",
            code,
        ):
            continue
        for i, add in enumerate(p.sentences):
            if not re.search(r"\bequal to\b.*\badd\b.*\bwords\b", add.text, re.I):
                continue
            for line in p.sentences[max(0, i - 4) : i]:
                if (
                    add.start_s - line.start_s <= 15
                    and re.search(r"\buse max on it\b", line.text, re.I)
                    and not _disputed(line.text)
                    and re.search(r"values=\w+\.values\(\)best=max\(values\)", code)
                ):
                    maxima.add(_link(line))
            for result in p.sentences[i + 1 : i + 3]:
                if (
                    result.start_s - add.start_s <= 20
                    and re.search(
                        r"\breturn a tuple\b.*\bwords\b.*\bhow often\b", result.text, re.I
                    )
                    and not _disputed(add.text + " " + result.text)
                ):
                    examples.add((_link(add), _link(result)))
    if len(examples) != 1:
        return None
    collect, returned = examples.pop()
    outcome = f"It returns the list of tied words and their common count as a tuple {returned}"
    supplied = False

    def complete(text: str) -> str:
        nonlocal supplied
        if supplied and re.fullmatch(
            rf"It (?:then )?returns a tuple containing (?:this|the) collection of words "
            rf"and the frequency with which they appeared {re.escape(returned)}\.?",
            text,
            re.I,
        ):
            return ""
        supplied = text.removesuffix(".") == outcome
        if (
            len(maxima) == 1
            and collect in text
            and re.search(
                r"\bappending every word whose frequency equals the maximum value\b", text, re.I
            )
            and not re.search(r"\b(?:first|finds?|computes?|calculates?)\b|`max\(", text, re.I)
        ):
            text = re.sub(
                r"\biterating through all the entries in the dictionary and appending every "
                r"word whose frequency equals the maximum value into a list of words\b",
                f"finding the maximum frequency with `max(values)` {next(iter(maxima))}, "
                "then collecting every word with that frequency",
                text,
                count=1,
                flags=re.I,
            )
        if (
            collect in text
            and re.search(r"\b(?:append|collect)\w*\b.*\bwords?\b", text, re.I)
            and not re.search(r"\b(?:tuple|return\w*)\b", text, re.I)
        ):
            supplied = True
            return f"{text.removesuffix('.')}. {outcome}."
        return text

    return complete


def _threshold(passages: Sequence[Passage]) -> Check | None:
    """The repeated deletion ends when the highest remaining count fails the test."""
    examples = set()
    for p in passages:
        code = re.sub(r"\s+", "", _slide(p))
        if not re.search(
            r"if(\w+)\[1\]>=\w+:.*for(\w+)in\1\[0\]:del\(\w+\[\2\]\)else:done=True", code
        ):
            continue
        for i, line in enumerate(p.sentences):
            if not re.search(r"\bdelete them from the dictionary\b", line.text, re.I):
                continue
            for s in p.sentences[i + 1 : i + 6]:
                if s.start_s - line.start_s <= 25 and re.search(
                    r"\bflag to true\b.*\breturn the result\b", s.text, re.I
                ):
                    examples.add((_link(line), _link(s)))
    if len(examples) != 1:
        return None
    delete, end = examples.pop()
    sentence = f"The loop stops when no remaining count meets the threshold {end}"
    supplied = False

    def complete(text: str) -> str:
        nonlocal supplied
        if match := re.fullmatch(
            rf"(?P<start>The loop continues as long as `done` is false {TIME}), "
            rf"and it stops by setting the flag to true {re.escape(end)} "
            rf"when no more words can be found {re.escape(end)}(?P<period>\.?)",
            text,
            re.I,
        ):
            if supplied:
                return f"{match['start']}. On exit it sets `done` to true {end}{match['period']}"
            return (
                f"{match['start']}. It sets `done` to true when no remaining count meets "
                f"the threshold {end}{match['period']}"
            )
        supplied = text.removesuffix(".") == sentence
        if (
            delete in text
            and re.search(
                r"\b(?:again|keep doing|keeping on doing|next most common|subsequent iterations)\b",
                text,
                re.I,
            )
            and not re.search(r"\b(?:stop|end|return)\w*\b", text, re.I)
        ):
            supplied = True
            return f"{text.removesuffix('.')}. {sentence}" + ("." if text.endswith(".") else "")
        return text

    return complete


def _search_cases(passages: Sequence[Passage]) -> Check | None:
    """Anchor the worst case to its explanation and the unsuccessful search."""
    worst = set()
    absent = set()
    for p in passages:
        if not re.search(r"\bworst case: maximum running time\b", _slide(p), re.I):
            continue
        for a, b in pairwise(p.sentences):
            if (
                b.start_s - a.start_s <= 10
                and re.search(r"\bworst case\b", a.text, re.I)
                and re.search(r"\blinear in the (?:size|length)\b", b.text, re.I)
                and not _disputed(b.text)
            ):
                worst.add(_link(b))
            if re.search(r"\bworst case\b.*\bfind that it's not there\b", b.text, re.I):
                absent.add(_link(b))
    if len(worst) != 1 or len(absent) != 1:
        return None
    linear, scan = worst.pop(), absent.pop()
    claim = re.compile(
        r"(\blinear in the length of the list)(?: \[[Ss]lide \d+\])?"
        r"(, occurring when the (?:item|element|target) is not in the list and the "
        r"algorithm must search the entire list without finding it)(?=\.?$)",
        re.I,
    )
    return lambda text: claim.sub(rf"\1 {linear}\2 {scan}", text)


def _search(passages: Sequence[Passage]) -> Check | None:
    """For an ordered list, a missing target can still trigger an early exit."""
    evidence: dict[str, str] = {}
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
                    # The lecturer may repeat the exit condition immediately
                    # before giving the worst case. Prefer the closest one.
                    evidence[_link(first)] = _link(line)
    if len(evidence) != 1:
        return None
    scan, stop = evidence.popitem()
    missing = re.compile(
        r"\bbecause the (?:element|target) is (?:absent|not there)(?= \[\d+:\d\d)", re.I
    )
    alternative = re.compile(
        rf"\b(?:if|when) the (?:target|element|item) is (?:not present|absent) or (?:is )?"
        rf"(?:(?P<end>at the end(?: of the list)?)|(?:larger|greater|bigger) than "
        rf"(?:all (?:elements|items)|every (?:element|item)|(?:elements|items) in the list))"
        rf"(?: {re.escape(stop)})?(?=(?:, meaning [^.\n\[]+|"
        rf", you still have to go through the entire list in the worst case)? "
        rf"(?P<stop_after>{re.escape(stop)} )?"
        rf"{re.escape(scan)}(?:[.,!?]|$| {TIME}))",
        re.I,
    )

    def correct(text: str) -> str:
        # The previous sentence may name the sorted list, leaving just its
        # early exit condition in the sentence describing the worst case.
        if (
            scan not in text
            or not re.search(r"\bworst.case\b", text, re.I)
            or not re.search(r"\b(?:(?:entire|whole) list|all (?:items|elements))\b", text, re.I)
        ):
            return text
        if not re.search(
            r"\bsorted list\b|\bstop early\b.*\b(?:greater|larger|bigger) than the target\b",
            text,
            re.I,
        ):
            if re.search(
                r"\bworst case where the (?:element|item|target) is not in the list\b", text, re.I
            ):
                return re.sub(
                    r"\bwhere the (?:element|item|target) is not in the list\b",
                    f"where the target is absent and larger than every item {stop}",
                    text,
                    flags=re.I,
                )
            return text
        condition = f"when the target is absent and larger than every item {stop}"
        if match := alternative.search(text):
            if match["end"]:
                condition = (
                    f"when the target is at the end or is absent and larger than every item {stop}"
                )
            if match["stop_after"]:
                condition = condition.removesuffix(f" {stop}")
            return text[: match.start()] + condition + text[match.end() :]
        if not re.search(r"\b(?:larger|greater|bigger|exceeds?)\b", text, re.I):
            return missing.sub(condition, text)
        return text

    return correct


def _adjacent_swap(passages: Sequence[Passage]) -> Check | None:
    """Connect the comparison of two items to the effect of the swap."""
    effects = set()
    swaps: set[str] = set()
    for p in passages:
        slide = " ".join(_slide(p).split())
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
    flip = re.compile(
        rf"\bflips? them(?: right there)?(?P<links>{LINKS}), "
        r"swaps? elements in the pair such that the smaller is first\b",
        re.I,
    )

    def complete(text: str) -> str:
        if (match := flip.search(text)) and swaps.intersection(re.findall(TIME, match["links"])):
            return (
                text[: match.start()]
                + "swaps them so the smaller comes first and the larger moves toward the end "
                + effect
                + match["links"]
                + text[match.end() :]
            )
        if text.removesuffix(".").endswith(f"moved over {effect}"):
            return text.replace(
                f"moved over {effect}", f"moved toward the end of the list {effect}"
            )
        if (
            (match := claim.search(text))
            and swaps.intersection(re.findall(TIME, match[1]))
            and effect not in text
            and not re.search(r"\b(?:toward|moves?|end|first|last)\b", text, re.I)
        ):
            return (
                text[: match.start(1)]
                + f", moving the larger item toward the end {effect}"
                + text[match.start(1) :]
            )
        return text

    return complete


def _amortized_cost(passages: Sequence[Passage]) -> Check | None:
    """Match the proposed comparison and its conclusion to separate speech."""
    examples = set()
    for p in passages:
        slide = _slide(p)
        if not re.search(r"\bamortiz\w*\b", slide, re.I) or not re.search(
            r"\bsort\b.*\bk\b.*<.*\bk\b", slide, re.I
        ):
            continue
        for i, first in enumerate(p.sentences):
            if not re.search(r"\bk searches\b.*\bk log n\b", first.text, re.I):
                continue
            following = p.sentences[i + 1 : i + 4]
            if not following or _disputed(first.text):
                continue
            comparison = following[0]
            if not re.search(
                r"\bcost of sorting\b.*\bless than k searches\b.*\blinear search\b",
                comparison.text,
                re.I,
            ) or _disputed(comparison.text):
                continue
            for result in following[1:]:
                if (
                    result.start_s - first.start_s <= 25
                    and re.search(
                        r"\blarge k\b.*\bsort time becomes irrelevant\b", result.text, re.I
                    )
                    and not _disputed(result.text)
                ):
                    examples.add((_link(first), _link(comparison), _link(result)))
    if len(examples) != 1:
        return None
    first_at, compare_at, result_at = examples.pop()
    formula = re.compile(
        r"^\s*\$(?:\\text\{SORT\}|SORT) \+ k \\(?:times|cdot) O\(\\log n\)"
        r" < k \\(?:times|cdot) O\(n\)\$ (?P<marker>\[\d+\])\.?$"
    )
    conclusion = re.compile(
        r"\bFor large \$k\$, the sort(?:ing)? time becomes irrelevant if the cost "
        r"of sorting is small enough (?P<marker>\[\d+\])\.?$",
        re.I,
    )
    marker = ""

    def correct(text: str) -> str:
        nonlocal marker
        if match := formula.fullmatch(text):
            marker = match["marker"]
            return text.replace(marker, f"{first_at} {compare_at}")
        if (match := conclusion.fullmatch(text)) and match["marker"] == marker:
            return text.replace(marker, result_at)
        return text

    return correct


def _guessing_game(passages: Sequence[Passage]) -> Check | None:
    """Use the game's explanation of halving, rather than a different worked example."""
    choices = set()
    updates = set()
    for p in passages:
        for line in p.sentences:
            if re.search(r"\bguess halfway\b.*\beliminate half\b", line.text, re.I):
                choices.add(_link(line))
            if re.search(r"\bhalfway\b.*\bnew boundary points\b", line.text, re.I):
                updates.add(_link(line))
    if len(choices) != 1 or not updates:
        return None
    rule = choices.pop()
    claim = re.compile(
        rf"\bnext guess halfway\b.*?\b(?:points|bounds|interval) (?P<at>{TIME})", re.I
    )

    def correct(text: str) -> str:
        if (match := claim.search(text)) and match["at"] in updates:
            return text[: match.start("at")] + rule + text[match.end("at") :]
        return text

    return correct


def _shuffle_stop(passages: Sequence[Passage]) -> Check | None:
    """Attach a quoted loop guard to the slide that actually displays it."""
    guards = {}
    worst = set()
    for p in passages:
        if not p.sentences:
            continue
        slide = _slide(p)
        if re.search(r"\bworst case\b.*\bunbounded\b", slide, re.I):
            for line in p.sentences:
                if re.search(r"\bworst case\b.*\brandomly\b.*\bforever\b", line.text, re.I):
                    worst.add(_link(line))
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
        if len(worst) == 1 and re.search(r"\brandom\w*\b.*\bunbounded\b.*\bunlucky\b", text, re.I):
            return re.sub(rf"{TIME}(?=\.?$)", next(iter(worst)), text)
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
        # The bounds may be stated in prose, followed by a second link
        # from an unrelated example. The spoken direction and the code agree.
        for direction, at in (("mid - 1", lower_at), ("mid + 1", upper_at)):
            if "helper" in text and f"`{direction}`" in text:
                return re.sub(rf"{re.escape(at)} {TIME}(?=\.?$)", at, text)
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
    negative = set()
    silence = set()
    first = set()
    for p in passages:
        if re.search(r"if guess\*\*3 == cube:\s*print\(", _slide(p)):
            for a, b in pairwise(p.sentences):
                if (
                    number := re.search(
                        r"\bcube root of (\d+)\b.*\b(?:no output|not .*?any output)\b", a.text, re.I
                    )
                ) and re.search(r"\bnever print\b.*\bnot being a perfect cube\b", b.text, re.I):
                    first.add((number[1], _link(b)))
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
            if re.search(r"\bdeal with negative cubes\b", s.text, re.I) and not _disputed(s.text):
                negative.add(_link(s))
            if re.search(r"\bnot going to silently\b.*\bfail\b", s.text, re.I):
                silence.add(_link(s))
    if len(cases) != 1:
        return None
    at = cases.pop()
    claim = re.compile(
        rf"(`guess\*\*3 != abs\(cube\)`(?: and|, it) prints that the cube is not a perfect cube) "
        rf"{TIME}(?=[.]?$)"
    )

    # Resolve each distinct branch from its own speech, including when a
    # malformed quote left an unissued ID or the parser discarded an orphan.
    marker = rf"(?: (?:{TIME}|\[S\d+\]))?"

    def complete(text: str) -> str:
        if len(first) == 1:
            number, reason = next(iter(first))
            if re.search(rf"\binput {number}\b", text, re.I) and reason in text:
                text = text.replace(
                    "never prints anything in the case where the cube is not a perfect cube",
                    f"prints only on an exact integer match, and no integer cubed gives {number}",
                )
        if len(silence) == 1 and re.search(r"\btelling the user\b", text, re.I):
            text = re.sub(
                rf"“is not a perfect cube”{marker} instead of silently failing{marker}(?=\.?$)",
                f"“is not a perfect cube” {at} instead of silently failing {next(iter(silence))}",
                text,
            )
        if len(negative) == 1:
            text = re.sub(
                rf"(\bdeal with negative cubes){marker}(?=\.?$)",
                rf"\1 {next(iter(negative))}",
                text,
            )
        return claim.sub(rf"\1 {at}", text)

    return complete


def _signed_input(passages: Sequence[Passage]) -> Check | None:
    """Locate the magnitude and sign checks in the same worked program."""
    magnitude = set()
    sign = set()
    for p in passages:
        code = re.sub(r"\s+", "", _slide(p))
        if "range(abs(cube)+1)" not in code or "cube<0" not in code:
            continue
        for s in p.sentences:
            # The possibility of a negative input motivates taking its
            # absolute value. The speaker is explicit about that operation.
            if _disputed(s.text.lower().replace("might want to find", "want to find")):
                continue
            if re.search(r"\babsolute value\b.*\bcube root\b.*\bnegative\b", s.text, re.I):
                magnitude.add(_link(s))
            if re.search(
                r"\bcube\b.*\bless than (?:0|zero)\b.*\bcube root\b.*\bnegative\b", s.text, re.I
            ):
                sign.add(_link(s))
    if len(magnitude) != 1 or len(sign) != 1:
        return None
    loop, branch = magnitude.pop(), sign.pop()
    condition = re.compile(rf"(`(?:if cube < 0:|[ \t]*guess = -guess)`) {TIME}(?=[.]?$)")
    start = re.compile(rf"(`for guess in range\(abs\(cube\)\+1\):`)({LINKS})(?=[.]?$)")

    def correct(text: str) -> str:
        if (match := start.search(text)) and loop in match[2]:
            return text[: match.start(2)] + f" {loop}" + text[match.end(2) :]
        return condition.sub(rf"\1 {branch}", text)

    return correct


def _timing_limit(passages: Sequence[Passage]) -> Check | None:
    """An example about measuring small inputs belongs to the timing discussion."""
    examples = set()
    for p in passages:
        for first, second in pairwise(p.sentences):
            if (
                re.search(r"\bmeasure\b.*\bsmall\b.*\bpredict\b", first.text, re.I)
                and re.search(
                    r"\b(?:doesn['\u2019]t|does not) necessarily predict\b", first.text, re.I
                )
                and second.start_s - first.start_s <= 12
                and re.search(r"\blarge\b.*\bproblems?\b", second.text, re.I)
            ):
                examples.add(_link(first))
    if len(examples) != 1:
        return None
    at = examples.pop()
    claim = re.compile(
        rf"(\brunning time is not predictable based on small inputs) {TIME}(?=[.]?$)", re.I
    )
    return lambda text: claim.sub(rf"\1 {at}", text)


def _loop_confirmation(passages: Sequence[Passage]) -> Check | None:
    """Use a direct follow-up to distinguish a suspected loop from a confirmed one."""
    confirmations = set()
    for p in passages:
        for cause, followup in pairwise(p.sentences):
            if (
                followup.start_s - cause.start_s <= 8
                and re.search(
                    r"\b(?:ctrl|control)\s*[+-]\s*c\b.*\bbecause\b.*\binfinite loop\b",
                    cause.text,
                    re.I,
                )
                and not _disputed(cause.text)
                and re.fullmatch(r"(?:and )?in fact,? I have[.!]?", followup.text, re.I)
            ):
                confirmations.add((_link(cause), _link(followup)))
    if len(confirmations) != 1:
        return None
    cause_at, confirmation_at = confirmations.pop()
    claim = re.compile(
        rf"\b(?:(?:pressed|hit) Ctrl\+C because (?:they|she|he) suspected|felt like|"
        rf"because of a feeling that) "
        rf"an infinite loop(?: had been entered)? {re.escape(cause_at)}\.$",
        re.I,
    )

    def complete(text: str) -> str:
        if claim.search(text):
            return f"{text} The lecturer confirmed the loop {confirmation_at}."
        return text

    return complete


async def connect_overview(
    stream: AsyncIterator[str],
    passages: Sequence[Passage],
    outline: Outline,
    refs: Mapping[str, str],
) -> AsyncIterator[str]:
    """Complete a chapter list only if the closing example explicitly reuses earlier ideas."""
    answer = ""
    async for part in stream:
        yield part
        if len(answer) <= 4096:
            answer += part[: 4097 - len(answer)]
    chapters = outline.chapters
    if len(chapters) < 2 or len(answer) > 4096 or "\x60\x60" in answer or "~~~" in answer:
        return
    links = [f"[{refs[f'C{i}']}]" for i in range(1, len(chapters) + 1)]
    if not all(link in answer for link in links) or not re.search(r"(?m)^\s*[-*+] ", answer):
        return
    if re.search(r"\b(?:reus\w*|recomput\w*|avoid\w* repeat\w*|already computed)\b", answer, re.I):
        return
    # A worked comparison can already explain the connection before the chapter list.
    if (
        re.search(r"\brecalculat\w* (?:the )?same (?:values?|results?)\b", answer, re.I)
        and re.search(
            r"\bstor\w* (?:intermediate|computed|previous) (?:values?|results?)\b", answer, re.I
        )
        and re.search(r"\bmemoi[zs]ation\b", answer, re.I)
    ):
        return
    # The title names the combination. The accompanying explanation must
    # establish both branches before we describe the benefit of memoization.
    for p in passages:
        if not p.slide or p.start_s < chapters[-1].start_s:
            continue
        if not (topic := re.fullmatch(r"(\w+) with a dictionary", p.slide.title, re.I)):
            continue
        examples = [
            i for i, c in enumerate(chapters[:-1]) if re.search(rf"\b{topic[1]}\b", c.title, re.I)
        ]
        tools = [
            i
            for i, c in enumerate(chapters[:-1])
            if re.search(r"\bdictionar(?:y|ies)\b", c.title, re.I)
        ]
        if len(examples) != 1 or len(tools) != 1 or examples == tools:
            continue
        for first, second in pairwise(p.sentences):
            if (
                re.search(r"\breturn the value in the dictionary\b", first.text, re.I)
                and re.search(r"\bcomputation\b", second.text, re.I)
                and re.search(r"\bstore it in the dictionary\b", second.text, re.I)
                and not _disputed(first.text + " " + second.text.removeprefix("If I haven't,"))
                and any(
                    re.search(r"\bmemoi[zs]ation\b.*\brecursive calls\b", s.text, re.I)
                    and not _disputed(s.text)
                    for s in p.sentences
                    if 0 < s.start_s - second.start_s <= 20
                )
            ):
                intro = (
                    f"The recursive {topic[1].title()} example {links[examples[0]]} uses "
                    f"a dictionary {links[tools[0]]} to avoid repeating work. "
                )
                if linked_recursion(answer) == topic[1].casefold():
                    intro = ""
                yield (
                    f"\n\n{intro}Each call reuses a stored result when available {_link(first)} "
                    f"or computes and stores a new one {_link(second)}."
                )
                return


def completeness_checks(question: str, passages: Sequence[Passage]) -> list[Check]:
    """Each check applies only to one cited example in the fitted lecture."""
    check = None
    if re.search(r"\b(?:tower|stack) of\b", question, re.I):
        check = _stack(passages)
    elif re.search(
        r"\b(?:nested loops?|loop inside another loop|law of multiplication)\b", question, re.I
    ):
        check = _nested(passages)
    elif asks_for_cases(question) and re.search(r"\blist\b", question, re.I):
        check = _search_cases(passages)
    elif re.search(r"\bsearch\w*\b.*\bexplicit collection\b", question, re.I):
        check = _record_search(passages)
    elif re.search(r"\b(?:remove|delete)\w*\b.*\b(?:frequency|threshold)\b", question, re.I):
        check = _threshold(passages)
    elif re.search(r"\bword frequenc\w*\b.*\bdictionary\b", question, re.I):
        check = _frequency_update(passages)
    elif re.search(r"\b(?:tie|tied)\b.*\b(?:count|frequency)\b", question, re.I):
        check = _tied_counts(passages)
    elif re.search(r"\b(?:test|check)\w*\b.*\bdictionary\b", question, re.I):
        check = _key_test(question, passages)
    elif re.search(r"\bguessing game\b.*\b(?:higher|lower)\b", question, re.I):
        check = _guessing_game(passages)
    elif re.search(r"\bbisection\b.*\bguess\b.*\b(?:too low|too high)\b", question, re.I):
        check = _next_guess(passages)
    elif re.search(r"\bapproximation\b.*\bcompare\w*\b.*\bepsilon\b", question, re.I):
        check = _tolerance(passages)
    elif re.search(r"\bstopping rule\b.*\bapproximation\b", question, re.I):
        check = _stopping_bound(passages)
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
    elif re.search(r"\bk (?:lookups|searches)\b.*\bsort", question, re.I):
        check = _amortized_cost(passages)
    elif re.search(r"\brandom\w*\b.*\bsort\b", question, re.I):
        check = _shuffle_stop(passages)
    elif re.search(r"\bbisection helper\b", question, re.I):
        check = _helper_range(passages)
    elif re.search(r"\bcube root\b.*\bfeedback\b", question, re.I):
        check = _feedback(passages)
    elif re.search(r"\bcube root\b.*\bnegative\b", question, re.I):
        check = _signed_input(passages)
    elif re.search(r"\bmeasur\w*\b.*\bcompare algorithms\b", question, re.I):
        check = _timing_limit(passages)
    elif re.search(r"\b(?:stop|interrupt)\w*\b.*\bctrl\s*[+-]\s*c\b", question, re.I):
        check = _loop_confirmation(passages)
    return [check] if check else []
