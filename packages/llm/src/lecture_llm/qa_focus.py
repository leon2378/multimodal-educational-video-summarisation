"""Question-specific reading cues. Only issued IDs and counts may enter instructions."""

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise

from lecture_core.qa import Outline, Passage, asks_for_interval, asks_for_setup
from lecture_llm.qa_navigation import navigation_cue
from lecture_llm.qa_steps import related_steps

_COUNTS = ("three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve")
_LIST_REQUEST = re.compile(
    r"\b(?:(?:which|what) (?:(?:are|were) )?|(?:list|name|give|identify|enumerate) )"
    r"(?:all )?(?:the )?"
    rf"({'|'.join(_COUNTS)}|[3-9]|1[0-2])\b",
    re.I | re.ASCII,
)
_NUMBER = re.compile(r"\s*\d+(?:[.,]\d+)*%?[.!]?\s*")
_SPELLING = re.compile(r"\b(?:makes?|gives?|yields?|returns?)\s+([a-z](?:,\s*[a-z]\b){2,})", re.I)
_LITERAL = re.compile(r"""['"](\w+)['"]""")
# Issued speech IDs and their original lines within a single passage.
_Block = list[tuple[str, str]]


@dataclass(frozen=True)
class ShortList:
    """The speech gives one fewer phrase than the requested count."""

    intro: str
    ref: str
    line: str
    groups: list[str]
    repeated: int | None

    def cue(self) -> str:
        hint = ""
        if self.repeated is not None:
            j = self.repeated
            hint = (
                f" Compare groups {j} and {j + 1}. They end with the same word. "
                f"Check whether the last word of group {j + 1} could be a separate "
                "verb with the same sound."
            )
        return (
            f"For the {len(self.groups) + 1} items requested, "
            f"{self.ref} has {len(self.groups)} groups. "
            "Keep distinct items separate, including the last two groups."
            f"{hint} Mark any inferred split as uncertain and quote the ambiguous speech "
            "once in a short note after the list."
        )


def requested_count(question: str) -> int | None:
    if not (match := _LIST_REQUEST.search(question)):
        return None
    word = match[1].lower()
    return int(word) if word.isdigit() else _COUNTS.index(word) + 3


def _list_check(question: str, blocks: list[_Block]) -> str | ShortList:
    match = _LIST_REQUEST.search(question)
    count = requested_count(question)
    if not match or not count:
        return ""
    stated = re.compile(rf"\b(?:{count}|{_COUNTS[count - 3]})\b", re.I)
    terms = set(re.findall(r"\b\w{4,}\b", question[match.end() :].lower()))
    for block in blocks:
        for i, ((start, intro), (ref, line)) in enumerate(pairwise(block)):
            if not (number := stated.search(intro)):
                continue
            tail = intro[number.end() :].lower()
            if not tail.rstrip().endswith((" are", " include", ":")) and terms.isdisjoint(
                re.findall(r"\w+", tail)
            ):
                continue
            # Several sentences can enumerate more than the overview slide does.
            if re.search(r"\bfirst\b", line, re.I) and re.search(r"\b(?:all|same|one)\b", tail):
                end = block[min(i + count, len(block) - 1)][0]
                return (
                    f"Read {start} through {end} together for the {count} distinct items "
                    "and their shared task. Use the spoken enumeration even if a slide "
                    "omits an item. A speaker's name is unnecessary to describe the task."
                )
            if "," not in line or count < 4:
                continue
            groups = re.split(r",\s+(?:and\s+)?|\s+and\s+", line, flags=re.I)
            if len(groups) != count - 1 or not all(1 <= len(g.split()) <= 5 for g in groups):
                continue
            # A repeated ending can be genuine. Point to the pair, never guess a replacement.
            words = [group.lower().split() for group in groups]
            for j, (a, b) in enumerate(pairwise(words), 1):
                if len(a) > 1 and len(b) > 1 and a[-1] == b[-1]:
                    return ShortList(start, ref, line, groups, j)
            return ShortList(start, ref, line, groups, None)
    return "For lists, count distinct items and flag ambiguity."


def _counts(blocks: list[_Block]) -> str:
    # Compare an earlier demonstration against two consecutive, standalone
    # numbers in a later one. Never pair lines across a passage boundary.
    earlier: dict[str, str] = {}
    for block in blocks:
        for (left, value), (right, other) in pairwise(block):
            previous = earlier.get(value.strip())
            if previous and _NUMBER.fullmatch(other):
                return (
                    f"Check {previous} against the adjacent counts {left} and {right}. "
                    "Use the surrounding speech and slide to identify each demonstration. "
                    "Report both counts with separate citations when supported."
                )
        earlier.update({text.strip(): ref for ref, text in block if _NUMBER.fullmatch(text)})
    return ""


def _setup(question: str, blocks: list[_Block]) -> str:
    # A lecturer can contrast two examples in consecutive sentences. If there
    # is no unique best subject match, leave both available without an ID hint.
    generic = "with what does were when that this from original initial starting bounds boundaries"
    terms = set(re.findall(r"\b\w{4,}\b", question.lower())).difference(generic.split())
    scores = {}
    for block in blocks:
        for ref, text in block:
            if (
                re.search(r"\b(?:low|lower)\b.*\b(?:high|upper)\b", text, re.I)
                and re.search(r"\b(?:boundar(?:y|ies)|bounds?|limits?|set to)\b", text, re.I)
                and not re.search(r"\bthis one\b", text, re.I)
            ):
                scores[ref] = len(terms.intersection(re.findall(r"\w+", text.lower())))
    best = max(scores.values(), default=0)
    matches = [ref for ref, score in scores.items() if score == best]
    hint = f" Check the rule at {matches[0]}." if len(matches) == 1 else ""
    return (
        "Check initial values against the worked input."
        f"{hint} Cite the setup and the worked outcome separately."
    )


SHELL = re.compile(r"\b(?:shell|command|console)\b", re.I)


@dataclass(frozen=True)
class Spelling:
    ref: str
    value: str
    suffix_ref: str = ""
    binding_ref: str = ""
    immutable_ref: str = ""
    variant: str = ""

    def cue(self) -> str:
        if self.binding_ref:
            return (
                f"Check the slice at {self.suffix_ref} and the spelling at {self.ref} "
                f"before describing the new binding at {self.binding_ref}. "
                "Preserve the spelled literal even if it sounds like another word."
            )
        return (
            f"Check the letters spelled at {self.ref} against the slide. "
            "Preserve the literal even if a later line sounds like another word."
        )


def rebinding(question: str) -> tuple[str, str, str, str] | None:
    """Parse a single literal prefix and a suffix of the same variable."""
    expression = re.search(
        r"""\b(\w+)\s*=\s*['"]([A-Za-z]+)['"]\s*\+\s*\1\[(\d{1,2}):\]""", question
    )
    operands = _LITERAL.findall(question)
    if (
        not expression
        or len(operands) != 2
        or operands[0] != expression[2]
        or question.count("[") != 1
    ):
        return None
    name, prefix, start = expression.groups()
    return name, prefix, start, operands[1]


def rebinding_on_slide(question: str, slide: str, word: str) -> bool:
    """A displayed assignment can corroborate a spelling without a separate output line."""
    if not (expression := rebinding(question)):
        return False
    name, prefix, start, original = expression
    if prefix + original[int(start) :] != word:
        return False
    # Match the same input and suffix on the same slide. Never evaluate arbitrary code.
    setup = rf"""(?m)^\s*{name}\s*=\s*['"]{original}['"]\s*$"""
    update = (
        rf"""(?m)^\s*{name}\s*=\s*['"]{prefix}['"]\s*\+\s*"""
        rf"""{name}\[{start}:(?:len\({name}\))?\]\s*$"""
    )
    return bool(re.search(setup, slide) and re.search(update, slide))


def _spoken_rebinding(
    question: str, passages: Sequence[Passage], blocks: list[_Block]
) -> Spelling | None:
    """Use the spoken walkthrough when the assignment or result slide is missing."""
    if not (expression := rebinding(question)):
        return None
    name, prefix, start, original = expression
    suffix = original[int(start) :]
    word = prefix + suffix
    if not suffix or not word.isalpha() or len(word) > 64:
        return None
    lines = [
        (ref, line, p)
        for p, block in zip(passages, blocks, strict=True)
        for (ref, _), line in zip(block, p.sentences, strict=True)
    ]
    matches = []
    for i, (ref, line, p) in enumerate(lines[1:], 1):
        if (
            not (spelling := _SPELLING.search(line.text))
            or re.sub(r",\s*", "", spelling[1]) != word
        ):
            continue
        suffix_ref, prior, source = lines[i - 1]
        if source.chapter != p.chapter or not re.search(
            rf"\bposition {start}\b.*\b{', '.join(suffix)}\b", prior.text
        ):
            continue
        for j, (binding_ref, result, other) in enumerate(lines[i + 1 :], i + 1):
            if result.start_s - prior.start_s > 30 or other.chapter != p.chapter:
                break
            if not (
                binding := re.search(
                    rf"\bbind (?:my )?(?:string )?(?:variable )?{name} to the new object,? "
                    rf"({word}[a-z]+)[.!]?$",
                    result.text,
                    re.I,
                )
            ):
                continue
            if any(
                re.search(r"\b(?:not|never|might|perhaps)\b|n['\u2019]t\b", s.text, re.I)
                for _, s, _ in lines[i - 1 : j + 1]
            ):
                continue
            # Do not override a competing displayed literal or a different assignment.
            slides = [
                f"{part.slide.text}\n{part.slide.code}" for part in (source, p, other) if part.slide
            ]
            if any(
                binding[1] in _LITERAL.findall(slide)
                or (
                    re.search(r"(?m)^\s*\w+\s*=", slide)
                    and not rebinding_on_slide(question, slide, word)
                )
                for slide in slides
            ):
                continue
            immutable = next(
                (
                    key
                    for key, s, part in lines[j + 1 :]
                    if s.start_s - result.start_s <= 25
                    and part.chapter == p.chapter
                    and re.fullmatch(r"Strings are immutable[.!]?", s.text, re.I)
                ),
                "",
            )
            matches.append(Spelling(ref, word, suffix_ref, binding_ref, immutable, binding[1]))
    return matches[0] if len(matches) == 1 else None


def _code(question: str, passages: Sequence[Passage], blocks: list[_Block]) -> str | Spelling:
    shell = SHELL.search(question)
    operands = _LITERAL.findall(question.lower())
    if not shell and not (operands and re.search(r"\[[^]]*:|\b(?:string|slice)\b", question, re.I)):
        return ""
    if spoken := _spoken_rebinding(question, passages, blocks):
        return spoken
    for p, block in zip(passages, blocks, strict=True):
        if not p.slide:
            continue
        slide = f"{p.slide.text}\n{p.slide.code}"
        if shell and ">>>" in slide:
            lines = [ref for ref, text in block if re.search(r"\bshell\b", text, re.I)]
            if lines:
                return (
                    f"Check {' and '.join(lines[:3])} against the shell slide. "
                    "Show the slide's executable input and output for each part. "
                    "Cite each separately. Never give spoken prose as code."
                )
        literals = set(_LITERAL.findall(slide.lower()))
        if not operands or not literals.issuperset(operands):
            continue
        for ref, text in block:
            spelling = _SPELLING.search(text)
            if not spelling:
                continue
            word = re.sub(r",\s*", "", spelling[1]).lower()
            if word in literals or rebinding_on_slide(question, slide, word):
                return Spelling(ref, word)
    return ""


def _walkthrough(question: str, passages: Sequence[Passage], blocks: list[_Block]) -> str:
    """Find the first repetition in a walkthrough whose slide names the procedure."""
    words = re.findall(r"\w+", question.lower())
    names = {f"{a} {b}" for a, b in pairwise(words) if min(len(a), len(b)) >= 3}
    for p, block in zip(passages, blocks, strict=True):
        if not p.slide or not block:
            continue
        heading = p.slide.title or p.slide.text.partition("\n")[0]
        title = " " + " ".join(re.findall(r"\w+", heading.lower())) + " "
        if not any(f" {name} " in title for name in names):
            continue
        for i, (ref, text) in enumerate(block):
            repeat = re.search(r"\b(?:do it again|keep doing|repeat)\b", text, re.I)
            if (
                repeat
                and "?" not in text
                and not re.search(
                    r"(?:\bnever|\bnot|n['\u2019]t)\b[^,.]*$", text[: repeat.start()], re.I
                )
            ):
                # Avoid sending the model to an unrelated introduction on the same slide.
                cutoff = p.sentences[i].start_s - 30
                start = next(j for j, line in enumerate(p.sentences) if line.start_s >= cutoff)
                return (
                    f"Check the walkthrough from {block[start][0]} through {ref}. "
                    f"Cite any failed check separately from the repeat at {ref}."
                )
    return ""


# Identify an easily missed premise or branch only when the question and
# speech agree. Never copy a match (which is untrusted text) into the prompt.
_CONTRASTS = (
    (
        r"\b(?:merge|merging)\b.*\b(?:lists|indices)\b|\bindices\b.*\bmerg",
        r"\bif the (?:left|right) one.s smaller\b",
        "Cite the comparison separately from each append and index update.",
    ),
    (
        r"\b(?:insert\w*|add\w*)\b.*\blist\b",
        r"\b(?:put|keep)\b.*\bsame (?:spot|place|index)\b",
        "Cite the alignment requirement and explain which entries would no longer correspond.",
    ),
    (
        r"\bcomparison\b.*\b(?:faster|worth|justify|cheaper)\b",
        r"\b(?:cost|time)\b.*\b(?:less than|cheaper than|faster than)\b",
        "Write the inequality for the requested number of uses. Count setup once, "
        "then check whether it can hold.",
    ),
    (
        r"\b(?:quadratic|complexity)\b.*\b(?:shrink\w*|shorter|decreas\w*)\b",
        r"\bn minus 1\b.*\bn minus 2\b",
        "Sum the shrinking per-pass counts. Explain the growth of the sum.",
    ),
    (
        r"\b(?:larger|greater|sorted|ordered)\b.*\b(?:worst case|faster|search|growth)\b",
        r"\b(?:element of the list is (?:greater|bigger) than|looking n times through the loop)\b",
        "Separate element visits from full passes. Check early exit for a missing item in the "
        "middle versus beyond the end.",
    ),
    (
        r"\b(?:silent|output|print|feedback)\b",
        r"^or the \w+ (?:not )?being\b",
        "Check the print condition and any correction. Separate the input from the trial value.",
    ),
    (
        r"\b(?:recursive|recursion)\b.*\b(?:stop|forever|terminate|termination)\b",
        r"\b(?:reduce|decrease)\b.*\bby \d+ on the recursive call\b",
        "Cite the recursive explanation for the base case, exact change per call and convergence. "
        "Omit other examples.",
    ),
    (
        r"\b(?:results?|returns?|trace)\b.*\b(?:chain|trace|returns?|unwind)\b",
        r"\breturn\b.*\bprint(?:s|ing)?(?: out)? \d+\b",
        "Evaluate each intermediate expression and give the final printed value.",
    ),
    (
        r"\b(?:syntax|syntactic\w*)\b",
        r"\b(?:operator|operand)\b.*\b(?:operand|operator)\b",
        "Check operand and operator order against the slide expression. Show the infix example.",
    ),
    (
        r"\b(?:tower|stack) of\b",
        r"\b(?:tower|stack) (?:of )?size (?:1|one)\b",
        "Check what the size parameter counts in the recursive call. Identify the item moved "
        "without inferring its size.",
    ),
    (
        r"\b(?:interrupt|stop|ctrl)\b",
        r"\b(?:interrupt|control *-? *c|infinite loop)\b",
        "Compare the runs leading up to the interruption. Separate the symptom from the cause.",
    ),
    (
        r"\b(?:guessing game|(?:higher|lower|too low|too high)\b.*\bguess)\b",
        r"\b(?:guess|pick|choose)\b.*\b(?:halfway|midpoint)\b",
        "Show how feedback changes the interval and determines the next value.",
    ),
    (
        r"\bbisection\b.*\bguess\b.*\b(?:too low|too high)\b",
        r"\btoo low\b.*\bset the low\b",
        "Trace both boundary assignments and then the new midpoint inside the loop. "
        "Cite the updates separately from the initial interval.",
    ),
    (
        r"\b(?:test|check)\w*\b.*\bdictionary\b",
        r"\breturns? false\b",
        "Include the result for a missing key and cite the test separately.",
    ),
    (
        r"\b(?:tie|tied)\b.*\b(?:count|frequency)\b",
        r"\breturn a tuple\b.*\bwords\b",
        "Include all ties and both parts of the returned value.",
    ),
    (
        r"\b(?:delete|remove)\w*\b.*\b(?:frequency|threshold)\b",
        r"\bflag to true\b.*\breturn the result\b",
        "Explain how removing the group reveals the next count and when the loop stops.",
    ),
    (
        r"\b(?:find|look up)\b.*\bdefinition\b",
        r"\b(?:scoped by|enclosing)\b.*\b(?:scope|frame)\b",
        "Identify the enclosing scope before tracing where the name is found.",
    ),
    (
        r"\b(?:overwrite|caller|local variables?)\b",
        r"\b(?:own|separate|local)\b (?:frame|scope)\b",
        "Trace the binding in each call. Cite the scope explanation and what remains unchanged.",
    ),
    (
        r"\b(?:ordered|sorted)\b.*\b(?:faster|search|growth)\b",
        r"\b(?:until|stop)\b.*\b(?:bigger|greater|larger) than\b",
        "Give the early exit condition for ordered data and an input requiring the full scan.",
    ),
    (
        r"\b(?:middle|midpoint)\b.*\bsearch\b",
        r"^if (?:it|this|that)('s| is) (?:the|what)\b",
        "Check the match first. Cite the nonmatch branches separately.",
    ),
    (
        r"\bhelper\b.*\b(?:search|list)\b|\b(?:search|list)\b.*\bhelper\b",
        r"\b(?:helper|indices)\b.*\b(?:indices|start|end)\b",
        "Answer the range question first. If tracing the code, include equality and exit guards.",
    ),
    (
        r"\b(?:exhausted|remaining|left over)\b",
        r"^(?!.*left list.*right list).*\b(?:still something|only thing.s left)\b.*\blist\b",
        "Cite the code walkthrough for each remainder and explain the order of the copied items.",
    ),
)


def asks_for_cases(question: str) -> bool:
    return all(re.search(rf"\b{case}\b", question, re.I) for case in ("best", "average", "worst"))


def _detail(question: str, blocks: list[_Block]) -> str:
    # The landmarks of an interval are exclusions, even if they name a worked example.
    if asks_for_interval(question):
        return ""
    if asks_for_cases(question):
        for block in blocks:
            cases = [
                ref
                for ref, text in block
                if re.search(r"\b(?:best|average|worst) case\b", text, re.I)
            ]
            if len(cases) >= 3:
                return (
                    f"Check {cases[0]} through {cases[-1]} for all three cases. "
                    "Use each definition's own speech and a separate link for its example."
                )
    if rule := re.search(r"\b(?:law|rule) of \w+\b", question, re.I):
        name = rule[0].lower()
        matches = [ref for block in blocks for ref, line in block if name in line.lower()]
        if len(matches) == 1:
            return (
                f"Check the named rule at {matches[0]}. Cite its own formula and conditions. "
                "State the operation on the costs before simplifying. Use the worked example."
            )
    if re.search(r"\b(?:divide|split)\b.*\b(?:combine|merge)\b", question, re.I):
        # Two calls to the same named procedure can bracket a second split.
        calls = []
        for block in blocks:
            for ref, line in block:
                if (
                    call := re.search(r"\b(?:do|apply|run) ([\w ]{3,36}) on\b", line, re.I)
                ) and call[1].lower() in question.lower():
                    calls.append(ref)
        if len(calls) == 2:
            return (
                f"Check both calls at {calls[0]} and {calls[1]}. Explain what happens to "
                "each part before the results are combined."
            )
    for request, anchor, cue in _CONTRASTS:
        if not re.search(request, question, re.I):
            continue
        hits = [ref for block in blocks for ref, line in block if re.search(anchor, line, re.I)]
        if 0 < len(hits) <= 2:
            return f"Check {' and '.join(hits)}. {cue}"
    return ""


def _quantities(question: str, blocks: list[_Block]) -> str:
    if re.search(r"\bby how much\b", question, re.I):
        check = "Compare successive changes before claiming a constant ratio."
        for block in blocks:
            for (first, value), (second, change) in pairwise(block):
                if "factor" in value.lower() and "%" in change:
                    return f"{check} Check {first} and {second} together."
        return check
    if not re.search(r"\bhow many\b", question, re.I):
        return ""
    if not re.search(r"\b(?:operations?|steps?|loop|iterations?)\b", question, re.I):
        return _counts(blocks)
    check = "Give the total including setup and any correction. Distinguish per-pass cost."
    if re.search(r"\bloop\b", question, re.I):
        for block in blocks:
            for (_, intro), (ref, line) in pairwise(block):
                if "return" in intro.lower() and re.search(r"\b(?:plus|operations)\b", line, re.I):
                    return f"{check} Check the return-inclusive total at {ref}."
    return check


@dataclass(frozen=True)
class ReadingChecks:
    prompt: str
    short_list: ShortList | None
    spelling: Spelling | None
    navigation: list[Callable[[str], str]]


def reading_checks(
    question: str, passages: Sequence[Passage], outline: Outline | None, refs: Mapping[str, str]
) -> ReadingChecks:
    """Link relevant lines after fitting and chronological ordering, never across lectures."""
    ids = iter(key for key in refs if key.startswith("S"))
    blocks = [[(next(ids), s.text) for s in p.sentences] for p in passages]
    items = _list_check(question, blocks)
    code = _code(question, passages, blocks)
    checks = [
        items if isinstance(items, str) else items.cue(),
        code if isinstance(code, str) else code.cue(),
        _quantities(question, blocks),
        related_steps(question, passages, blocks),
        _detail(question, blocks),
    ]
    if re.search(
        r"\bhow (?:do|does|did)\b.*\b(?:method|algorithm|process|sort|loop)\b", question, re.I
    ):
        checks.append(
            "Cite the first walkthrough. If the procedure repeats, include when it stops."
        )
        checks.append(_walkthrough(question, passages, blocks))
    if asks_for_setup(question):
        checks.append(_setup(question, blocks))
    navigation: list[Callable[[str], str]] = []
    checks.append(navigation_cue(question, passages, outline, refs, checks=navigation))
    return ReadingChecks(
        " ".join(check for check in checks if check),
        items if isinstance(items, ShortList) else None,
        code if isinstance(code, Spelling) else None,
        navigation,
    )
