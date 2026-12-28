"""Question-specific reading cues. Only issued IDs and counts may enter instructions."""

import re
from collections.abc import Mapping, Sequence
from itertools import pairwise

from lecture_core.qa import Outline, Passage, asks_for_setup, asks_for_transition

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


def _list_check(question: str, blocks: list[_Block]) -> str:
    match = _LIST_REQUEST.search(question)
    if not match:
        return ""
    word = match[1].lower()
    count = int(word) if word.isdigit() else _COUNTS.index(word) + 3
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
            hint = ""
            words = [group.lower().split() for group in groups]
            for j, (a, b) in enumerate(pairwise(words), 1):
                if len(a) > 1 and len(b) > 1 and a[-1] == b[-1]:
                    hint = (
                        f" Compare groups {j} and {j + 1}. They end with the same word. "
                        f"Check whether the last word of group {j + 1} could be a separate "
                        "verb with the same sound."
                    )
                    break
            return (
                f"For the {count} items requested, {ref} has {len(groups)} groups. "
                "Keep distinct items separate, including the last two groups."
                f"{hint} Mark any inferred split as uncertain and quote the ambiguous speech."
            )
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


def _code(question: str, passages: Sequence[Passage], blocks: list[_Block]) -> str:
    shell = re.search(r"\b(?:shell|command|console)\b", question, re.I)
    operands = _LITERAL.findall(question.lower())
    if not shell and not (operands and re.search(r"\[[^]]*:|\b(?:string|slice)\b", question, re.I)):
        return ""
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
            if spelling and re.sub(r",\s*", "", spelling[1]).lower() in literals:
                return (
                    f"Check the letters spelled at {ref} against the slide. "
                    "Preserve the literal even if a later line sounds like another word."
                )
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
            if re.search(r"\b(?:do it again|keep doing|repeat)\b", text, re.I):
                # Avoid sending the model to an unrelated introduction on the same slide.
                cutoff = p.sentences[i].start_s - 30
                start = next(j for j, line in enumerate(p.sentences) if line.start_s >= cutoff)
                return f"Check the walkthrough from {block[start][0]} through {ref}."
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


def reading_checks(
    question: str, passages: Sequence[Passage], outline: Outline | None, refs: Mapping[str, str]
) -> str:
    """Link relevant lines after fitting and chronological ordering, never across lectures."""
    ids = iter(key for key in refs if key.startswith("S"))
    blocks = [[(next(ids), s.text) for s in p.sentences] for p in passages]
    checks = [
        _list_check(question, blocks),
        _code(question, passages, blocks),
        _quantities(question, blocks),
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
    if asks_for_transition(question):
        checks.append("For lecture order, distinguish the immediate example from the next topic.")
        topic = outline.transition_from(question) if outline else None
        if topic is not None:
            checks.append(
                f"Give both the continuation in C{topic + 1} and the transition to C{topic + 2}. "
                "Explain and cite the new material separately."
            )
    return " ".join(check for check in checks if check)
