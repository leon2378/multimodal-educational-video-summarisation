"""Point to complementary steps in fitted speech. Only issued IDs enter cues."""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise

from lecture_core.qa import Passage

_NAMES = re.compile(r"\b(?:(?:alternative|other) names|aliases)\b", re.I)
_NEGATED = re.compile(r"\b(?:not|never|false|incorrect|wrong)\b|n['\u2019]t\b")
_GENERIC = (
    "what which does alternative other names aliases called given give there lecture "
    "algorithm from with when that this have"
)


@dataclass(frozen=True)
class _Line:
    at: float
    ref: str
    text: str
    slide: str


def _words(text: str) -> set[str]:
    return set(re.findall(r"\b\w{4,}\b", text)).difference(_GENERIC.split())


def _aliases(terms: set[str], recent: list[_Line], line: _Line) -> str:
    # A transition to a new slide can repeat the last term. Look for distinct
    # short labels or names corroborated by consecutive words on the new slide.
    if _NEGATED.search(line.text) or not re.search(
        r"\b(?:also (?:called|known as)|another name)\b", line.text
    ):
        return ""
    names = []
    for item in recent:
        words = re.findall(r"\w+", item.text)
        if _NEGATED.search(item.text):
            continue
        short = not line.slide and 2 <= len(words) <= 3
        if short or any(f"{a} {b}" in line.slide for a, b in pairwise(words)):
            names.append(item)
    if len({item.text.strip(" .") for item in names}) < 2:
        return ""
    if terms and not any(terms & _words(x.text) for x in [*recent, line] if x.at >= names[0].at):
        return ""
    return (
        f"Check {names[0].ref} through {line.ref} for earlier names and aliases. "
        "Include each distinct name before and after the description, citing both parts."
    )


def _transfer(terms: set[str], recent: list[_Line], line: _Line) -> str:
    target = re.search(r"\bback (?:in|into|to) (?:the )?(\w+)", line.text)
    if not target or target[1] not in terms:
        return ""
    # Require the same endpoint and a shared subject or object. A new actor
    # or negation can turn a nearby write into a different example.
    source = re.compile(rf"\bfrom (?:the )?{target[1]}\b")
    recent = recent[-2:]
    for i, first in enumerate(recent):
        if not source.search(first.text) or not (terms - {target[1]}) & _words(first.text):
            continue
        tail = [*recent[i + 1 :], line]
        if _NEGATED.search(first.text) or not all(
            re.match(r"(?:and |then )*(?:it|we|you|they)\b", x.text) and not _NEGATED.search(x.text)
            for x in tail
        ):
            continue
        return (
            f"Cover both directions of transfer at {first.ref} and {line.ref}. "
            "Include the intermediate operation and preserve any optional steps."
        )
    return ""


def _branches(terms: set[str], recent: list[_Line], line: _Line) -> str:
    if not (
        "else:" in line.slide
        and re.search(r"\bif\b.*\bstore\b.*\breturn\b", line.text)
        and not _NEGATED.search(line.text.partition(",")[2])
    ):
        return ""
    subjects = terms & _words(line.slide)
    if not subjects:
        return ""
    for i, start in enumerate(recent):
        if _NEGATED.search(start.text.replace("not only ", "")) or not re.search(
            r"\binitiali[sz]e\b.*\bbase cases?\b", start.text
        ):
            continue
        if start.slide and not subjects & _words(start.slide):
            continue
        hit = " ".join(x.text for x in recent[i + 1 :])
        if re.search(r"\balready\b.*\breturn\b", hit) and not _NEGATED.search(hit):
            return (
                f"Check {start.ref} through {line.ref} for initialization and both branches. "
                "Include the base cases, the return on a hit and what gets computed, "
                "stored and returned on a miss."
            )
    return ""


def _assignment(question: str, lines: list[_Line], i: int) -> str:
    first = lines[i]
    start = re.search(r"\b(\w+)(?:, which)? starts at (\d+)\b(?![.,]\d)", first.text)
    if not start or _NEGATED.search(first.text):
        return ""
    parts = re.split(r"^[ \t]*def[ \t]+(\w+)[ \t]*\(", first.slide, flags=re.M)
    if len(parts) != 3 or not re.search(rf"\b{parts[1]}\b", question, re.I):
        return ""
    body = parts[2]
    values = re.findall(rf"^[ \t]*{start[1]}[ \t]*=(?!=)(.*)$", body, re.M)
    if {v.strip() for v in values} != {start[2]}:
        return ""
    cue = f"Include the initial assignment confirmed by {first.ref} and the code."
    if not re.search(rf"\bwhile\b.*\breturn {start[1]}\b", body, re.S):
        return cue
    cue += " Explain the loop condition, updates and returned value."
    for previous, current in pairwise(lines[i:]):
        if current.slide != first.slide or current.at - previous.at > 16:
            break
        if re.search(rf"\breturn (?:the )?{start[1]}\b", current.text) and not _NEGATED.search(
            current.text
        ):
            return f"{cue} Check the return at {current.ref}."
    return cue


def related_steps(
    question: str, passages: Sequence[Passage], blocks: list[list[tuple[str, str]]]
) -> str:
    """Look for one unambiguous walkthrough, allowing a short lead-in on another slide."""
    names = _NAMES.search(question)
    if not names and not re.search(r"^(?:what|how) (?:do|does|did)\b", question, re.I):
        return ""
    terms = _words(question.lower())
    lines = []
    for p, block in zip(passages, blocks, strict=True):
        if p.lecture_id != passages[0].lecture_id:
            return ""
        slide = f"{p.slide.title}\n{p.slide.text}\n{p.slide.code}".lower() if p.slide else ""
        for sentence, (ref, text) in zip(p.sentences, block, strict=True):
            lines.append(_Line(sentence.start_s, ref, text.lower(), slide))

    cues = set()
    for i, line in enumerate(lines):
        recent = [x for x in lines[max(0, i - 4) : i] if 0 <= line.at - x.at <= 16]
        if names:
            cues.add(_aliases(terms, recent, line))
        else:
            cues.add(_transfer(terms, recent, line))
            cues.add(_branches(terms, recent, line))
            cues.add(_assignment(question, lines, i))
    cues.discard("")
    return cues.pop() if len(cues) == 1 else ""
