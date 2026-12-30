"""Order cues drawn from the fitted lecture. Only issued IDs leave the evidence block."""

import re
from collections.abc import Mapping, Sequence

from lecture_core.qa import (
    Outline,
    Passage,
    Sentence,
    asks_after_completion,
    asks_for_closing_topic,
    asks_for_final_introduction,
    asks_for_interval,
    asks_for_introduction,
    asks_for_transition,
)

_Line = tuple[str, Sentence]


def _anchors(lines: list[_Line], *patterns: str, continuation: bool = False) -> str:
    """Find a short sequence in order. A missing step doesn't supply an invented link."""
    found = []
    start = 0
    for pattern in patterns:
        for i in range(start, len(lines)):
            ref, sentence = lines[i]
            if re.search(pattern, sentence.text, re.I):
                found.append(ref)
                start = i + 1
                break
    if continuation and found and start < len(lines):
        ref, sentence = lines[start]
        if sentence.start_s - lines[start - 1][1].start_s <= 15 and re.match(
            r"(?:they|these|those|this)\b", sentence.text, re.I
        ):
            found.append(ref)
    return " Check " + ", ".join(found) + "." if found else ""


def _contrast(question: str, lines: list[_Line]) -> str:
    """Only point to a comparison when the requested subject is nearby."""
    topic = re.split(r"\b(?:after|follows)\s+", question.casefold())
    if len(topic) != 2:
        return ""
    terms = set(re.findall(r"\w{4,}", topic[1]))
    matches = []
    for i, (ref, line) in enumerate(lines):
        if not re.search(
            r"\btwo (?:different )?(?:types|kinds|ways|approaches)\b", line.text, re.I
        ):
            continue
        if any(
            line.start_s - prior.start_s <= 30
            and terms.intersection(re.findall(r"\w+", prior.text.casefold()))
            for _, prior in lines[max(0, i - 5) : i + 1]
        ):
            matches.append(ref)
    if len(matches) == 1:
        return f" Check {matches[0]} and explain both alternatives if relevant."
    return ""


def _rules(lines: list[_Line]) -> str:
    """Look for distinct named rules and the conditions where they apply."""
    rules: dict[str, int] = {}
    for i, (_, line) in enumerate(lines):
        if match := re.search(r"\b(?:law|rule|principle) of (\w+)", line.text, re.I):
            rules.setdefault(match[1].casefold(), i)
    if len(rules) > 2:
        # A passing reference or transcription variant can resemble another rule.
        rules = {
            name: i for name, i in rules.items() if re.search(r"\bcalled\b", lines[i][1].text, re.I)
        }
    if len(rules) != 2:
        return ""
    ids = []
    for i in rules.values():
        ref, line = lines[i]
        ids.append(ref)
        if i + 1 < len(lines) and i + 1 not in rules.values():
            following, continuation = lines[i + 1]
            if continuation.start_s - line.start_s <= 15 and re.match(
                r"(?:and )?(?:this (?:says|means)|when|if|which)\b", continuation.text, re.I
            ):
                ids.append(following)
    later = lines[max(rules.values()) + 1 :]
    return (
        f"Check both rules at {', '.join(ids)}. Explain when each applies, then any later "
        "classification." + _anchors(later, r"\b(?:classes|categories|classification)\b")
    )


def _review(lines: list[_Line], title: str) -> str:
    """A chapter boundary can precede the actual recap, which can precede a final lesson."""
    opening = re.compile(
        r"\b(?:what (?:have|did) we (?:see|seen|do|done|cover(?:ed)?|learn(?:ed)?)|"
        r"look back|to sum up|let['\u2019]s (?:review|recap))\b",
        re.I,
    )
    start = next((i for i, (_, s) in enumerate(lines) if opening.search(s.text)), None)
    if start is None:
        return ""
    recap = lines[start][0]
    # Prefer the full subject of the closing lesson over an isolated word in the recap.
    terms = set(re.findall(r"\b\w{4,}\b", title.casefold())) - {
        "lecture",
        "course",
        "review",
        "recap",
        "summary",
        "conclusion",
        "closing",
        "final",
    }
    later = lines[start + 1 :]
    scores = [len(terms.intersection(re.findall(r"\w+", s.text.casefold()))) for _, s in later]
    best = max(scores, default=0)
    if best < 2:
        return f" Check {recap} for the recap." + _anchors(
            later, r"\b(?:strategy|principles|takeaway)\b"
        )
    topic = scores.index(best)
    return f" Check {recap} for the recap and {later[topic][0]} for the lesson." + _anchors(
        later[topic + 1 :],
        r"\b(?:we(?:['\u2019]ve| have) (?:shown|taught) you|takeaway|lesson)\b",
        r"\b(?:(?:we|I) want you to|remember that|keep in mind)\b",
    )


def navigation_cue(
    question: str,
    passages: Sequence[Passage],
    outline: Outline | None,
    refs: Mapping[str, str],
) -> str:
    """Distinguish the section being asked about from earlier examples and recaps."""
    final = asks_for_final_introduction(question)
    closing = asks_for_closing_topic(question)
    between = asks_for_interval(question)
    if not (final or closing or between or asks_for_transition(question)):
        return ""
    passages_text = [(p.start_s, " ".join(s.text for s in p.sentences)) for p in passages]
    target = outline.navigation_chapter(question, passages_text) if outline else None
    chapter = outline.chapters[target] if target is not None and outline else None
    section = f" in C{target + 1}" if target is not None and f"C{target + 1}" in refs else ""
    sentences = (s for p in passages for s in p.sentences)
    lines = [
        (ref, s)
        for i, s in enumerate(sentences, 1)
        if (ref := f"S{i}") in refs
        and (chapter is None or chapter.start_s <= s.start_s < chapter.end_s)
    ]
    if final:
        cue = (
            f"check the introduction{section}, then connect its demonstration to the strategy "
            "and its worked application. Skip earlier previews."
        )
        cue += (
            " Explain what the participant does, how each step narrows the choices "
            "and how the strategy is reused."
        )
        cue += _anchors(
            lines,
            r"\b(?:last|final) (?:thing|topic|method|algorithm)\b",
            r"\b(?:pick|choose|think of) (?:a|some)\b",
            r"\b(?:notice|eliminate|half)\b",
            r"\b(?:same procedure|same strategy|apply this)\b",
        )
    elif closing:
        cue = f"use the closing example and takeaway{section}. Skip earlier previews."
        if re.search(r"\brevisits?\b", question, re.I):
            cue += " Identify the earlier example, what changed and why it helps."
            cue += _anchors(
                lines, r"\b(?:called it before|revisit|return to)\b", r"\b(?:improve|instead)\b"
            )
        else:
            cue += _anchors(
                lines, r"\b(?:now seen|we've learned|to sum up|in summary)\b", continuation=True
            )
    elif between:
        cue = (
            f"cover only the intervening material{section}. Explain the method, any problem "
            "encountered and how it was resolved. Stop before the second topic, including "
            "later applications. Keep setup values separate from the failed run. Skip previews."
        )
        cue += _anchors(
            lines,
            r"\b(?:infinite loop|went wrong|failed to|doesn't work)\b",
            r"\b(?:fix|stop searching|add .{0,20}(?:clause|condition))\b",
        )
    elif (
        asks_after_completion(question)
        and chapter
        and outline
        and target is not None
        and outline.is_closing_review(target)
    ):
        cue = (
            f"locate the spoken transition{section}. Summarize the recap briefly, then explain "
            "the final lesson, including any challenge and how to address it."
        )
        cue += _review(lines, chapter.title)
    elif asks_for_introduction(question):
        cue = (
            f"focus on the new subject{section}. Skip the prior recap. Give the motivating "
            "example, the limitation of the original approach and how the change helps."
        )
        if chapter:
            cue += _anchors(
                lines,
                r"\b(?:imagine|suppose|consider)\b",
                r"\b(?:same (?:index|position)|corresponding|in sync)\b",
                r"\b(?:same (?:spot|place)|keep track of|have to maintain)\b",
                r"\b(?:directly|instead of|whereas|rather than)\b",
                r"\b(?:index|lookup|look up)\b.*\b(?:name|label|key)\b",
            )
    else:
        cue = (
            "distinguish the immediate example from the next topic. Describe each once "
            "in chronological order."
        )
        if section and target and f"C{target}" in refs:
            cue += f" Check the continuation in C{target} and the transition{section}."
            if rules := _rules(lines):
                cue += " " + rules
        else:
            cue += _contrast(question, lines)
    return (
        f"For lecture order, {cue} Prefer one direct speech citation per point. "
        "Skip restating the question's landmarks. Use chapter links only if the outline alone "
        "supports a transition."
    )
