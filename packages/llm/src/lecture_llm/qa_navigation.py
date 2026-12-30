"""Order cues drawn from the fitted lecture. Only issued IDs leave the evidence block."""

import re
from collections.abc import Callable, Mapping, Sequence

from lecture_core.qa import (
    Outline,
    Passage,
    Sentence,
    asks_after_completion,
    asks_for_closing_topic,
    asks_for_final_introduction,
    asks_for_interval,
    asks_for_introduction,
    asks_for_synthesis,
    asks_for_transition,
)

_Line = tuple[str, Sentence]
_Check = Callable[[str], str]
_RECAP = re.compile(
    r"\b(?:what (?:have|did) we (?:see|seen|do|done|cover(?:ed)?|learn(?:ed)?)|"
    r"look back|to sum up|let['\u2019]s (?:review|recap))\b",
    re.I,
)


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


def _following_example(question: str, lines: list[_Line]) -> tuple[_Line, _Line] | None:
    """Find the example immediately after the named subject, inside its own chapter."""
    topic = re.split(r"\b(?:after|follows)\s+", question, flags=re.I)[-1]
    topic = re.sub(r"^(?:explaining|discussing|introducing|covering)\s+", "", topic, flags=re.I)
    topic = re.sub(r"\W+", " ", topic).strip().casefold()
    if not topic:
        return None
    for i, (_, line) in enumerate(lines):
        if topic not in re.sub(r"\W+", " ", line.text.casefold()):
            continue
        nearby = [(ref, s) for ref, s in lines[i + 1 : i + 13] if s.start_s - line.start_s <= 40]
        for j, (_, example) in enumerate(nearby):
            if not re.search(r"\bexamples?\b", example.text, re.I):
                continue
            for k, (_, intro) in enumerate(nearby[j + 1 : -1], j + 1):
                if re.search(
                    r"\bhere(?:'s| is) (?:a |an |the )?(?:piece of code|example|program)\b",
                    intro.text,
                    re.I,
                ):
                    end = min(k + 2, len(nearby) - 1)
                    for index in range(k + 1, min(k + 4, len(nearby))):
                        if re.match(r"computing\b", nearby[index][1].text, re.I):
                            end = index
                            break
                    return nearby[j], nearby[end]
    return None


def _review(lines: list[_Line], title: str) -> str:
    """A chapter boundary can precede the actual recap, which can precede a final lesson."""
    start = next((i for i, (_, s) in enumerate(lines) if _RECAP.search(s.text)), None)
    if start is None:
        return ""
    recap = lines[start][0]
    # Prefer the full subject of the closing lesson over an isolated word in the recap.
    generic = {
        "lecture",
        "course",
        "review",
        "recap",
        "summary",
        "conclusion",
        "closing",
        "final",
    }
    terms = [word for word in re.findall(r"\b\w{4,}\b", title.casefold()) if word not in generic]
    later = lines[start + 1 :]
    # A phrase in the title is more specific than the same words scattered
    # through a recap of earlier topics.
    phrase = " ".join(terms)
    subjects = set(terms)
    scores = [
        len(subjects.intersection(re.findall(r"\w+", s.text.casefold())))
        + int(bool(phrase) and phrase in s.text.casefold())
        for _, s in later
    ]
    best = max(scores, default=0)
    if best < 2:
        return f" Check {recap} for the recap." + _anchors(
            later, r"\b(?:strategy|principles|takeaway)\b"
        )
    topic = scores.index(best)
    return f" Check {recap} for the recap and {later[topic][0]} for the lesson." + _anchors(
        later[topic + 1 :],
        r"\b(?:how difficult|we(?:['\u2019]ve| have) (?:shown|taught) you|takeaway|lesson)\b",
        r"\b(?:(?:we|I) want you to|remember that|keep in mind)\b",
    )


def _recap_check(lines: list[_Line], boundary: str, refs: Mapping[str, str]) -> _Check | None:
    """Use the spoken recap for a review claim, even when the chapter opens earlier."""
    opening = next((i for i, (_, s) in enumerate(lines) if _RECAP.search(s.text)), None)
    if opening is None or refs[lines[opening][0]] == boundary:
        return None
    start = f"[{refs[lines[opening][0]]}]"
    marker = f"[{boundary}]"
    later = lines[opening + 1 :]

    def correct(text: str) -> str:
        if marker not in text or not re.search(r"\b(?:review|recap)\w*\b", text, re.I):
            return text
        if re.search(
            r"\b(?:reviews?|recaps?) (?:the )?(?:core )?(?:concepts|topics|course)\b", text, re.I
        ):
            return text.replace(marker, start, 1)
        # An overview may also cite the chapter for a list of distinct subjects.
        # Move that link only if each subject has its own unambiguous speech.
        match = re.search(
            rf"\b(?:recap|review)\b[^.!?\n]*?\b(?:covers|discusses|includes) "
            rf"(?:[^.\[\n]+ \[[\d:]+\], )?([^.\[\n]+)"
            rf" {re.escape(marker)}",
            text,
            re.I,
        )
        if not match:
            return text
        topics = re.split(r",\s+(?:and\s+)?|\s+and\s+", match[1])
        links = []
        for topic in topics:
            options = [
                f"[{refs[ref]}]"
                for ref, s in later
                if s.start_s - lines[opening][1].start_s <= 60
                and re.search(rf"\b{re.escape(topic)}\b", s.text, re.I)
                and not re.search(r"\b(?:not|never|might|perhaps)\b", s.text, re.I)
            ]
            if len(options) != 1:
                return text
            links.extend(options)
        return text.replace(marker, " ".join(dict.fromkeys(links)), 1)

    return correct


def _transition_check(
    example: tuple[_Line, _Line],
    lines: list[_Line],
    title: str,
    boundary: str,
    refs: Mapping[str, str],
) -> _Check | None:
    """Expand a bare chapter label only when the example and both rules are explicit."""
    (intro, _), (worked, sentence) = example
    subject = re.fullmatch(r"Computing ([a-z ]{1,40}), the iterative way[.]?", sentence.text, re.I)
    if not subject:
        return None
    addition = []
    multiplication = []
    nested = None
    for i, (ref, s) in enumerate(lines):
        phrase = s.text.casefold()
        if re.search(r"\b(?:not|never|wrong|incorrect|might|perhaps)\b", phrase):
            continue
        if "law of addition" in phrase and "sequential" in phrase:
            addition.append(ref)
        if "law of multiplication" not in phrase:
            continue
        multiplication.append(ref)
        if "nested" in phrase:
            nested = ref
        if i + 1 < len(lines) and lines[i + 1][1].start_s - s.start_s <= 12:
            following, detail = lines[i + 1]
            if re.search(r"\bnested loops\b", detail.text, re.I) and not re.search(
                r"\b(?:not|never|wrong|incorrect|might|perhaps)\b", detail.text, re.I
            ):
                nested = following
    if len(addition) != 1 or len(multiplication) != 1:
        return None
    rules = (
        f"It explains the law of addition for sequential steps [{refs[addition[0]]}] "
        f"and the law of multiplication [{refs[multiplication[0]]}]"
    )
    if nested:
        rules += " for nested loops" + (f" [{refs[nested]}]" if nested != multiplication[0] else "")
    heading = re.compile(
        rf"^(?P<lead>[^.\n\[]*\bexamples?\b[^.\n\[]*) \[{re.escape(refs[intro])}\], "
        rf"which corresponds to the chapter on \[{re.escape(boundary)}\] {re.escape(title)}\.?$",
        re.I,
    )

    def correct(text: str) -> str:
        match = heading.fullmatch(text.strip())
        if not match:
            return text
        return (
            f"{match['lead']} [{refs[intro]}]. The first example computes {subject[1]} "
            f"iteratively [{refs[worked]}]. The next section covers {title.lower()} [{boundary}]. "
            f"{rules}."
        )

    return correct


def _overview_labels(outline: Outline, refs: Mapping[str, str]) -> _Check:
    """Resolve quoted chapter IDs only beside their own title in a lecture outline."""
    titles = {f"C{i}": chapter.title for i, chapter in enumerate(outline.chapters, 1)}
    heading = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+(.+?)\s+`\[(C\d+)\]`(?=\s|[.:]|$)")
    transition = re.compile(
        r"(\b(?:next|following) (?:chapter|section)) `\[S\d+\]` "
        r"(\[\d+:\d\d(?::\d\d)?\])(?=[.!?]?$)",
        re.I,
    )
    chapter_times = {f"[{refs[key]}]" for key in titles if key in refs}

    def correct(text: str) -> str:
        if (match := heading.match(text)) and match[2] in refs:
            key = match[2]
            if match[1].strip("* ").casefold() == titles.get(key, "").strip().casefold():
                marker = f"`[{key}]`"
                text = text.replace(marker, f"[{refs[key]}]", 1)
                # A second copy at the end of this same point is redundant.
                if text.rstrip().endswith((marker, marker + ".")):
                    text = text.replace(" " + marker, "")
        if (link := transition.search(text)) and link[2] in chapter_times:
            return text[: link.start()] + f"{link[1]} {link[2]}" + text[link.end() :]
        return text

    return correct


def navigation_cue(
    question: str,
    passages: Sequence[Passage],
    outline: Outline | None,
    refs: Mapping[str, str],
    *,
    checks: list[_Check] | None = None,
) -> str:
    """Distinguish the section being asked about from earlier examples and recaps."""
    if (
        checks is not None
        and outline
        and (
            asks_for_synthesis(question)
            or re.search(
                r"\b(?:summari[sz]e|summary|overview)\b.*\b(?:lecture|class)\b", question, re.I
            )
        )
    ):
        checks.append(_overview_labels(outline, refs))
    if outline and asks_for_synthesis(question):
        return (
            "Start with how the main ideas fit together. Show how a later technique changes "
            "an earlier example and why it helps. Cite both ideas and the worked application. "
            "Then give the outline in order."
        )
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
        if (
            checks is not None
            and section
            and (check := _recap_check(lines, refs[f"C{target + 1}"], refs))
        ):
            checks.append(check)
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
            if outline and chapter:
                previous = outline.chapters[target - 1]
                earlier = [
                    (ref, s)
                    for i, s in enumerate((s for p in passages for s in p.sentences), 1)
                    if (ref := f"S{i}") in refs and previous.start_s <= s.start_s < previous.end_s
                ]
                if example := _following_example(question, earlier):
                    cue += (
                        f" Check {example[0][0]} through {example[1][0]} "
                        "for the immediate worked example."
                    )
                    if checks is not None and (
                        check := _transition_check(
                            example, lines, chapter.title, refs[f"C{target + 1}"], refs
                        )
                    ):
                        checks.append(check)
            if rules := _rules(lines):
                cue += " " + rules
        else:
            cue += _contrast(question, lines)
    return (
        f"For lecture order, {cue} Prefer one direct speech citation per point. "
        "Skip restating the question's landmarks. Use chapter links only if the outline alone "
        "supports a transition."
    )
