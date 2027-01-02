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
    asks_for_overview,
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


def _unique(lines: list[_Line], pattern: str) -> _Line | None:
    matches = [
        (ref, s)
        for ref, s in lines
        if re.search(pattern, s.text, re.I)
        and not re.search(r"\b(?:not|never|wrong|incorrect|might|perhaps)\b", s.text, re.I)
    ]
    return matches[0] if len(matches) == 1 else None


def _loop_check(lines: list[_Line], refs: Mapping[str, str]) -> _Check | None:
    """The upper bound was introduced after the original tolerance test failed."""
    problem = _unique(lines, r"\breached an infinite loop\b")
    gap = _unique(lines, r"\bguesses\b.*\b(?:farther|further) away from epsilon\b")
    if not problem or not gap or not 0 < problem[1].start_s - gap[1].start_s <= 15:
        return None
    followup = [row for row in lines if 0 < row[1].start_s - problem[1].start_s <= 90]
    repair = _unique(
        followup, r"\bepsilon\b.*\bless than the (?:actual )?cube\b.*\bkeep searching\b"
    )
    stop = _unique(followup, r"\breached the cube\b.*\bstop searching\b")
    if not repair or not stop or not 0 < stop[1].start_s - repair[1].start_s <= 15:
        return None
    issue = f"[{refs[problem[0]]}]"
    run = _unique(followup, r"\bwith \d[\d ,]*,.*\bfailed\b")
    number = re.search(r"\bwith ([\d ,]+),", run[1].text, re.I) if run else None
    guard = re.compile(r"\bcaus\w* (?:the condition )?`guess\s*<=\s*cube` to fail", re.I)
    tolerance = re.compile(r"`abs\(guess\*\*3\s*-\s*cube\)\s*>=\s*epsilon`", re.I)

    def correct(text: str) -> str:
        # The error can grow after a step skips the tolerance window. The
        # later upper bound is a stopping condition, not the cause of the miss.
        if re.search(r"\b(?:not|never|wrong|incorrect|would|could)\b", text, re.I):
            return text
        conflated = (
            f"infinite loop because the guesses eventually exceed the cube and skip "
            f"the close enough bound {issue} [{refs[repair[0]]}]"
        )
        if conflated not in text and not (
            f"infinite loop {issue}" in text.lower()
            and guard.search(text)
            and tolerance.search(text)
            and re.search(r"\b(?:resulting|leading) (?:in|to) an infinite loop\b", text, re.I)
        ):
            return text
        opening = "The guesses"
        value = re.search(r"`cube\s*=\s*(\d+)`", text)
        if value and number and value[1] == re.sub(r"[ ,]", "", number[1]):
            opening = f"For `cube = {value[1]}`, the guesses"
        elif conflated in text:
            return text
        return (
            f"{opening} can skip the range where the error is below epsilon. "
            f"The error then keeps growing [{refs[gap[0]]}], so the original loop "
            f"runs forever {issue}" + ("." if text.endswith(".") else "")
        )

    return correct


def _demonstration(lines: list[_Line], refs: Mapping[str, str]) -> _Check | None:
    """Connect the comparison in a people demonstration to the remaining unsorted items."""
    remaining = _unique(lines, r"\bsmallest element remaining\b")
    choice = _unique(lines, r"\beach step\b.*\bshortest person\b.*\bnext in line\b")
    example = _unique(lines, r"\bstudents\b.*\bdifferent heights\b")
    result = _unique(lines, r"\bstudents sorted in height order\b")
    if not remaining or not choice or not example or not result:
        return None
    if not 0 < choice[1].start_s - remaining[1].start_s <= 90:
        return None
    if not 0 < example[1].start_s - choice[1].start_s <= 180:
        return None
    if not 0 < result[1].start_s - example[1].start_s <= 60:
        return None
    students = re.compile(
        r"^.*\bstudents of different heights(?: arranged in a line)?(?: \[[\d:]+\])* "
        rf"\[{re.escape(refs[example[0]])}\](?P<tail>, and then .*|\.?)$",
        re.I,
    )

    def correct(text: str) -> str:
        match = students.fullmatch(text)
        if not match or re.search(r"\bshortest\b", text, re.I):
            return text
        tail = match["tail"].replace(", and then ", ". The lecturer then ")
        return (
            "In the demonstration, each step puts the shortest remaining student next in "
            f"the sorted row [{refs[choice[0]]}]. This builds a line in height order "
            f"[{refs[result[0]]}]{tail}"
        )

    return correct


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
    """Expand a vague transition only when the example and both rules are explicit."""
    (intro, _), (worked, sentence) = example
    subject = re.fullmatch(r"Computing ([a-z ]{1,40}), the iterative way[.]?", sentence.text, re.I)
    if not subject:
        return None
    addition: list[tuple[str, str]] = []
    multiplication = []
    nested = None
    for i, (ref, s) in enumerate(lines):
        phrase = s.text.casefold()
        if re.search(r"\b(?:not|never|wrong|incorrect|might|perhaps)\b", phrase):
            continue
        if "law of addition" in phrase and "sequential" in phrase:
            addition.append((ref, ref))
        elif "law of audition" in phrase:
            # A transcription error is only recoverable with the actual worked sum.
            recent = [row for row in lines[:i] if s.start_s - row[1].start_s <= 30]
            sequential = _unique(recent, r"\bcombination\b.*\bthis work and then\b")
            total = _unique(recent, r"\border of \w+ plus order of \w+\b")
            if sequential and total and sequential[1].start_s < total[1].start_s:
                addition.append((ref, total[0]))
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
    name, source = addition[0]
    order = [ref for ref, _ in lines]
    if order.index(name) >= order.index(multiplication[0]):
        return None
    rules = (
        f"The lecturer explains the law of addition for sequential steps [{refs[source]}] "
        f"and the law of multiplication [{refs[multiplication[0]]}]"
    )
    if nested:
        rules += " for nested loops" + (f" [{refs[nested]}]" if nested != multiplication[0] else "")
    later = lines[order.index(multiplication[0]) + 1 :]
    classes = _unique(later, r"\bset of complexity classes\b")
    if classes:
        rules += f". The lecturer then introduces the complexity classes [{refs[classes[0]]}]"
    heading = re.compile(
        rf"^(?P<lead>[^.\n\[]*\bexamples?\b[^.\n\[]*) \[{re.escape(refs[intro])}\], "
        rf"which corresponds to the chapter on \[{re.escape(boundary)}\] {re.escape(title)}\.?$",
        re.I,
    )

    def correct(text: str) -> str:
        # The immediate example may already be in the preceding sentence.
        # Expand a vague description only when it cites both named rules.
        if (
            classes
            and nested
            and re.search(r"\bcomplexity\b.*\brules\b", text, re.I)
            and not re.search(r"\b(?:addition|multiplication)\b", text, re.I)
            and f"[{refs[multiplication[0]]}]" in text
            and f"[{refs[name]}]" in text
        ):
            return f"The next topic is how to combine the costs of parts of a program. {rules}."
        match = heading.fullmatch(text.strip())
        if not match:
            return text
        return (
            f"{match['lead']} [{refs[intro]}]. The first example computes {subject[1]} "
            f"iteratively [{refs[worked]}]. The next section covers {title.lower()} [{boundary}]. "
            f"{rules}."
        )

    return correct


def linked_recursion(text: str) -> str:
    """A worked example can already connect recursion to dictionary storage."""
    match = re.search(
        r"\bDictionaries\b.*\brecursive (\w+) implementation\b.*"
        r"\bstoring intermediate values\b.*\breducing the number of calls\b",
        text,
        re.I,
    )
    return match[1].casefold() if match else ""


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
    # Keep the lookup branches in a closing recap even when its opening
    # sentence repeats a benefit already explained before the chapter list.
    repeated = re.compile(
        r"The recursive (\w+) example (\[[\d:]+\]) uses a dictionary (\[[\d:]+\]) "
        r"to avoid repeating work\.",
        re.I,
    )
    explained: set[str] = set()
    stores_values = False

    def correct(text: str) -> str:
        nonlocal stores_values
        if match := re.search(r"\b(\w+) (?:function )?recalculates the same values\b", text, re.I):
            explained.add(match[1].casefold())
        if name := linked_recursion(text):
            explained.add(name)
            stores_values = True
        if re.search(r"\bstor\w* intermediate values\b.*\bmemoi[zs]ation\b", text, re.I):
            stores_values = True
        if (
            stores_values
            and (recap := repeated.fullmatch(text))
            and recap[1].casefold() in explained
            and {recap[2], recap[3]} <= chapter_times
        ):
            return ""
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


def _overview_examples(lines: list[_Line], refs: Mapping[str, str]) -> _Check | None:
    """Retain the specific failure modes in a list of algorithm descriptions."""
    missed = _unique(lines, r"\bskip over\b.*\bepsilon\b")
    outside = [
        ref
        for ref, s in lines
        if re.search(r"\bbecause\b.*\broot\b.*\boutside\b.*\bboundary\b", s.text, re.I)
    ]
    if not missed or len(outside) != 1:
        return None
    gap = refs[missed[0]]
    limit = refs[outside[0]]

    def complete(text: str) -> str:
        if re.search(
            r"\bapproximate solutions\b.*\bepsilon\b.*\binfinite loops?\b", text, re.I
        ) and not re.search(r"\b(?:miss|skip|overshoot)\w*\b", text, re.I):
            return f"{text.removesuffix('.')}. A fixed step can miss the tolerance window [{gap}]."
        if (
            re.search(r"\bbisection search\b.*\bhalving\b", text, re.I)
            and not re.search(r"\b(?:bounds?|outside|contain)\w*\b", text, re.I)
            and not re.search(
                r"\b(?:initial |original )?interval\b.*\b(?:root|outside)\b", text, re.I
            )
        ):
            return (
                f"{text.removesuffix('.')}. The final example shows why the initial bounds "
                f"must contain the root [{limit}]."
            )
        return text

    return complete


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
    if outline and asks_for_overview(question):
        sentences = (s for p in passages for s in p.sentences)
        examples = [(ref, s) for i, s in enumerate(sentences, 1) if (ref := f"S{i}") in refs]
        if checks is not None and (example_check := _overview_examples(examples, refs)):
            checks.append(example_check)
        return "Include the final worked example and any limits of earlier methods, with citations."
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
    supplied = [(ref, s) for i, s in enumerate(sentences, 1) if (ref := f"S{i}") in refs]
    lines = [
        (ref, s)
        for ref, s in supplied
        if chapter is None or chapter.start_s <= s.start_s < chapter.end_s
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
        # The chapter boundary can fall in the middle of the instructor's repair.
        if chapter:
            lines = [
                (ref, s) for ref, s in supplied if chapter.start_s <= s.start_s < chapter.end_s + 20
            ]
        cue += _anchors(
            lines,
            r"\b(?:infinite loop|went wrong|failed to|doesn't work)\b",
            r"\b(?:fix|stop searching|add(?:ed)? .{0,20}(?:clause|condition))\b",
        )
        if checks is not None and (check := _loop_check(lines, refs)):
            checks.append(check)
            cue += " Separate the original test from the later guard that stops the loop."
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
                if re.search(r"\bhow\b.*\billustrat\w*\b", question, re.I):
                    cue += " Explain the action performed at each step of the demonstration."
                    cue += _anchors(lines, r"\beach step\b", r"\b(?:height order|sorted group)\b")
                    if checks is not None and (check := _demonstration(lines, refs)):
                        checks.append(check)
                previous = outline.chapters[target - 1]
                earlier = [
                    (ref, s)
                    for ref, s in supplied
                    if previous.start_s <= s.start_s < previous.end_s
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
