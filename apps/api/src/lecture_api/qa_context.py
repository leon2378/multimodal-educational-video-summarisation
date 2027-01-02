"""Supplement single-lecture search with a few actual timeline neighbours."""

import re
import uuid
from bisect import bisect_left
from collections.abc import Sequence
from itertools import pairwise

from sqlalchemy import and_, select
from sqlalchemy.ext.asyncio import AsyncSession

from lecture_core.models import SlideRow, TimelineSegmentRow
from lecture_core.qa import (
    Outline,
    asks_after_completion,
    asks_for_closing_topic,
    asks_for_final_introduction,
    asks_for_interval,
    asks_for_overview,
    asks_for_setup,
    asks_for_synthesis,
    asks_for_transition,
)
from lecture_rag.chunks import chapter_at
from lecture_rag.index import Hit

# A reference to the last element of a list needn't be about the end of the lecture.
_TOPIC = r"(?:topic|subject|section|chapter|example|algorithm|method|discussion|part)\b"
_END = re.compile(rf"\b(?:(?:last|final|closing) {_TOPIC}|at the end\b|wraps? up\b)", re.I)
_START = re.compile(rf"\b(?:(?:first|opening) {_TOPIC}|at the beginning\b)", re.I)
_AFTER = re.compile(r"\b(?:after|follows|comes next|moves? on to)\b", re.I)
_COMPARISON = re.compile(
    r"\b(?:compar(?:e|es|ed|ing|isons?)|contrast|versus|vs|differ(?:s|ences?)?|both)\b", re.I
)
_OPEN_EXPLANATION = re.compile(
    r"\b(?:expression|equation|inequality|formula|comparison|condition|rule)"
    # The slide can change between the adverb and the verb, even when
    # the transcript sentence shown to the model includes both.
    r"\s+(?:(?:basically|simply|really)(?=\s*$)|"
    r"(?:(?:basically|simply|really)\s+)?(?:says?|means?|tells us|is|shows?)"
    r"(?:\s+that)?[,.:…-]*)\s*$",
    re.I,
)


def ranked_limit(query: str, limit: int) -> int:
    """Reserve two context slots for deeper matches when evidence can be far apart."""
    # An explanation of a failed example can be several slides after its initialization.
    return (
        limit + 2 if limit > 0 and (_COMPARISON.search(query) or asks_for_setup(query)) else limit
    )


def _navigation_positions(
    query: str, starts: list[float], anchors: list[int], outline: Outline, target: int
) -> list[int]:
    chapter = outline.chapters[target]
    first = bisect_left(starts, chapter.start_s)
    end = bisect_left(starts, chapter.end_s)
    if first >= end:
        return []
    size = end - first
    if asks_for_synthesis(query):
        # Keep the closing application and its setup beside the overview.
        return [*range(max(first, end - 2), end), first, first + size // 2]
    if asks_for_overview(query):
        # A general search for a summary often retrieves only the introduction.
        # Preserve the conclusion and a worked example from the preceding topic.
        positions = [end - 1, max(first, end - 2)]
        # A longer closing chapter can introduce the rule several slides before
        # its counterexample. Keep an interior sample as well as the conclusion.
        if size >= 7:
            positions.append(first + 2 * size // 3)
        if target > 0:
            previous = bisect_left(starts, outline.chapters[target - 1].start_s)
            if first > previous:
                middle = previous + (first - previous) // 2
                later = min(middle + 1, first - 1)
                positions.extend([later, middle] if size >= 7 else [middle, later])
        return [*positions, first, first + size // 2]
    if asks_for_final_introduction(query):
        # The exercise can occupy several passages before the worked application.
        return [
            i
            for i in (first, first + 1, first + size // 3, first + 2 * size // 3, end - 1)
            if i < end
        ]
    if asks_for_interval(query):
        return [
            i
            for i in (first, first + 1, first + size // 2, first + 2 * size // 3, end - 1)
            if i < end
        ]
    if asks_after_completion(query) and outline.is_closing_review(target):
        # A chapter may already start with the spoken recap. Keep its opening,
        # the lesson in the middle and the end before adding a second lead-in.
        return [
            i for i in (first, first + size // 2, end - 2, end - 1, first + 1) if first <= i < end
        ]
    if asks_for_closing_topic(query):
        if re.search(r"\brevisits?\b", query, re.I):
            return [*range(max(first, end - 3), end), first]
        return [i for i in (end - 2, end - 1, first, first + 1) if first <= i < end]
    candidates = list(range(first, min(first + 4, end)))
    if (topic := outline.transition_from(query)) is not None:
        current = outline.chapters[topic]
        anchor = next((i for i in anchors if current.start_s <= starts[i] < current.end_s), None)
        if anchor is not None and anchor + 1 < first:
            candidates.append(anchor + 1)
    return candidates


def context_ids(
    query: str,
    matches: Sequence[str],
    timeline: Sequence[tuple[str, float]],
    outline: Outline | None,
    *,
    target: int | None = None,
) -> list[str]:
    """Choose at most four extra segments, without duplicating a ranked hit."""
    positions = {key: i for i, (key, _) in enumerate(timeline)}
    anchors = [positions[key] for key in matches if key in positions]
    if not anchors:
        return []
    first = anchors[0]
    n = len(timeline)
    chapters = outline.chapters if outline else []
    starts = [start for _, start in timeline]
    if target is None and outline:
        target = outline.navigation_chapter(query)
    if outline and target is not None:
        candidates = _navigation_positions(query, starts, anchors, outline, target)
        return list(dict.fromkeys(timeline[i][0] for i in candidates if i not in anchors))[:4]
    if _END.search(query):
        # The final subject can be introduced well before the closing remarks.
        intro = bisect_left(starts, chapters[-1].start_s) if chapters else n - 4
        candidates = [n - 2, n - 1, intro, intro + 1, n - 3, n - 4]
    elif _START.search(query):
        candidates = [0, 1, 2, 3]
    elif _AFTER.search(query):
        candidates = [first + 1, first + 2]
        following = next((c for c in chapters if c.start_s > starts[first]), None)
        if following:
            boundary = bisect_left(starts, following.start_s)
            # A worked example may continue the current topic. For lecture navigation
            # give the next chapter a slot before a second example consumes the budget.
            candidates.insert(1 if asks_for_transition(query) else 2, boundary)
            candidates.append(boundary + 1)
        candidates.extend(i + 1 for i in anchors[1:3])
    elif asks_for_setup(query):
        # A counterexample can outrank the setup. Look before both top matches.
        candidates = [i - 1 for i in anchors[:2]] + [i + 1 for i in anchors[:3]]
    elif re.search(r"\b(?:interrupt\w*|ctrl\s*[+-]\s*c|stop(?:ped)? the run)\b", query, re.I):
        # An interrupted demo often switches slides before explaining the cause.
        candidates = [first - 1, first + 1, first + 2, first + 3]
    else:
        # A definition may precede the best example. Conclusions often follow it.
        candidates = [first - 1, first + 1, *(i + 1 for i in anchors[1:3])]
    extras = []
    for i in candidates:
        if 0 <= i < n and i not in anchors and timeline[i][0] not in extras:
            extras.append(timeline[i][0])
    return extras[:4]


def _prioritise_navigation(
    query: str,
    hits: list[Hit],
    outline: Outline | None,
    target: int | None,
    timeline: Sequence[tuple[str, float]],
) -> list[Hit]:
    """Keep the best search result and protect both sides of a named transition
    from being lost when fitting cuts off the tail of the ranked list.
    """
    if not outline or target is None:
        return hits
    priority = [hits[0]]
    if (topic := outline.transition_from(query)) is not None:
        current = outline.chapters[topic]
        for hit in hits:
            if current.start_s <= hit.start_s < current.end_s:
                priority.append(hit)
                break
    # Keep samples spread across the chapter, including any already ranked.
    starts = [at for _, at in timeline]
    sampled = _navigation_positions(query, starts, [], outline, target)
    by_id = {h.segment_id: h for h in hits}
    keys = dict.fromkeys(timeline[i][0] for i in sampled if timeline[i][0] in by_id)
    priority.extend(by_id[key] for key in list(keys)[:5])
    return list({hit.segment_id: hit for hit in priority + hits}.values())


def _comparison_pair(
    query: str, hits: list[Hit], timeline: Sequence[tuple[str, float]]
) -> tuple[str, str] | None:
    if not _COMPARISON.search(query) or asks_for_transition(query):
        return None
    following = {left[0]: right[0] for left, right in pairwise(timeline)}
    for hit in hits:
        if hit.segment_id in following and _OPEN_EXPLANATION.search(hit.transcript):
            return hit.segment_id, following[hit.segment_id]
    return None


_INITIAL_BOUNDS = re.compile(
    r"\b(?:low|lower)\b[^.!?]{0,60}\b(?:zero|\d+)\b[^.!?]{0,36}"
    r"\b(?:high|upper)\b[^.!?]{0,64}",
    re.I,
)


def _prioritise_setup(query: str, hits: list[Hit]) -> list[Hit]:
    """Keep the rule behind a worked example within the three guaranteed passages."""
    if not asks_for_setup(query):
        return hits
    candidates = [
        hit
        for hit in hits
        if any(
            not re.search(r"\bthis one\b", match[0], re.I)
            for match in _INITIAL_BOUNDS.finditer(hit.transcript)
        )
    ]
    if len(candidates) != 1 or candidates[0] in hits[:3]:
        return hits
    setup = candidates[0]
    return [*hits[:2], setup, *(h for h in hits[2:] if h.segment_id != setup.segment_id)]


def _prioritise_pair(hits: list[Hit], pair: tuple[str, str] | None) -> list[Hit]:
    by_id = {h.segment_id: h for h in hits}
    if not pair or not all(key in by_id for key in pair):
        return hits
    priority = [*hits[:3], *(by_id[key] for key in pair)]
    return list({h.segment_id: h for h in priority + hits}.values())


async def with_context(
    session: AsyncSession,
    lecture_id: uuid.UUID,
    query: str,
    hits: list[Hit],
    outline: Outline | None,
) -> list[Hit]:
    """Fetch only the selected neighbours' text, scoped to the authorised lecture."""
    if not hits:
        return hits
    segment = TimelineSegmentRow
    rows = await session.execute(
        select(segment.segment_id, segment.start_s)
        .where(segment.lecture_id == lecture_id)
        .order_by(segment.index)
    )
    timeline = [(key, start) for key, start in rows]
    target = (
        outline.navigation_chapter(query, [(h.start_s, h.transcript) for h in hits])
        if outline
        else None
    )
    extra = context_ids(query, [hit.segment_id for hit in hits], timeline, outline, target=target)
    # A lower-ranked match may end mid-explanation at a slide change. Reserve
    # one of the four neighbour slots and keep the pair together during fitting.
    pair = _comparison_pair(query, hits, timeline)
    if pair and pair[1] not in {h.segment_id for h in hits}:
        extra = list(dict.fromkeys([pair[1], *extra]))[:4]
    if not extra:
        return _prioritise_navigation(
            query, _prioritise_pair(_prioritise_setup(query, hits), pair), outline, target, timeline
        )
    found = await session.execute(
        select(segment, SlideRow.title)
        .outerjoin(
            SlideRow,
            and_(SlideRow.lecture_id == segment.lecture_id, SlideRow.slide_id == segment.slide_id),
        )
        .where(segment.lecture_id == lecture_id, segment.segment_id.in_(extra))
    )
    neighbours = {
        row.segment_id: Hit(
            lecture_id=lecture_id,
            segment_id=row.segment_id,
            start_s=row.start_s,
            end_s=row.end_s,
            slide_id=row.slide_id,
            slide_title=title,
            chapter=chapter_at(outline.chapters, row.start_s) if outline else None,
            transcript=row.transcript,
            text=row.transcript,
            score=0.0,  # Included for chronology, without a search score.
        )
        for row, title in found
    }
    combined = hits + [neighbours[key] for key in extra if key in neighbours]
    return _prioritise_navigation(
        query, _prioritise_pair(_prioritise_setup(query, combined), pair), outline, target, timeline
    )
