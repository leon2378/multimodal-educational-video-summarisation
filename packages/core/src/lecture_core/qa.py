"""Questions about a lecture or a course, answered from retrieved passages (docs/blueprint.md,
section 5).

An answer cites the lecture as [mm:ss], copying the time of the sentence it draws on from the
passages it was given. Across a course, each lecture gets a label and citations name it:
[L2 12:34]. Every citation is then checked against the passages: one that points outside them
wasn't grounded in anything retrieved.

Search finds passages by meaning, so it can't answer a question about a lecture's order, like
its last topic: "last" has no meaning to match, and the passages it finds tend to be the
introduction, which previews everything. So an answer about one lecture also gets the
lecture's outline, its chapters with their start times, and a citation of a chapter's start is
grounded too.
"""

import re
import uuid
from collections.abc import Mapping, Sequence

from pydantic import BaseModel

from lecture_core.notes import Chapter, parse_timestamp
from lecture_core.timeline import SlideReading

# [mm:ss] or [h:mm:ss], as format_timestamp writes them, optionally after a lecture label, or
# several in one bracket, which models sometimes write despite being asked not to:
# [12:34, 12:50] or [L1 12:34, L2 03:10]. A time without a label takes the one before it.
_ITEM = r"(?:L\d+\s+)?\d{1,3}:\d{2}(?::\d{2})?"
_CITATION = re.compile(rf"\[({_ITEM}(?:\s*[,;]\s*{_ITEM})*)\]")
_SEPARATOR = re.compile(r"\s*[,;]\s*")
_LABELLED = re.compile(r"(?:(L\d+)\s+)?(\S+)")
# Timestamps are shown rounded down to the second.
_TOLERANCE_S = 1.0


class Sentence(BaseModel):
    start_s: float
    text: str


class Passage(BaseModel):
    """One retrieved timeline segment, as the model sees it."""

    lecture_id: uuid.UUID
    segment_id: str
    start_s: float
    end_s: float
    chapter: str | None
    slide: SlideReading | None
    sentences: list[Sentence]
    # In an answer across a course: the lecture's title and its label there, e.g. "L2".
    lecture_title: str | None = None
    label: str | None = None


def asks_for_transition(question: str) -> bool:
    return bool(
        re.search(r"\b(?:after|follows|comes next|moves? on to)\b", question, re.I)
        and re.search(
            r"\b(?:lecture|chapter|section|topic|moves? on to|discuss(?:es)?|"
            r"(?:method|algorithm) (?:comes after|follows))\b",
            question,
            re.I,
        )
    )


def asks_for_final_introduction(question: str) -> bool:
    return bool(
        re.search(r"\b(?:last|final) (?:topic|method|algorithm|chapter|section)\b", question, re.I)
        and re.search(r"\b(?:introduc\w+|illustrat\w+|presented)\b", question, re.I)
    )


def asks_for_closing_topic(question: str) -> bool:
    return bool(
        re.search(r"\b(?:last|final|closing) (?:topic|subject|section|chapter)\b", question, re.I)
        or re.search(r"\b(?:lecture|lecturer)\b.*\brevisits? at the end\b", question, re.I)
    )


_BETWEEN = re.compile(
    r"\b(?:cover|discuss|present|teach)(?:s|es|ed)? between (.+?) and (.+?)[?.]*$", re.I
)
_INTRODUCE = re.compile(r"\b(?:lecture|lecturer) (?:first )?introduces? (.+?)[?.]*$", re.I)


def asks_for_interval(question: str) -> bool:
    return bool(_BETWEEN.search(question))


def asks_for_introduction(question: str) -> bool:
    return asks_for_transition(question) and bool(_INTRODUCE.search(question))


def asks_for_setup(question: str) -> bool:
    return bool(
        re.search(
            r"\b(?:initial|original|starting) (?:search )?"
            r"(?:bounds?|boundaries|boundary|interval|range|values?|conditions?|limits?)\b",
            question,
            re.I,
        )
    )


class Outline(BaseModel):
    """A lecture's summary and its chapters in order, each with its own summary, from its study
    notes: what a question about the whole lecture, or its order, is answered from."""

    lecture_id: uuid.UUID
    summary: str = ""
    chapters: list[Chapter]

    def transition_from(self, question: str) -> int | None:
        """Index of a uniquely named topic with a successor, for lecture navigation."""
        if not asks_for_transition(question) or asks_for_introduction(question):
            return None
        parts = re.split(r"\b(?:after|follows)\s+", question, flags=re.I)
        if len(parts) != 2:
            return None
        topic = re.split(r",\s*(?:and )?(?:how|why|what)\b", parts[1], flags=re.I)[0]
        return self._title_match(topic, minimum_words=2, needs_successor=True)

    def navigation_chapter(self, question: str) -> int | None:
        """Locate a requested chapter, rather than a preview matching the same terms."""
        if self.chapters and (
            asks_for_final_introduction(question) or asks_for_closing_topic(question)
        ):
            return len(self.chapters) - 1
        if asks_for_introduction(question) and (intro := _INTRODUCE.search(question)):
            return self._title_match(intro[1])
        if interval := _BETWEEN.search(question):
            left, right = (self._title_match(name) for name in interval.groups())
            if left is not None and right == left + 2:
                return left + 1
            return None
        topic = self.transition_from(question)
        return topic + 1 if topic is not None else None

    def _title_match(
        self, topic: str, minimum_words: int = 1, needs_successor: bool = False
    ) -> int | None:
        words = re.findall(r"\w+", topic.casefold())
        if words and words[0] in {"explaining", "introducing", "discussing", "covering"}:
            words = words[1:]
        if words and words[0] == "the":
            words = words[1:]
        if len(words) < minimum_words:
            return None
        phrase = " " + " ".join(words) + " "
        matches = [
            i
            for i, chapter in enumerate(self.chapters)
            if phrase in " " + " ".join(re.findall(r"\w+", chapter.title.casefold())) + " "
        ]
        if len(matches) != 1 or (needs_successor and matches[0] + 1 == len(self.chapters)):
            return None
        return matches[0]


class Citation(BaseModel):
    label: str
    at_s: float
    # The passage it points into. A citation of a chapter's start in the outline has the
    # lecture but no segment; one that points at neither has neither and isn't valid.
    lecture_id: uuid.UUID | None
    segment_id: str | None
    valid: bool


class ChatTurn(BaseModel):
    question: str
    answer: str


def label_lectures(
    passages: Sequence[Passage], titles: Mapping[uuid.UUID, str], numbers: Mapping[uuid.UUID, int]
) -> list[Passage]:
    """Label each lecture by its number in the course, as the course page numbers them: L3 is
    the third lecture listed there. Numbered in the order the passages mentioned them, L2 had
    been the second lecture cited, which the course page calls something else."""
    return [
        p.model_copy(
            update={"label": f"L{numbers[p.lecture_id]}", "lecture_title": titles.get(p.lecture_id)}
        )
        for p in passages
    ]


def find_citations(
    answer: str, passages: Sequence[Passage], outline: Outline | None = None
) -> list[Citation]:
    """Each distinct citation in the answer, in order, checked against the passages and the
    starts of the outline's chapters."""
    citations: dict[str, Citation] = {}
    for match in _CITATION.finditer(answer):
        lecture: str | None = None
        for item in _SEPARATOR.split(match.group(1)):
            parts = _LABELLED.fullmatch(item)
            if parts is None:
                continue
            lecture = parts.group(1) or lecture
            time = parts.group(2)
            label = f"[{lecture} {time}]" if lecture else f"[{time}]"
            if label in citations:
                continue
            try:
                at_s = parse_timestamp(time)
            except ValueError:
                continue
            matches = [
                p
                for p in passages
                if (lecture is None or p.label == lecture)
                and p.start_s - _TOLERANCE_S <= at_s <= p.end_s + _TOLERANCE_S
            ]
            # A bare time can fall in two lectures. Retrieval order can't decide which one
            # the answer meant. Overlapping segments of one lecture still point to one video.
            passage = matches[0] if len({p.lecture_id for p in matches}) == 1 else None
            lecture_id: uuid.UUID | None = None
            if passage is not None:
                lecture_id = passage.lecture_id
            elif (
                not matches
                and lecture is None
                and outline is not None
                and any(abs(c.start_s - at_s) <= _TOLERANCE_S for c in outline.chapters)
            ):
                lecture_id = outline.lecture_id
            citations[label] = Citation(
                label=label,
                at_s=at_s,
                lecture_id=lecture_id,
                segment_id=passage.segment_id if passage else None,
                valid=lecture_id is not None,
            )
    return list(citations.values())
