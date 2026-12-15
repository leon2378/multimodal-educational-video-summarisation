"""Build the timeline: align what was said with the slide on screen (blueprint section 4)."""

from bisect import bisect_right
from collections.abc import Iterator
from dataclasses import dataclass, field
from operator import attrgetter

from lecture_core.timeline import (
    SlideDeck,
    SlideReading,
    SlideSpan,
    Timeline,
    TimelineSegment,
    Transcript,
    TranscriptSegment,
    Word,
)


@dataclass
class _Group:
    span: SlideSpan | None
    speech: list[TranscriptSegment] = field(default_factory=list)


def build_timeline(
    transcript: Transcript,
    deck: SlideDeck,
    readings: list[SlideReading],
    max_segment_s: float = 90.0,
) -> Timeline:
    """One timeline segment per slide span, split at speech boundaries when it runs past
    `max_segment_s`, so every citation points at a short stretch of the lecture. Speech before
    the first slide gets segments with no slide."""
    groups: list[_Group] = []
    for span, speech in _aligned_speech(transcript, deck.spans):
        last = groups[-1] if groups else None
        if (
            last is not None
            and last.span is span
            and speech.end_s - last.speech[0].start_s <= max_segment_s
        ):
            last.speech.append(speech)
        else:
            groups.append(_Group(span, [speech]))

    segments = [
        TimelineSegment(
            id=f"s{index:03d}",
            start_s=group.speech[0].start_s,
            end_s=group.speech[-1].end_s,
            transcript=" ".join(s.text for s in group.speech),
            slide_id=group.span.slide_id if group.span else None,
            words=[word for s in group.speech for word in s.words],
        )
        for index, group in enumerate(groups)
    ]
    return Timeline(duration_s=transcript.duration_s, segments=segments, slides=readings)


def _span_at(time_s: float, spans: list[SlideSpan]) -> SlideSpan | None:
    # The detector emits non-overlapping spans in time order, including slide revisits.
    index = bisect_right(spans, time_s, key=attrgetter("start_s")) - 1
    if index >= 0 and time_s < spans[index].end_s:
        return spans[index]
    return None


def _aligned_speech(
    transcript: Transcript, spans: list[SlideSpan]
) -> Iterator[tuple[SlideSpan | None, TranscriptSegment]]:
    """Split a speech window at slide changes only when word times cover all its text."""
    for speech in transcript.segments:
        words = speech.words
        if len(words) < 2 or " ".join(w.text for w in words).split() != speech.text.split():
            yield _span_at((speech.start_s + speech.end_s) / 2, spans), speech
            continue
        start = 0
        span = _span_at((words[0].start_s + words[0].end_s) / 2, spans)
        for i, word in enumerate(words[1:], 1):
            current = _span_at((word.start_s + word.end_s) / 2, spans)
            if current is not span:
                yield span, _join(words[start:i])
                start, span = i, current
        yield span, _join(words[start:]) if start else speech


_SENTENCE_END = (".", "?", "!")
_CLOSERS = "\"')]"


def split_sentences(segment: TranscriptSegment, max_words: int = 40) -> list[TranscriptSegment]:
    """Split one speech segment into sentences, using its word timings.

    Batched speech recognition returns segments of up to about 30 seconds, too coarse for a
    transcript that follows playback line by line. A run-on sentence is also cut at `max_words`.
    """
    if not segment.words:
        return [segment]
    sentences: list[TranscriptSegment] = []
    current: list[Word] = []
    for word in segment.words:
        current.append(word)
        if word.text.rstrip(_CLOSERS).endswith(_SENTENCE_END) or len(current) >= max_words:
            sentences.append(_join(current))
            current = []
    if current:
        sentences.append(_join(current))
    return sentences


def _join(words: list[Word]) -> TranscriptSegment:
    return TranscriptSegment(
        start_s=words[0].start_s,
        end_s=words[-1].end_s,
        text=" ".join(word.text for word in words),
        words=words,
    )
