"""Slide-change detection from sampled frames.

Lecture recordings cut between the slides and a camera on the lecturer, so each frame is first
classified as slide or camera. Only slide frames can change the current slide, and camera shots
in between belong to whichever slide was last shown.

The classifier is a brightness heuristic that works for light slide themes (MIT OCW's are white
on a dark lecture hall). The Phase 5 detector replaces it with a model that also crops the slide
and masks the presenter.

For decks with a fixed template, title_changes also checks for replaced text near the top.
It is opt-in because a moving lecturer can look like changing text.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from lecture_core.timeline import SlideSpan


@dataclass(frozen=True)
class DetectorConfig:
    # A pixel this bright (0-255) counts as slide background.
    bright_level: int = 200
    # A frame whose centre is at least this share bright is a slide. On MIT OCW lectures slides
    # measure above 0.7 and camera shots below 0.1.
    slide_bright_share: float = 0.5
    # Share of hash bits that must differ for a frame to be a different slide.
    change_share: float = 0.12
    # A new slide must hold for this many consecutive slide samples, which drops transitions.
    min_stable_samples: int = 2
    # A new slide this close to an earlier one is that slide shown again.
    revisit_share: float = 0.06
    title_changes: bool = False


@dataclass
class DetectedSlide:
    id: int
    image: Image.Image
    first_seen_s: float
    hash: np.ndarray = field(repr=False)


@dataclass
class Detection[T]:
    slides: list[T]
    spans: list[SlideSpan]
    # Share of samples that showed a slide rather than the camera.
    slide_share: float


def is_slide(gray: np.ndarray, config: DetectorConfig) -> bool:
    height, width = gray.shape
    centre = gray[height // 8 : height - height // 8, width // 6 : width - width // 6]
    if not centre.size:
        return False
    bright = np.count_nonzero(centre > config.bright_level)
    return bool(bright / centre.size >= config.slide_bright_share)


def difference_hash(gray: np.ndarray, size: int = 16) -> np.ndarray:
    """256-bit dHash: is each pixel brighter than its right-hand neighbour, on a 17x16
    thumbnail. Robust to compression noise and small brightness shifts, but sensitive to
    text changes, which is what separates two slides that share a template."""
    thumbnail = Image.fromarray(gray).resize((size + 1, size), Image.Resampling.LANCZOS)
    pixels = np.asarray(thumbnail, dtype=np.int16)
    return (pixels[:, 1:] > pixels[:, :-1]).flatten()


def distance(a: np.ndarray, b: np.ndarray) -> float:
    """Share of hash bits that differ."""
    return float(np.count_nonzero(a != b)) / a.size


@dataclass
class _Signature:
    hash: np.ndarray
    title: np.ndarray | None

    def matches(self, other: "_Signature", threshold: float) -> bool:
        if distance(self.hash, other.hash) >= threshold:
            return False
        if self.title is None or other.title is None:
            return True
        # A reveal only adds ink. Require both a deletion and an addition.
        old, new = self.title, other.title
        changed = min(np.count_nonzero(old & ~new), np.count_nonzero(new & ~old))
        return bool(changed < 0.012 * old.size)


@dataclass
class _Slide:
    signature: _Signature
    first_s: float
    samples: int = 1


def _title(image: Image.Image) -> np.ndarray:
    width, height = image.size
    band = image.crop((width // 10, height // 20, width * 9 // 10, height // 4))
    return np.asarray(band.convert("L").resize((160, 32), Image.Resampling.BOX)) < 155


def detect_slides(
    frames: Iterable[tuple[float, Image.Image]],
    duration_s: float,
    config: DetectorConfig | None = None,
) -> Detection[DetectedSlide]:
    """Keep the original pixels for callers that need the full deck in memory."""
    return detect_slides_to(frames, duration_s, config or DetectorConfig(), lambda slide: slide)


def detect_slides_to[T](
    frames: Iterable[tuple[float, Image.Image]],
    duration_s: float,
    config: DetectorConfig,
    save: Callable[[DetectedSlide], T],
) -> Detection[T]:
    """Save the last frame of each stable span. Revisits replace the same slide ID.

    Only the active slide needs its original pixels. Match revisits against the latest
    raw hash and title mask, even when the caller saves a lossy image.
    """
    slides: dict[int, T] = {}
    seen: list[_Slide] = []
    spans: list[SlideSpan] = []
    current: DetectedSlide | None = None
    candidate: _Slide | None = None
    samples = slide_samples = 0

    for time_s, image in frames:
        samples += 1
        gray = np.asarray(image.convert("L"))
        if not is_slide(gray, config):
            continue
        slide_samples += 1
        signature = _Signature(
            difference_hash(gray), _title(image) if config.title_changes else None
        )

        if current is not None and signature.matches(
            seen[current.id].signature, config.change_share
        ):
            # Same slide, perhaps with another bullet revealed: keep the most complete frame.
            current.image, current.hash = image, signature.hash
            seen[current.id].signature = signature
            candidate = None
            continue

        if candidate is not None and signature.matches(candidate.signature, config.change_share):
            candidate.samples += 1
            candidate.signature = signature
        else:
            candidate = _Slide(signature, time_s)

        if candidate.samples >= config.min_stable_samples:
            if current is not None:
                slides[current.id] = save(current)
                spans[-1].end_s = candidate.first_s
            current = _accept(candidate, image, seen, config)
            spans.append(
                SlideSpan(slide_id=current.id, start_s=candidate.first_s, end_s=duration_s)
            )
            candidate = None

    if current is not None:
        slides[current.id] = save(current)
    return Detection(
        slides=list(slides.values()),
        spans=spans,
        slide_share=slide_samples / samples if samples else 0.0,
    )


def _accept(
    candidate: _Slide,
    image: Image.Image,
    seen: list[_Slide],
    config: DetectorConfig,
) -> DetectedSlide:
    for slide_id, earlier in enumerate(seen):
        if candidate.signature.matches(earlier.signature, config.revisit_share):
            earlier.signature = candidate.signature
            return DetectedSlide(slide_id, image, earlier.first_s, candidate.signature.hash)
    seen.append(candidate)
    return DetectedSlide(len(seen) - 1, image, candidate.first_s, candidate.signature.hash)
