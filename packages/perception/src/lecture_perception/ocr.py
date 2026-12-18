"""OCR for slides, and the rule that decides which slides still need the vision LLM.

RapidOCR runs PP-OCRv6 models on ONNX Runtime, on the CPU (about half a second a slide at
480x360). On MIT 6.0001 Lecture 10 it recovers slide text as well as the vision LLM does (word
F1 0.82 against the slide PDF, vs 0.80), tables included. What it can't give is a description
of a plot or diagram, LaTeX, or the lecturer's annotations told apart from the slide text. So a
slide goes to the vision LLM when it shows something besides text:

- ink outside the text lines, beyond what every slide in the deck has (the template's bands and
  rules): plots, diagrams, tables drawn with lines, marks;
- text lines at an angle: annotations written over the slide;
- text side by side on several lines: a table, or code with notes beside it, which OCR reads a
  line at a time, across both, so the two come out interleaved;
- low OCR confidence, or almost no text (a picture).

The Phase 5 detector replaces the ink measure with boxes for figures, tables and equations.
"""

import math
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from importlib.metadata import version
from itertools import pairwise

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from pydantic import BaseModel
from rapidocr import RapidOCR
from rapidocr.utils.output import RapidOCROutput

from lecture_core.timeline import SlideReading

from .gutter import strip_line_numbers

Point = tuple[float, float]


class OcrLine(BaseModel):
    text: str
    score: float
    # Corners clockwise from the top left, in pixels.
    box: list[Point]

    @property
    def top(self) -> float:
        return min(y for _, y in self.box)

    @property
    def left(self) -> float:
        return min(x for x, _ in self.box)

    @property
    def right(self) -> float:
        return max(x for x, _ in self.box)

    @property
    def height(self) -> float:
        (x0, y0), (x1, y1), (x2, y2), (x3, y3) = self.box
        return (math.dist((x0, y0), (x3, y3)) + math.dist((x1, y1), (x2, y2))) / 2

    @property
    def angle(self) -> float:
        """Degrees from horizontal, along the line's top edge."""
        (x0, y0), (x1, y1) = self.box[0], self.box[1]
        return math.degrees(math.atan2(y1 - y0, x1 - x0))


class SlideOcr(BaseModel):
    slide_id: int
    lines: list[OcrLine]
    # The slide within the frame (left, top, right, bottom): the frame can have bars beside it.
    area: tuple[int, int, int, int]
    # Share of the slide that's ink but not text: figures, but also the template's decoration.
    ink_outside_text: float


class DeckOcr(BaseModel):
    slides: list[SlideOcr]
    model: str


class SlideOCR:
    """RapidOCR with its bundled PP-OCRv6 models, loaded on first use."""

    def __init__(self) -> None:
        self._engine: RapidOCR | None = None

    @property
    def model_id(self) -> str:
        return f"rapidocr-{version('rapidocr')}/PP-OCRv6-small"

    def read(self, slide_id: int, image: Image.Image) -> SlideOcr:
        if self._engine is None:
            self._engine = RapidOCR(
                params={
                    "Global.log_level": "warning",
                    # ONNX Runtime's default, a thread per core, was slower than 4 on a 16-thread
                    # CPU (15.8 s vs 12.3 s for 24 slides), and the worker runs other activities.
                    "EngineConfig.onnxruntime.intra_op_num_threads": 4,
                }
            )
        image = image.convert("RGB")
        # OpenCV's channel order, which RapidOCR expects of an array.
        # The camera and slide feeds are upright. Keep the detector's deskew, but skip
        # the 180-degree classifier: it can flip short formulas (O(n) becomes (u)o).
        result = self._engine(np.ascontiguousarray(np.asarray(image)[:, :, ::-1]), use_cls=False)
        if not isinstance(result, RapidOCROutput):
            raise TypeError(f"expected a full OCR result, got {type(result).__name__}")
        lines = []
        if result.boxes is not None and result.txts is not None and result.scores is not None:
            for box, text, score in zip(result.boxes, result.txts, result.scores, strict=True):
                corners = [(float(x), float(y)) for x, y in box]
                lines.append(OcrLine(text=text, score=float(score), box=corners))
        area = slide_area(image)
        return SlideOcr(
            slide_id=slide_id,
            lines=lines,
            area=area,
            ink_outside_text=ink_outside_text(image, lines, area),
        )


def slide_area(image: Image.Image) -> tuple[int, int, int, int]:
    """The bounding box of the bright slide: rows and columns that are mostly light."""
    gray = np.asarray(image.convert("L"), dtype=np.float32) / 255
    bright = gray > 0.85
    cols = np.flatnonzero(bright.mean(axis=0) > 0.3)
    rows = np.flatnonzero(bright.mean(axis=1) > 0.3)
    if cols.size == 0 or rows.size == 0:
        return (0, 0, image.width, image.height)
    return (int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1)


def ink_outside_text(
    image: Image.Image, lines: Sequence[OcrLine], area: tuple[int, int, int, int]
) -> float:
    """Share of the slide's pixels that are dark or strongly coloured but not in a text line."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
    gray = rgb.mean(axis=2)
    saturation = rgb.max(axis=2) - rgb.min(axis=2)
    ink = (gray < 0.7) | (saturation > 0.35)
    mask = Image.new("L", image.size, 0)
    draw = ImageDraw.Draw(mask)
    for line in lines:
        draw.polygon(line.box, fill=255)
    # Grow the text boxes a little, so anti-aliased letter edges don't count as a figure.
    text = np.asarray(mask.filter(ImageFilter.MaxFilter(7))) > 0
    left, top, right, bottom = area
    inside = np.zeros(gray.shape, dtype=bool)
    inside[top:bottom, left:right] = True
    return float((ink & inside & ~text).sum() / max(1, inside.sum()))


@dataclass(frozen=True)
class RoutingConfig:
    # Ink outside text beyond the deck's usual amount (its 25th percentile), as a share of the
    # slide. On Lecture 10, figures measure 0.003 to 0.10 and text-only slides 0.001 or less.
    figure_ink: float = 0.003
    # This many lines at more than max_angle degrees: annotations over the slide.
    rotated_lines: int = 2
    max_angle: float = 8.0
    # This many rows with text side by side: a table, or code with notes beside it. In the MIT
    # lectures, 8 slides OCR read had 3 to 11 such rows, and every other slide it read had none.
    side_by_side: int = 3
    # Mean confidence below this, or fewer words than min_words, and OCR isn't trusted.
    min_confidence: float = 0.93
    # A long, badly read line can disappear in a deck of otherwise confident text.
    min_line_confidence: float = 0.80
    min_words: int = 5
    check_symbols: bool = False


def route(deck: DeckOcr, config: RoutingConfig) -> dict[int, list[str]]:
    """Why each slide needs the vision LLM; slides that don't are left out."""
    if not deck.slides:
        return {}
    baseline = float(np.percentile([s.ink_outside_text for s in deck.slides], 25))
    reasons: dict[int, list[str]] = {}
    for slide in deck.slides:
        why = []
        if slide.ink_outside_text - baseline > config.figure_ink:
            why.append("figure")
        if sum(abs(line.angle) > config.max_angle for line in slide.lines) >= config.rotated_lines:
            why.append("annotations")
        if _rows_side_by_side(slide) >= config.side_by_side:
            why.append("columns")
        words = sum(len(line.text.split()) for line in slide.lines)
        if words < config.min_words:
            why.append("little text")
        elif np.mean([line.score for line in slide.lines]) < config.min_confidence or any(
            line.score < config.min_line_confidence
            and (
                len(line.text.split()) >= 3
                or (config.check_symbols and re.search(r"[=+*/^()<>]", line.text))
            )
            for line in _above_footer(slide)
        ):
            why.append("low confidence")
        if why:
            reasons[slide.slide_id] = why
    return reasons


def _rows_side_by_side(slide: SlideOcr) -> int:
    """How many of the slide's rows have pieces of text side by side, with space between."""
    rows: list[list[OcrLine]] = []
    for line in sorted(_above_footer(slide), key=lambda line: line.top):
        row = next((row for row in rows if _same_row(row[0], line)), None)
        if row is None:
            rows.append([line])
        else:
            row.append(line)
    spans = (sorted((line.left, line.right) for line in row) for row in rows)
    return sum(any(a[1] < b[0] for a, b in pairwise(row)) for row in spans)


def _same_row(a: OcrLine, b: OcrLine) -> bool:
    overlap = min(a.top + a.height, b.top + b.height) - max(a.top, b.top)
    return overlap >= 0.5 * min(a.height, b.height)


def _above_footer(ocr: SlideOcr) -> list[OcrLine]:
    """The slide's lines, but those in its bottom 8%: the template's footer (course name, page
    number)."""
    _, top, _, bottom = ocr.area
    return [line for line in ocr.lines if line.top < top + 0.92 * (bottom - top)]


def _reading_lines(ocr: SlideOcr) -> list[OcrLine]:
    """Clean the transcript only. Routing still sees all the original boxes and scores."""
    _, top, _, bottom = ocr.area
    lines = _above_footer(ocr)
    # On low-resolution screen recordings a row of toolbar icons often decodes as
    # a dozen unrelated words. Keep single labels, angles and larger or confident text.
    body = [
        line
        for line in lines
        if not (
            line.top < top + 0.1 * (bottom - top)
            and line.height <= 10
            and line.score < 0.7
            and abs(line.angle) <= 5
            and len(line.text.split()) >= 2
        )
    ]
    return strip_line_numbers(body or lines)


# Bullet glyphs: symbol fonts map them to the private use area, others use real bullets.
_BULLET = re.compile(r"^[\ue000-\uf8ff•▪◦●■□◆·*]+\s*")
_PRIVATE_USE = re.compile(r"[\ue000-\uf8ff]")


def _prose_columns(lines: list[OcrLine], midpoint: float, width: int) -> list[OcrLine]:
    """Read two separated bulleted lists down each column. Keep tables in row order."""
    if len(lines) < 6 or any(abs(line.angle) > 5 for line in lines):
        return lines
    left = [line for line in lines if line.right < midpoint]
    right = [line for line in lines if line.left > midpoint]
    if len(left) + len(right) != len(lines) or min(len(left), len(right)) < 3:
        return lines
    if min(line.left for line in right) - max(line.right for line in left) < 0.06 * width:
        return lines
    for column in (left, right):
        bullets = [_clean(line.text) for line in column]
        if sum(bullet and len(text.split()) >= 2 for bullet, text in bullets) < 2:
            return lines
    return left + right


def reading_from_ocr(ocr: SlideOcr) -> SlideReading:
    """Title and text from OCR lines. The title is the tall text starting in the top 30% of the
    slide, over one or more lines; the rest is text, one line per OCR line, bullets as "- ".
    Lines in the bottom 8% are the template's footer (course name, page number) and dropped."""
    left, top, right, bottom = ocr.area
    height = bottom - top
    lines = sorted(_reading_lines(ocr), key=lambda line: (round(line.top / 4), line.box[0][0]))
    title: list[OcrLine] = []
    rest = list(lines)
    if lines:
        # A small page number above the heading or a tall, rotated annotation further
        # down should not disqualify an otherwise clear title. Keep skipped text.
        candidates = [
            line
            for line in lines
            if line.top < top + 0.3 * height
            and abs(line.angle) <= 8
            and line.score >= 0.8
            and not _clean(line.text)[0]
            and any(c.isalpha() for c in line.text)
        ]
        tallest = max((line.height for line in candidates), default=0)
        for line in candidates:
            if line.height < 0.75 * tallest:
                if title:
                    break
                continue
            if title and line.top - title[-1].top >= 2 * title[-1].height:
                break
            title.append(line)
        rest = [line for line in lines if line not in title]
    text = []
    for line in _prose_columns(rest, (left + right) / 2, right - left):
        bullet, cleaned = _clean(line.text)
        if cleaned:
            text.append(f"- {cleaned}" if bullet else cleaned)
    return SlideReading(
        slide_id=ocr.slide_id,
        title=" ".join(cleaned for _, cleaned in (_clean(line.text) for line in title) if cleaned),
        text="\n".join(text),
        figure_description="",
        latex=[],
        code="",
        reader="ocr",
    )


def recover_slide(vision: SlideReading, ocr: SlideOcr, reading: SlideReading) -> SlideReading:
    """Keep the visual interpretation, recovering a missing title and confident text lines.

    Only restore clearly omitted prose. Reordering table cells, annotations or formula
    fragments could change their meaning. Never paste a second copy of code or equations.
    """
    title = vision.title or reading.title
    content = [vision.text] if vision.text else []
    if not vision.code and not vision.latex and not _rows_side_by_side(ocr):
        seen = set(
            re.findall(r"\w+", f"{title} {vision.text} {vision.figure_description}".casefold())
        )
        body = set(reading.text.splitlines())
        for line in sorted(_above_footer(ocr), key=lambda item: item.top):
            if line.score < 0.97 or abs(line.angle) > 5:
                continue
            bullet, clean = _clean(line.text)
            text = f"- {clean}" if bullet else clean
            words = set(re.findall(r"\w+", clean.casefold()))
            if (
                text in body
                and len(words) >= 4
                and len(words - seen) >= 0.8 * len(words)
                and not re.search(r"[=<>^{}\\]", text)
            ):
                content.append(text)
                seen.update(words)
    return vision.model_copy(update={"title": title, "text": "\n".join(content)})


def _clean(text: str) -> tuple[bool, str]:
    """Whether the line starts with a bullet, and its text without it."""
    text = unicodedata.normalize("NFKC", text).strip()
    return bool(_BULLET.match(text)), _PRIVATE_USE.sub("", _BULLET.sub("", text)).strip()
