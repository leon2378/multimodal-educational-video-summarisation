"""OCR on slides, and routing the slides it can't handle to the vision LLM."""

import io
import math
from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image, ImageDraw, ImageFont
from rapidocr.utils.output import RapidOCROutput

from lecture_core.storage import LocalStorage
from lecture_core.timeline import SlideDeck, SlideImage
from lecture_llm.agents import LectureLLM, Prompts
from lecture_perception.ocr import (
    DeckOcr,
    OcrLine,
    RoutingConfig,
    SlideOCR,
    SlideOcr,
    ink_outside_text,
    reading_from_ocr,
    recover_slide,
    route,
    slide_area,
)
from lecture_pipeline import stages
from lecture_pipeline.cache import StageCache, StageResult, StageSpec, cache_key
from tests.unit.fakes import FakeLLM

PROMPTS = Prompts.load(Path(__file__).resolve().parents[2] / "prompts" / "pipeline")
AREA = (0, 0, 480, 360)


def line(
    text: str,
    top: float,
    height: float = 20,
    left: float = 40,
    angle: float = 0,
    score: float = 0.98,
) -> OcrLine:
    width = 12 * len(text)
    dx, dy = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    corners = [(0.0, 0.0), (width, 0.0), (width, height), (0.0, height)]
    box = [(left + x * dx - y * dy, top + x * dy + y * dx) for x, y in corners]
    return OcrLine(text=text, score=score, box=box)


def slide(slide_id: int, lines: list[OcrLine], ink: float = 0.01) -> SlideOcr:
    return SlideOcr(slide_id=slide_id, lines=lines, area=AREA, ink_outside_text=ink)


def text_slide(slide_id: int, ink: float = 0.01) -> SlideOcr:
    return slide(
        slide_id,
        [line("A TITLE", 10, height=40), line("- one bullet with words", 80)]
        + [line(f"- bullet number {n}", 110 + 30 * n) for n in range(3)],
        ink,
    )


def render_slide(title: str, bullets: list[str], bars: int = 0) -> Image.Image:
    """A white slide with a big title and bullets, optionally between black bars."""
    image = Image.new("RGB", (640 + 2 * bars, 480), "black")
    draw = ImageDraw.Draw(image)
    draw.rectangle((bars, 0, bars + 639, 479), fill="white")
    draw.text((bars + 40, 40), title, fill="black", font=ImageFont.load_default(size=44))
    for n, bullet in enumerate(bullets):
        draw.text(
            (bars + 60, 160 + 50 * n), bullet, fill="black", font=ImageFont.load_default(size=26)
        )
    return image


def test_ocr_reads_a_slides_title_and_text() -> None:
    image = render_slide("COUNTING OPERATIONS", ["assume these steps take", "count the operations"])

    reading = reading_from_ocr(SlideOCR().read(3, image))

    assert reading.slide_id == 3
    assert reading.reader == "ocr"
    assert reading.title.upper() == "COUNTING OPERATIONS"
    assert reading.text.lower().splitlines() == ["assume these steps take", "count the operations"]


def test_upright_slide_skips_half_turn_classifier_and_invalidates_old_cache(tmp_path: Path) -> None:
    ctx, deck = _deck_with_images(tmp_path)
    reader = SlideOCR()
    with patch("lecture_perception.ocr.RapidOCR") as factory:
        engine = factory.return_value
        engine.return_value = RapidOCROutput()
        result = stages.ocr_slides(ctx, deck, reader)
        assert stages.ocr_slides(ctx, deck, reader).cached
        assert engine.call_count == len(deck.output.slides)
        for call in engine.call_args_list:
            assert call.kwargs["use_cls"] is False
            assert call.args[0].shape == (480, 640, 3)
    old = StageSpec("ocr", "1", model=reader.model_id)
    assert result.key != cache_key(old, {"slides": deck.key})
    assert all(not s.lines for s in result.output.slides)


def test_tiny_uncertain_toolbar_text_is_excluded_only_from_the_reading() -> None:
    noise = line("0w bw j0", 2, height=9, score=0.55)
    lines = [
        noise,
        line("DECISION TREES", 15, height=10),
        line("V2", 8, height=9, score=0.6),
        line("small text", 80, height=9, score=0.6),
        line("O(n) vs O(1)", 28, height=16, score=0.65),
    ]
    original = slide(0, lines)
    reading = reading_from_ocr(original)
    assert reading.title == "DECISION TREES"
    assert reading.text.splitlines() == ["V2", "O(n) vs O(1)", "small text"]
    assert original.lines == lines
    assert reading_from_ocr(slide(1, [noise])).text == noise.text


def test_reading_separates_editor_numbers_before_title_and_body_extraction() -> None:
    lines = [line("EXAMPLE", 10, height=40)]
    lines.extend(line(f"{i}print({i})", 65 + 25 * i) for i in range(1, 6))
    reading = reading_from_ocr(slide(1, lines))
    assert reading.title == "EXAMPLE"
    assert reading.text.splitlines() == [f"print({i})" for i in range(1, 6)]
    assert lines[-1].text == "5print(5)"


def test_the_slide_area_leaves_out_bars_beside_it() -> None:
    image = render_slide("TITLE", [], bars=80)

    assert slide_area(image) == (80, 0, 720, 480)


def test_ink_outside_text_measures_figures_not_letters() -> None:
    image = render_slide("A TITLE", [])
    title = OcrLine(text="A TITLE", score=0.99, box=[(30, 30), (320, 30), (320, 100), (30, 100)])
    plain = ink_outside_text(image, [title], (0, 0, 640, 480))
    ImageDraw.Draw(image).rectangle((100, 200, 299, 299), fill="gray")
    with_figure = ink_outside_text(image, [title], (0, 0, 640, 480))

    assert plain < 0.001
    assert with_figure == pytest.approx(200 * 100 / (640 * 480), rel=0.05)


def test_slides_with_more_than_text_go_to_the_vision_llm() -> None:
    deck = DeckOcr(
        model="test",
        slides=[
            *(text_slide(n) for n in range(4)),
            text_slide(4, ink=0.05),  # a plot: ink beyond the template's usual 0.01
            slide(5, [*text_slide(5).lines, *(line("note", 200, angle=-30) for _ in range(2))]),
            slide(6, [line("words " * 6, 80, score=0.8)]),
            slide(7, [line("x", 80)]),
            # A table: an operation and its cost on each of three rows.
            slide(
                8,
                [line("A TITLE", 10, height=40)]
                + [line(f"- op {n}", 80 + 30 * n) for n in range(3)]
                + [line("O(n)", 80 + 30 * n, left=300) for n in range(3)],
            ),
            # Side by side on two rows only, like a page number beside a line: still text.
            slide(9, [*text_slide(9).lines, line("1", 80, left=440), line("2", 110, left=440)]),
        ],
    )

    assert route(deck, RoutingConfig()) == {
        4: ["figure"],
        5: ["annotations"],
        6: ["low confidence"],
        7: ["little text"],
        8: ["columns"],
    }


def test_a_confident_average_cannot_hide_an_unreadable_sentence() -> None:
    deck = DeckOcr(
        model="test",
        slides=[slide(1, [*text_slide(1).lines, line("hard to read", 240, score=0.75)])],
    )
    assert route(deck, RoutingConfig()) == {1: ["low confidence"]}


def test_recover_omitted_prose_without_duplicating_code_or_uncertain_lines() -> None:
    ocr = slide(
        1,
        [
            line("TITLE", 5, height=40),
            line("divide the problem in half", 85),
            line("discard every remaining duplicate", 125),
            line("possibly a guessed word", 165, score=0.70),
        ],
    )
    reading = reading_from_ocr(ocr)
    vision = reading.model_copy(
        update={"title": "", "text": "divide the problem in half", "reader": "vlm"}
    )
    fixed = recover_slide(vision, ocr, reading)
    assert fixed.title == "TITLE"
    assert fixed.text.splitlines() == [
        "divide the problem in half",
        "discard every remaining duplicate",
    ]
    code = vision.model_copy(update={"code": "print(1)"})
    assert recover_slide(code, ocr, reading).text == code.text


def test_an_ocr_reading_has_the_title_then_the_text_with_bullets() -> None:
    ocr = slide(
        0,
        [
            line("\uf0a7 constant time", 120),
            line("TYPES OF ORDERS OF", 10, height=40),
            line("GROWTH", 52, height=40),
            line("• linear", 150),
            line("n log n", 180),
        ],
    )

    reading = reading_from_ocr(ocr)

    assert reading.title == "TYPES OF ORDERS OF GROWTH"
    assert reading.text == "- constant time\n- linear\nn log n"


def test_title_survives_page_number_and_rotated_annotation() -> None:
    ocr = slide(
        0,
        [
            line("3", 2, height=12, left=435),
            line("DICTIONARIES", 17, height=30),
            line("note", 154, height=50, angle=18),
        ],
    )
    reading = reading_from_ocr(ocr)
    assert reading.title == "DICTIONARIES"
    assert reading.text.splitlines() == ["3", "note"]


def test_parallel_bullets_read_down_columns_but_tables_stay_in_rows() -> None:
    heading = line("TWO LISTS", 10, height=35)
    a = [line(f"* left item {n}", 100 + 35 * n, left=10) for n in range(3)]
    b = [line(f"* right item {n}", 100 + 35 * n, left=265) for n in range(3)]
    body = reading_from_ocr(slide(1, [heading, *a, *b])).text.splitlines()
    assert body == [f"- {side} item {n}" for side in ("left", "right") for n in range(3)]
    cells = [line(str(n), 100 + 35 * n, left=265) for n in range(3)]
    table = reading_from_ocr(slide(1, [heading, *a, *cells])).text.splitlines()
    assert table == [value for n in range(3) for value in (f"- left item {n}", str(n))]


def _deck_with_images(tmp_path: Path) -> tuple[stages.Context, StageResult[SlideDeck]]:
    store = LocalStorage(tmp_path)
    ctx = stages.Context(StageCache(store), store)
    slides = []
    for n in range(3):
        buffer = io.BytesIO()
        render_slide(f"SLIDE {n}", ["some text"]).save(buffer, "JPEG")
        store.put_bytes(f"slides/{n}.jpg", buffer.getvalue(), "image/jpeg")
        slides.append(SlideImage(id=n, image_key=f"slides/{n}.jpg", first_seen_s=10.0 * n))
    deck = SlideDeck(slides=slides, spans=[], slide_share=1.0)
    return ctx, StageResult(key="deck", output=deck, cached=False)


def test_routed_reading_sends_only_the_routed_slides_to_the_llm(tmp_path: Path) -> None:
    ctx, deck = _deck_with_images(tmp_path)
    # Only slide 1 needs the vision model. The other two must not be fetched again after OCR.
    for slide_id in (0, 2):
        (tmp_path / deck.output.slides[slide_id].image_key).unlink()
    texts = StageResult(
        key="ocr",
        output=DeckOcr(model="test", slides=[text_slide(0), text_slide(1, ink=0.2), text_slide(2)]),
        cached=False,
    )
    fake = FakeLLM()
    llm = LectureLLM(fake.model, PROMPTS)

    routed = stages.read_slides(ctx, deck, llm, texts, "routed").output
    ocr_only = stages.read_slides(ctx, deck, llm, texts, "ocr").output

    assert [(r.reader, r.title) for r in routed.readings] == [
        ("ocr", "A TITLE"),
        ("vlm", "Slide 1"),
        ("ocr", "A TITLE"),
    ]
    assert routed.routed == {1: ["figure"]}
    assert routed.usage.requests == 1
    assert [r.reader for r in ocr_only.readings] == ["ocr"] * 3
    assert ocr_only.usage.requests == 0
    assert fake.calls == ["_SlideBatch"]


def test_a_routed_slide_the_llm_leaves_untitled_keeps_the_ocr_title(tmp_path: Path) -> None:
    ctx, deck = _deck_with_images(tmp_path)
    texts = StageResult(
        key="ocr",
        output=DeckOcr(model="test", slides=[text_slide(0), text_slide(1, ink=0.2), text_slide(2)]),
        cached=False,
    )
    llm = LectureLLM(FakeLLM(untitled=True).model, PROMPTS)

    reading = stages.read_slides(ctx, deck, llm, texts, "routed").output.readings[1]

    # The vision LLM's reading, with OCR's title.
    assert (reading.reader, reading.title, reading.latex) == ("vlm", "A TITLE", ["O(n)"])


def test_reading_every_slide_with_the_llm_keeps_its_old_cache_key(tmp_path: Path) -> None:
    ctx, deck = _deck_with_images(tmp_path)
    llm = LectureLLM(FakeLLM().model, PROMPTS)

    result = stages.read_slides(ctx, deck, llm, mode="vlm")

    # The key lectures were read under before OCR existed, so they aren't read again.
    before_ocr = StageSpec(
        "read_slides",
        "1",
        model=llm.model_name,
        params={"prompt": llm.prompts.read_slides.fingerprint, "per_request": 8},
    )
    assert result.key == cache_key(before_ocr, {"slides": "deck"})
    assert [r.reader for r in result.output.readings] == ["vlm"] * 3


def test_short_low_confidence_formula_can_trigger_vision() -> None:
    lines = [*text_slide(1).lines, line("O(n)", 245, score=0.77)]
    deck = DeckOcr(model="test", slides=[slide(1, lines)])
    assert route(deck, RoutingConfig()) == {}
    assert route(deck, RoutingConfig(check_symbols=True)) == {1: ["low confidence"]}
