"""Compare the two slide detectors on the same five MIT OCW lectures, without Gemini."""

import argparse
import json
import statistics
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx

from lecture_core.storage import LocalStorage
from lecture_detector.dataset import LectureEntry, LectureSet
from lecture_evals.prepare import MediaFile, fetch
from lecture_evals.suites.slides import DEFAULT_DATASET, SlidesPdf, SlidesSet, score
from lecture_perception.ocr import RoutingConfig, SlideOCR, reading_from_ocr, route
from lecture_perception.slides import DetectorConfig
from lecture_pipeline import stages
from lecture_pipeline.cache import StageCache

MANIFEST = Path("ml/detector/datasets/lectures.json")
# Published OCW filenames. The independent SHA-256 values are in the detector manifest.
PDF_PATHS = {
    1: "e921a690079369751bcce3e34da6c6ee",
    3: "b9b9a82a29e8746db1facfbd30c07940",
    6: "876348c652c5353daccc96e1b7d577bb",
    10: "066eba6ea6d56a88e56ae325940d4c4c",
    12: "6425d0dabb1cea1a076b8c46c0ae2da6",
}


def prepare(
    entry: LectureEntry, number: int, folder: Path, download: bool, client: httpx.Client
) -> list[str]:
    template = SlidesSet.load(DEFAULT_DATASET)
    pdf = SlidesPdf(
        file=entry.pdf,
        sha256=entry.pdf_sha256,
        source=template.lecture.source,
        footer=template.pdf.footer,
    )
    url = f"{pdf.source}{PDF_PATHS[number]}_{entry.pdf}"
    files = [
        MediaFile(folder / entry.pdf, entry.pdf_sha256, url if download else None),
        MediaFile(
            folder / entry.video,
            entry.video_sha256,
            f"https://archive.org/download/MIT6.0001F16/{entry.video}" if download else None,
        ),
    ]
    for attempt in range(3):
        try:
            fetch(files, client)
            break
        except httpx.HTTPError:
            if attempt == 2:
                raise
            time.sleep(3 * (attempt + 1))
    pages = pdf.read_pages(folder)
    if not pages or not any(p.strip() for p in pages):
        raise ValueError(f"Missing PDF text for {entry.name}")
    return pages


def measure(
    entry: LectureEntry, video: Path, pages: list[str], detailed: bool, ocr: SlideOCR
) -> dict[str, int | float]:
    with TemporaryDirectory() as temp:
        store = LocalStorage(Path(temp))
        ctx = stages.Context(StageCache(store), store)
        start = time.perf_counter()
        info = stages.probe(ctx, video, entry.video_sha256).output
        config = DetectorConfig(title_changes=detailed)
        deck = stages.slides(ctx, video, entry.video_sha256, info, config)
        detected = time.perf_counter()
        texts = stages.ocr_slides(ctx, deck, ocr).output
        readings = [reading_from_ocr(s).model_dump() for s in texts.slides]
        finished = time.perf_counter()
    if not readings:
        raise ValueError(f"No slides detected for {entry.name}")
    matches = score(readings, pages)
    return {
        "video_s": round(info.duration_s, 2),
        "slides": len(matches),
        "pages": len(pages),
        "distinct_best_pages": len({s.page for s in matches if s.overlap.f1 > 0}),
        "untitled": sum(not s.title for s in matches),
        # Count the slides the default policy would send to vision. Score every slide by OCR.
        "would_route_to_vision": len(route(texts, RoutingConfig())),
        "word_precision": statistics.fmean(s.overlap.precision for s in matches),
        "word_recall": statistics.fmean(s.overlap.recall for s in matches),
        "word_f1": statistics.fmean(s.overlap.f1 for s in matches),
        "detect_s": round(detected - start, 3),
        "ocr_s": round(finished - detected, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Fetch missing public media")
    parser.add_argument("--media", type=Path, default=Path("data/lectures"))
    parser.add_argument("--out", type=Path, default=Path("data/bench/slide-comparison.json"))
    args = parser.parse_args()
    catalog = LectureSet.model_validate_json(MANIFEST.read_bytes())
    entries = {e.name: e for e in catalog.lectures}
    ocr = SlideOCR()
    rows: dict[str, dict[str, dict[str, float | int]]] = {}
    with httpx.Client(follow_redirects=True, timeout=120) as client:
        for i, number in enumerate(PDF_PATHS):
            entry = entries[f"mit-6.0001-lecture-{number:02d}"]
            pages = prepare(entry, number, args.media, args.download, client)
            rows[entry.name] = {}
            # Alternate the first variant to spread the effect of filesystem caching.
            for detailed in (bool(i % 2), not bool(i % 2)):
                mode = "detailed" if detailed else "default"
                row = measure(entry, args.media / entry.video, pages, detailed, ocr)
                rows[entry.name][mode] = row
                print(entry.name, mode, json.dumps(row), flush=True)
    means = {
        mode: statistics.fmean(pair[mode]["word_f1"] for pair in rows.values())
        for mode in ("default", "detailed")
    }
    report = {"model": ocr.model_id, "lectures": rows, "mean_lecture_f1": means}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Mean word F1 by lecture", means)


if __name__ == "__main__":
    main()
