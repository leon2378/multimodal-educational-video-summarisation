"""Score processed lectures against local, hash-verified slide PDFs without paid calls."""

import argparse
import json
import statistics
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx

from lecture_core.client import iter_lectures
from lecture_evals.client import get
from lecture_evals.suites.slides import DEFAULT_DATASET, SlidesPdf, SlidesSet, score


def evaluate(client: httpx.Client, manifest: Path, pdf_dir: Path) -> dict[str, Any]:
    catalog = json.loads(manifest.read_text(encoding="utf-8"))
    template = SlidesSet.load(DEFAULT_DATASET)
    ready = sorted(
        (item for item in iter_lectures(client) if item["status"] == "ready"),
        key=lambda item: item["updated_at"],
    )
    by_hash = {item["content_hash"]: item["id"] for item in ready}
    results: list[dict[str, Any]] = []
    missing = {}
    for entry in catalog["lectures"]:
        name = entry["name"]
        lecture_id = by_hash.get(entry["video_sha256"])
        if not lecture_id:
            missing[name] = "no matching processed lecture"
            continue
        pdf = SlidesPdf(
            file=entry["pdf"],
            sha256=entry["pdf_sha256"],
            source=catalog["source"],
            footer=entry.get("footer", template.pdf.footer),
        )
        if not (pdf_dir / pdf.file).is_file():
            missing[name] = "no local PDF"
            continue
        pages = pdf.read_pages(pdf_dir)
        slides = get(client, f"/v1/lectures/{lecture_id}/slides")
        if not slides or not pages:
            missing[name] = "empty slides or PDF"
            continue
        scores = score(slides, pages)
        results.append(
            {
                "name": name,
                "video_sha256": entry["video_sha256"],
                "slides": len(scores),
                "word_f1": statistics.fmean(s.overlap.f1 for s in scores),
                "untitled": sum(not s.title for s in scores),
            }
        )
    return {
        "scored": results,
        "missing": missing,
        "mean_lecture_f1": statistics.fmean(row["word_f1"] for row in results) if results else None,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-url", default="http://localhost:8000")
    parser.add_argument("--manifest", type=Path, default=Path("ml/detector/datasets/lectures.json"))
    parser.add_argument("--pdf-dir", type=Path, default=Path("data/lectures"))
    parser.add_argument("--minimum", type=int, default=5)
    parser.add_argument("--out", type=Path, default=Path("data/evals/corpus.json"))
    args = parser.parse_args(argv)
    if args.minimum < 1:
        parser.error("minimum must be positive")
    with httpx.Client(base_url=args.api_url, timeout=60) as client:
        report = evaluate(client, args.manifest, args.pdf_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(report, indent=2) + "\n"
    args.out.write_text(data, encoding="utf-8")
    print(data)
    return int(len(report["scored"]) < args.minimum)


if __name__ == "__main__":
    raise SystemExit(main())
