"""The demo's lectures (ADR 0010): exported once from a local stack, loaded on each deploy.

    lecture-demo export data/demo-export   # on your machine, with the local stack running
    lecture-demo load                      # on the demo's VM, in the API's container

`export` writes the local stack's public, processed lectures to a fresh directory. It puts their
videos and a manifest under demo/ and only their cached results under artifacts/.
Copied there (`make cloud-seed`), they let `load` make the lectures again through the API with
every stage coming from the cache: no speech recognition and no LLM calls. `load` runs while
sign-in is off, so what it makes is public (ADR 0009), and skips lectures that already exist.
"""

import argparse
import hashlib
import re
import tempfile
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Protocol

import httpx
from pydantic import BaseModel, ValidationError

from lecture_core.artifacts import ArtifactEnvelope, files_prefix, source_key, video_suffix
from lecture_core.timeline import SlideDeck

MANIFEST_KEY = "demo/lectures.json"


class DemoCourse(BaseModel):
    title: str
    description: str | None = None


class DemoLecture(BaseModel):
    title: str
    filename: str
    content_type: str
    licence: str | None = None
    attribution: str | None = None
    sha256: str
    # Under demo/ in the bucket.
    video: str
    course: str | None = None


class Manifest(BaseModel):
    courses: list[DemoCourse]
    lectures: list[DemoLecture]


class Response(Protocol):
    def json(self) -> Any: ...

    def raise_for_status(self) -> object: ...


class Api(Protocol):
    """An httpx client for the API, or FastAPI's TestClient."""

    def get(self, url: str) -> Response: ...

    def post(self, url: str, *, json: Any = None) -> Response: ...


class Store(Protocol):
    def get_bytes(self, key: str) -> bytes | None: ...

    def copy(self, source: str, destination: str) -> None: ...

    def list_keys(self, prefix: str) -> Iterator[str]: ...

    def download_file(self, key: str, path: Path) -> None: ...


def _lectures(api: Api) -> Iterator[dict[str, Any]]:
    """Visit every page, even when a whole page is private or still processing."""
    limit = 100
    seen: set[str] = set()
    while True:
        page: list[dict[str, Any]] = _json(
            api.get(f"/v1/lectures?limit={limit}&offset={len(seen)}")
        )
        for lecture in page:
            if lecture["id"] in seen:
                raise RuntimeError(
                    "Repeated lecture ID. Check the API version and retry the export."
                )
            seen.add(lecture["id"])
            yield lecture
        if len(page) < limit:
            return


def export(api: Api, storage: Store, out: Path, http: httpx.Client) -> Manifest:
    """Publish a complete snapshot. Never mix in an earlier export or unrelated local files."""
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError(f"Choose an empty directory for the demo export: {out}")
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        staging = Path(tmp)
        manifest = _export(api, storage, staging, http)
        # Install the directory with the manifest last, after every download has succeeded.
        for name in ("artifacts", "demo"):
            if (staging / name).exists():
                (staging / name).rename(out / name)
    return manifest


def _export(api: Api, storage: Store, out: Path, http: httpx.Client) -> Manifest:
    # Oldest first, so they're made again in the order they were added.
    lectures = sorted(
        (
            lecture
            for lecture in _lectures(api)
            if lecture["status"] == "ready" and lecture["visibility"] == "public"
        ),
        key=lambda lecture: (str(lecture["created_at"]), lecture["id"]),
    )
    courses = {
        course["id"]: course
        for course in _json(api.get("/v1/courses"))
        if course["visibility"] == "public"
    }
    (out / "demo" / "videos").mkdir(parents=True)
    entries = []
    for lecture in lectures:
        sha256 = lecture["content_hash"]
        if not isinstance(sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", sha256):
            raise ValueError(f"{lecture['title']}: missing or invalid video SHA-256")
        suffix = video_suffix(lecture["source_filename"])
        video = f"videos/{sha256}{suffix}"
        path = out / "demo" / video
        if not path.is_file():
            url = _json(api.get(f"/v1/lectures/{lecture['id']}/media"))["url"]
            if _download(http, url, path) != sha256:
                raise ValueError(f"{lecture['title']}: the video doesn't match its SHA-256")
        course = courses.get(lecture["course_id"])
        entries.append(
            DemoLecture(
                title=lecture["title"],
                filename=lecture["source_filename"],
                content_type=lecture["content_type"],
                licence=lecture["licence"],
                attribution=lecture["attribution"],
                sha256=sha256,
                video=video,
                course=course["title"] if course else None,
            )
        )
    used = {entry.course for entry in entries}
    manifest = Manifest(
        courses=[
            DemoCourse(title=course["title"], description=course["description"])
            for course in courses.values()
            if course["title"] in used
        ],
        lectures=entries,
    )
    _export_cache(storage, out, {entry.sha256 for entry in entries})
    (out / MANIFEST_KEY).write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return manifest


# In dependency order. A new stage stays out until its inputs and files have been reviewed.
_STAGES = (
    "probe",
    "audio",
    "slides",
    "asr",
    "ocr",
    "read_slides",
    "timeline",
    "chapters",
    "draft_notes",
    "notes",
    "embed",
)


def _export_cache(storage: Store, out: Path, videos: set[str]) -> None:
    """Follow cache provenance from public videos, keeping only one envelope in memory."""
    if not videos:
        return
    origins: dict[str, str] = {}
    for stage in _STAGES:
        prefix = f"artifacts/{stage}/"
        for path in storage.list_keys(prefix):
            match = re.fullmatch(rf"{prefix}([0-9a-f]{{64}})\.json", path)
            if not match:
                continue
            key = match[1]
            raw = storage.get_bytes(path)
            if raw is None:
                continue
            try:
                entry = ArtifactEnvelope.model_validate_json(raw)
            except ValidationError:
                continue
            if not entry.matches(stage, key):
                continue
            if stage in {"probe", "audio", "slides"}:
                origin = entry.inputs.get("video")
                if origin is None or origin not in videos or len(entry.inputs) != 1:
                    continue
            else:
                # Every input must trace to the same public video. An orphan, a private
                # parent or an empty input list cannot establish that.
                parents = {origins.get(parent) for parent in entry.inputs.values()}
                if len(parents) != 1 or (origin := parents.pop()) is None:
                    continue
            for file in _attached_files(entry):
                storage.download_file(file, out / file)
            (out / path).parent.mkdir(parents=True, exist_ok=True)
            (out / path).write_bytes(raw)
            origins[key] = origin


def _attached_files(entry: ArtifactEnvelope) -> Iterator[str]:
    """Only the FLAC or JPEGs named by a public entry, never a whole storage prefix."""
    prefix = files_prefix(entry.stage, entry.key)
    if entry.stage == "audio":
        audio = f"{prefix}/audio.flac"
        if not isinstance(entry.output, dict) or entry.output.get("key") != audio:
            raise ValueError(f"Unexpected audio path for {entry.key}")
        yield audio
    elif entry.stage == "slides":
        for slide in SlideDeck.model_validate(entry.output).slides:
            if slide.image_key != f"{prefix}/{slide.id:03d}.jpg":
                raise ValueError(f"Unexpected slide path for {entry.key}")
            yield slide.image_key


def load(api: Api, storage: Store, timeout_s: float = 30 * 60, poll_s: float = 5) -> list[str]:
    """Makes the manifest's courses and lectures, processes the lectures and waits for them,
    picking up where an earlier attempt stopped: a lecture that's ready is left alone, one whose
    video never arrived gets it, one that failed is processed again, and one still processing
    is waited for. Returns the titles of the lectures that weren't ready."""
    data = storage.get_bytes(MANIFEST_KEY)
    if data is None:
        raise LookupError(f"No {MANIFEST_KEY} in the bucket: run `make cloud-seed` first.")
    manifest = Manifest.model_validate_json(data)
    course_ids = {course["title"]: course["id"] for course in _json(api.get("/v1/courses"))}
    for course in manifest.courses:
        if course.title not in course_ids:
            made = _json(api.post("/v1/courses", json=course.model_dump()))
            course_ids[course.title] = made["id"]
    existing = {lecture["title"]: lecture for lecture in _lectures(api)}
    pending: dict[str, str] = {}
    for entry in manifest.lectures:
        lecture = existing.get(entry.title)
        if lecture is not None and lecture["status"] == "ready":
            continue
        if lecture is None:
            lecture = _json(
                api.post(
                    "/v1/lectures",
                    json={
                        "title": entry.title,
                        "filename": entry.filename,
                        "content_type": entry.content_type,
                        "licence": entry.licence,
                        "attribution": entry.attribution,
                        "course_id": course_ids.get(entry.course) if entry.course else None,
                    },
                )
            )["lecture"]
        if lecture["status"] == "awaiting_upload":
            # Where the API expects the upload; the store copies the video there itself.
            key = source_key(uuid.UUID(lecture["id"]), entry.filename)
            storage.copy(f"demo/{entry.video}", key)
            _json(api.post(f"/v1/lectures/{lecture['id']}/complete-upload"))
        if lecture["status"] != "processing":
            _json(api.post(f"/v1/lectures/{lecture['id']}/process"))
        pending[lecture["id"]] = entry.title
        print(f"Processing {entry.title}", flush=True)
    made = list(pending.values())
    deadline = time.monotonic() + timeout_s
    while pending:
        for lecture_id, title in list(pending.items()):
            status = _json(api.get(f"/v1/lectures/{lecture_id}"))["status"]
            if status == "failed":
                raise RuntimeError(f"{title} failed to process: see its runs")
            if status == "ready":
                print(f"Ready: {title}", flush=True)
                del pending[lecture_id]
        if pending:
            if time.monotonic() > deadline:
                titles = ", ".join(pending.values())
                raise TimeoutError(f"Still processing after {timeout_s:.0f} s: {titles}")
            time.sleep(poll_s)
    return made


def _json(response: Response) -> Any:
    response.raise_for_status()
    return response.json()


def _download(http: httpx.Client, url: str, path: Path) -> str:
    """Check the video as it streams in, without a second pass over a large file."""
    digest = hashlib.sha256()
    with http.stream("GET", url) as response:
        response.raise_for_status()
        with path.open("wb") as out:
            for chunk in response.iter_bytes(1 << 20):
                out.write(chunk)
                digest.update(chunk)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> None:
    from lecture_core.settings import Settings
    from lecture_core.storage import ObjectStorage

    parser = argparse.ArgumentParser(prog="lecture-demo", description=__doc__.split("\n")[0])
    parser.add_argument("--api", default="http://localhost:8000", help="the API's address")
    commands = parser.add_subparsers(dest="command", required=True)
    export_command = commands.add_parser("export", help="write the local stack's demo lectures")
    export_command.add_argument("out", type=Path, help="new or empty directory for this export")
    load_command = commands.add_parser("load", help="make the demo lectures through the API")
    load_command.add_argument("--timeout", type=float, default=30 * 60, help="seconds")
    args = parser.parse_args(argv)

    storage = ObjectStorage(Settings())
    with httpx.Client(base_url=args.api, timeout=120) as client:
        if args.command == "export":
            manifest = export(client, storage, args.out, client)
            print(f"Exported {len(manifest.lectures)} lectures to {args.out}")
        else:
            made = load(client, storage, args.timeout)
            print(f"Loaded {len(made)} lectures")


if __name__ == "__main__":
    main()
