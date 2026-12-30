import hashlib
import json
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest
from pydantic import JsonValue

from lecture_api.demo import MANIFEST_KEY, DemoLecture, Manifest, export, load
from lecture_core.artifacts import (
    ArtifactEnvelope,
    StageSpec,
    artifact_path,
    cache_key,
    files_prefix,
)

VIDEO = b"a lecture's video"
SHA256 = hashlib.sha256(VIDEO).hexdigest()


def _lecture(title: str, **fields: object) -> dict[str, object]:
    return {
        "id": title,
        "title": title,
        "status": "ready",
        "visibility": "public",
        "content_hash": SHA256,
        "source_filename": "Lecture.MP4",
        "content_type": "video/mp4",
        "licence": "CC BY-NC-SA 4.0",
        "attribution": "MIT OpenCourseWare",
        "course_id": "c1",
        "created_at": "2026-09-29T10:00:00Z",
    } | fields


class FakeStore:
    def __init__(self, objects: dict[str, bytes]) -> None:
        self.objects = objects

    def get_bytes(self, key: str) -> bytes | None:
        return self.objects.get(key)

    def copy(self, source: str, destination: str) -> None:
        self.objects[destination] = self.objects[source]

    def list_keys(self, prefix: str) -> Iterator[str]:
        yield from (key for key in self.objects if key.startswith(prefix))

    def download_file(self, key: str, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.objects[key])


def _api(lectures: list[dict[str, object]], video: bytes = VIDEO) -> httpx.Client:
    courses = [
        {"id": "c1", "title": "6.0001", "description": "MIT", "visibility": "public"},
        {"id": "c2", "title": "Empty", "description": None, "visibility": "public"},
    ]

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.host == "storage":
            return httpx.Response(200, content=video)
        if request.url.path == "/v1/lectures":
            start = int(request.url.params.get("offset", "0"))
            limit = int(request.url.params.get("limit", "50"))
            return httpx.Response(200, json=lectures[start : start + limit])
        if request.url.path == "/v1/courses":
            return httpx.Response(200, json=courses)
        if request.url.path.endswith("/media"):
            return httpx.Response(200, json={"url": "http://storage/video"})
        return httpx.Response(404)

    return httpx.Client(base_url="http://api", transport=httpx.MockTransport(respond))


def _entry(store: FakeStore, stage: str, **inputs: str) -> str:
    """Write a real envelope and the files the audio and slide stages reference."""
    key = cache_key(StageSpec(stage, "1"), inputs)
    prefix = files_prefix(stage, key)
    output: JsonValue = {}
    if stage == "audio":
        store.objects[f"{prefix}/audio.flac"] = b"audio"
        output = {"key": f"{prefix}/audio.flac"}
    elif stage == "slides":
        image = f"{prefix}/001.jpg"
        store.objects[image] = b"image"
        output = {
            "slides": [{"id": 1, "image_key": image, "first_seen_s": 0.0}],
            "spans": [],
            "slide_share": 1.0,
        }
    entry = ArtifactEnvelope(
        key=key,
        stage=stage,
        version="1",
        model=None,
        params={},
        inputs=inputs,
        created_at=datetime.now(UTC),
        output=output,
    )
    store.objects[artifact_path(stage, key)] = entry.model_dump_json().encode()
    return key


def test_export_writes_only_public_ready_lectures_and_their_cache(tmp_path: Path) -> None:
    private_hash = hashlib.sha256(b"private video").hexdigest()
    lectures = [
        _lecture("Sorting", created_at="2026-09-30T10:00:00Z"),
        _lecture("Recursion"),
        _lecture("Private", visibility="private", content_hash=private_hash),
        _lecture("Half done", status="processing", content_hash="a" * 64),
    ]
    store = FakeStore({})
    _entry(store, "probe", video=SHA256)
    audio = _entry(store, "audio", video=SHA256)
    transcript = _entry(store, "asr", audio=audio)
    slides = _entry(store, "slides", video=SHA256)
    ocr = _entry(store, "ocr", slides=slides)
    readings = _entry(store, "read_slides", slides=slides, ocr=ocr)
    timeline = _entry(store, "timeline", transcript=transcript, slides=slides, readings=readings)
    chapters = _entry(store, "chapters", timeline=timeline)
    draft = _entry(store, "draft_notes", timeline=timeline, chapters=chapters)
    _entry(store, "notes", timeline=timeline, draft=draft)
    _entry(store, "embed", timeline=timeline)
    public = store.objects.copy()

    private_audio = _entry(store, "audio", video=private_hash)
    private_asr = _entry(store, "asr", audio=private_audio)
    _entry(store, "slides", video=private_hash)
    _entry(store, "probe", video="a" * 64)
    _entry(store, "timeline", transcript=private_asr, slides=slides, readings=readings)
    _entry(store, "notes", timeline=timeline, draft="b" * 64)
    _entry(store, "embed")
    _entry(store, "unknown", timeline=timeline)
    store.objects[f"artifacts/slides/{slides}/002.jpg"] = b"unreferenced"
    store.objects[artifact_path("probe", "c" * 64)] = b"bad JSON"
    store.objects["raw/x/source.mp4"] = b"not exported"
    with _api(lectures) as api:
        manifest = export(api, store, tmp_path, api)

    # Oldest first, as they were added.
    assert [lecture.title for lecture in manifest.lectures] == ["Recursion", "Sorting"]
    lecture = manifest.lectures[0]
    assert lecture.video == f"videos/{SHA256}.mp4"
    assert (lecture.course, lecture.licence) == ("6.0001", "CC BY-NC-SA 4.0")
    assert [course.title for course in manifest.courses] == ["6.0001"]
    assert (tmp_path / "demo" / lecture.video).read_bytes() == VIDEO
    saved = Manifest.model_validate(json.loads((tmp_path / "demo/lectures.json").read_text()))
    assert saved == manifest
    exported = {
        path.relative_to(tmp_path).as_posix(): path.read_bytes()
        for path in tmp_path.rglob("*")
        if path.is_file()
    }
    assert exported.pop(f"demo/{lecture.video}") == VIDEO
    assert exported.pop(MANIFEST_KEY)
    assert exported == public


def test_export_rejects_forged_inputs_even_under_the_original_key(tmp_path: Path) -> None:
    store = FakeStore({})
    key = _entry(store, "probe", video="d" * 64)
    path = artifact_path("probe", key)
    entry = ArtifactEnvelope.model_validate_json(store.objects[path])
    entry.inputs["video"] = SHA256
    store.objects[path] = entry.model_dump_json().encode()
    with _api([_lecture("Public")]) as api:
        export(api, store, tmp_path, api)
    assert not (tmp_path / path).exists()


def test_export_does_not_follow_an_attachment_into_another_entry(tmp_path: Path) -> None:
    store = FakeStore({})
    key = _entry(store, "audio", video=SHA256)
    path = artifact_path("audio", key)
    entry = ArtifactEnvelope.model_validate_json(store.objects[path])
    entry.output = {"key": "raw/private.mp4"}
    store.objects[path] = entry.model_dump_json().encode()
    with _api([_lecture("Public")]) as api, pytest.raises(ValueError, match="audio path"):
        export(api, store, tmp_path, api)
    assert not list(tmp_path.iterdir())


def test_empty_export_and_reusing_a_directory(tmp_path: Path) -> None:
    out = tmp_path / "snapshot"
    store = FakeStore({})
    _entry(store, "audio", video=SHA256)
    with _api([_lecture("Private", visibility="private")]) as api:
        manifest = export(api, store, out, api)
        assert manifest == Manifest(courses=[], lectures=[])
        assert (out / MANIFEST_KEY).is_file()
        assert not (out / "artifacts").exists()
        stale = out / "old.mp4"
        stale.write_bytes(VIDEO)
        with pytest.raises(ValueError, match="empty directory"):
            export(api, store, out, api)
        assert stale.read_bytes() == VIDEO


def test_export_finds_a_public_lecture_after_a_full_page_of_private_ones(tmp_path: Path) -> None:
    lectures = [_lecture(f"Private {i}", visibility="private") for i in range(100)]
    with _api([*lectures, _lecture("Older")]) as api:
        manifest = export(api, FakeStore({}), tmp_path, api)
    assert [entry.title for entry in manifest.lectures] == ["Older"]


def test_export_refuses_a_video_that_doesnt_match_its_hash(tmp_path: Path) -> None:
    with (
        _api([_lecture("Recursion")], video=b"something else") as api,
        pytest.raises(ValueError, match="doesn't match"),
    ):
        export(api, FakeStore({}), tmp_path, api)
    assert not list(tmp_path.iterdir())


def test_load_waits_for_the_second_cache_miss_before_an_explicit_retry() -> None:
    titles = ["First", "Second"]
    manifest = Manifest(
        courses=[],
        lectures=[
            DemoLecture(
                title=title,
                filename="lecture.mp4",
                content_type="video/mp4",
                sha256=SHA256,
                video=f"videos/{SHA256}.mp4",
            )
            for title in titles
        ],
    )
    store = FakeStore({MANIFEST_KEY: manifest.model_dump_json().encode()})
    status = dict.fromkeys(titles, "uploaded")
    starts: list[tuple[str, bool]] = []
    # A poll can observe the first failure while the other worker is still running.
    second = iter(["processing", "failed"])

    def respond(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/v1/courses":
            return httpx.Response(200, json=[])
        if path == "/v1/lectures":
            return httpx.Response(200, json=[_lecture(t, status=status[t]) for t in titles])
        title = path.split("/")[3]
        if path.endswith("/process"):
            cache_only = request.url.params.get("cache_only") == "true"
            starts.append((title, cache_only))
            status[title] = "processing" if cache_only else "ready"
            return httpx.Response(202, json={})
        if path.endswith("/runs"):
            return httpx.Response(200, json=[{"error": "Cache-only processing stopped at probe"}])
        if status[title] == "processing":
            status[title] = "failed" if title == "First" else next(second)
        return httpx.Response(200, json={"status": status[title]})

    with httpx.Client(base_url="http://api", transport=httpx.MockTransport(respond)) as api:
        with pytest.raises(RuntimeError, match="Cache-only processing stopped at probe"):
            load(api, store, poll_s=0)
        assert starts == [("First", True), ("Second", True)]
        assert load(api, store, poll_s=0, allow_paid_processing=True) == titles
        assert starts[2:] == [("First", False), ("Second", False)]
