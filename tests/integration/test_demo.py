"""Loading the demo's lectures (lecture_api.demo) through the API, on real storage and workers."""

import hashlib
import uuid
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from lecture_api.demo import MANIFEST_KEY, DemoCourse, DemoLecture, Manifest, export, load
from lecture_core.settings import Settings
from lecture_core.storage import ObjectStorage

pytestmark = pytest.mark.integration


def test_the_demo_lectures_load_into_their_course_picking_up_where_a_load_stopped(
    processing_client: TestClient,
    processing_settings: Settings,
    synthetic_video: Path,
    tmp_path: Path,
) -> None:
    storage = ObjectStorage(processing_settings)
    data = synthetic_video.read_bytes() + uuid.uuid4().bytes
    sha256 = hashlib.sha256(data).hexdigest()
    suffix = uuid.uuid4().hex[:6]
    course, first, second = f"Course {suffix}", f"Lecture {suffix}", f"Interrupted {suffix}"
    storage.put_bytes(f"demo/videos/{sha256}.mp4", data, "video/mp4")
    manifest = Manifest(
        courses=[DemoCourse(title=course, description="From the demo set")],
        lectures=[
            DemoLecture(
                title=title,
                filename="lecture.mp4",
                content_type="video/mp4",
                licence="CC BY-NC-SA 4.0",
                sha256=sha256,
                video=f"videos/{sha256}.mp4",
                course=course,
            )
            for title in (first, second)
        ],
    )
    storage.put_bytes(MANIFEST_KEY, manifest.model_dump_json().encode(), "application/json")
    # An earlier load stopped after making this lecture, before its video was in place.
    interrupted = processing_client.post(
        "/v1/lectures",
        json={"title": second, "filename": "lecture.mp4", "content_type": "video/mp4"},
    )
    assert interrupted.status_code == 201

    # An empty deployment must stop before inference. Explicitly populate the cache once.
    with pytest.raises(RuntimeError, match="Cache-only processing stopped at probe"):
        load(processing_client, storage, timeout_s=120, poll_s=0.5)
    assert load(
        processing_client, storage, timeout_s=120, poll_s=0.5, allow_paid_processing=True
    ) == [first, second]
    # A second deploy's load finds them ready.
    assert load(processing_client, storage, timeout_s=120, poll_s=0.5) == []

    lectures = {x["title"]: x for x in processing_client.get("/v1/lectures").json()}
    for title in (first, second):
        lecture = lectures[title]
        assert (lecture["status"], lecture["visibility"]) == ("ready", "public")
        assert lecture["content_hash"] == sha256
    assert lectures[first]["licence"] == "CC BY-NC-SA 4.0"
    detail = processing_client.get(f"/v1/courses/{lectures[first]['course_id']}").json()
    assert detail["title"] == course
    assert f"demo/videos/{sha256}.mp4" in list(storage.list_keys("demo/videos/"))

    # Exercise the real workers' cache format, including the binary attachments.
    with httpx.Client() as http:
        snapshot = export(processing_client, storage, tmp_path, http)
    assert {first, second} <= {entry.title for entry in snapshot.lectures}
    cache = tmp_path / "artifacts"
    stages = {path.parent.name for path in cache.glob("*/*.json")}
    assert stages >= {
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
    }
    assert any(cache.glob("audio/*/audio.flac"))
    assert any(cache.glob("slides/*/*.jpg"))
