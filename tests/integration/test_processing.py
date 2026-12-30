"""Phase 2b end to end: upload through the API (or give a link), process with Temporal workers,
read results, then delete the lecture.

The workers run in this process with the fake speech model and LLM (tests/unit/fakes.py), so
this exercises the workflow, activities, stage cache in object storage, persistence and the
search index.
"""

import functools
import http.server
import json
import threading
import time
import uuid
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, cast

import httpx
import httpx2
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient, models
from temporalio.client import Client
from temporalio.service import RPCError, RPCStatusCode

from lecture_api.routes import processing
from lecture_core.models import PipelineRun
from lecture_core.processing import ProcessInput, workflow_id
from lecture_core.settings import Settings
from lecture_core.storage import ObjectStorage, source_key
from lecture_pipeline import stages as pipeline_stages
from lecture_rag.index import SearchIndex
from tests.integration.helpers import ask, upload_lecture, wait_for
from tests.unit.fakes import FakeTranscriber
from tests.unit.fakes import _segment as fake_segment

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("accepted", [False, True], ids=["before-start", "lost-ack"])
def test_dispatch_recovers_the_same_request(
    processing_client: TestClient,
    processing_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    accepted: bool,
) -> None:
    client = processing_client
    state = cast(FastAPI, client.app).state
    lecture = upload_lecture(client, b"video", "Recoverable")
    url = f"/v1/lectures/{lecture}"
    # Hold the execution on an unserved queue so no worker can race the retry.
    start = Client.start_workflow
    attempts: list[tuple[str, ProcessInput]] = []

    async def interrupt(temporal: Client, name: str, request: ProcessInput, **kwargs: Any) -> None:
        attempts.append((kwargs["id"], request))
        if accepted or len(attempts) > 1:
            await start(temporal, name, request, **kwargs)
        if len(attempts) == 1:
            raise RPCError("interrupted", RPCStatusCode.UNAVAILABLE, b"")

    monkeypatch.setattr(processing, "QUEUE_CPU", f"unserved-{lecture}")
    monkeypatch.setattr(Client, "start_workflow", interrupt)
    response = client.post(f"{url}/process?refresh=ocr&cache_only=true")
    assert response.status_code == 503
    (pending,) = client.get(f"{url}/runs").json()
    run_id = uuid.UUID(pending["id"])
    assert pending["status"] == "running"
    assert client.delete(url).status_code == 409
    expected = ProcessInput(
        lecture_id=uuid.UUID(lecture),
        run_id=run_id,
        source_key=source_key(uuid.UUID(lecture), "lecture.mp4"),
        max_bytes=processing_settings.max_upload_bytes,
        revisions={"ocr": str(run_id)},
        cache_only=True,
    )

    async def reconcile() -> None:
        async with state.sessionmaker() as session:
            run = await session.get(PipelineRun, run_id)
            assert run is not None
        await processing.reconcile_run(state.sessionmaker, state.temporal, run)

    assert client.portal is not None
    if accepted:
        # A different refresh on retry cannot replace the committed input.
        retry = client.post(f"{url}/process?refresh=embed")
        assert retry.status_code == 202
        assert retry.json()["id"] == str(run_id)
    else:
        client.portal.call(reconcile)
    assert attempts == [(workflow_id(run_id), expected)] * 2
    assert client.post(f"{url}/process").json()["id"] == str(run_id)
    assert len(attempts) == 2

    # An execution terminated outside the worker must also release the lecture for retry.
    handle = state.temporal.get_workflow_handle(workflow_id(run_id))
    client.portal.call(handle.terminate)
    client.portal.call(reconcile)
    (failed,) = client.get(f"{url}/runs").json()
    assert failed["status"] == "failed"
    assert "TERMINATED" in failed["error"]
    assert client.get(url).json()["status"] == "failed"


def test_deletion_claim_blocks_processing_until_cleanup_retries(
    processing_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = processing_client
    lecture = upload_lecture(client, b"video", "Delete")
    url = f"/v1/lectures/{lecture}"

    def unavailable(index: SearchIndex, lecture_id: uuid.UUID) -> None:
        raise httpx.ConnectError("offline")

    with monkeypatch.context() as patch:
        patch.setattr(SearchIndex, "delete_lecture", unavailable)
        assert client.delete(url).status_code == 503
    assert client.post(f"{url}/process").status_code == 409
    assert client.get(f"{url}/runs").json() == []
    assert client.delete(url).status_code == 204


def test_upload_process_and_read_results(
    processing_client: TestClient, synthetic_video: Path
) -> None:
    client = processing_client
    lecture_id = upload_lecture(client, synthetic_video.read_bytes(), "Synthetic lecture")

    with ThreadPoolExecutor(max_workers=2) as pool:
        started, again = pool.map(client.post, [f"/v1/lectures/{lecture_id}/process"] * 2)

    assert started.status_code == 202, started.text
    assert again.status_code == 202, again.text
    assert again.json()["id"] == started.json()["id"]  # idempotent while running
    lecture = wait_for(client, lecture_id)
    assert lecture["status"] == "ready"
    assert len(lecture["content_hash"]) == 64

    notes = client.get(f"/v1/lectures/{lecture_id}/notes").json()
    assert [c["title"] for c in notes["notes"]["chapters"]] == ["Memoisation", "Growth"]
    assert [c["term"] for c in notes["notes"]["concepts"]] == ["memoisation"]

    transcript = client.get(f"/v1/lectures/{lecture_id}/transcript").json()
    assert transcript[0]["text"] == "welcome back everyone"
    timeline = client.get(f"/v1/lectures/{lecture_id}/timeline").json()
    assert [(s["segment_id"], s["slide_id"]) for s in timeline] == [
        ("s000", None),
        ("s001", 0),
        ("s002", 1),
        ("s003", 0),
    ]

    slides = client.get(f"/v1/lectures/{lecture_id}/slides").json()
    assert [s["slide_id"] for s in slides] == [0, 1]
    assert [len(s["spans"]) for s in slides] == [2, 1]  # slide 0 is shown twice
    # Slide 1's formula isn't in its text, so it's shown apart.
    assert slides[1]["text_parts"] == [{"value": "- a bullet", "math": False}]
    assert slides[1]["latex_not_in_text"] == ["O(n)"]
    image = httpx2.get(slides[0]["image_url"])
    assert image.status_code == 200
    assert image.content[:3] == b"\xff\xd8\xff"  # a JPEG, served straight from storage
    covers = client.get("/v1/lectures/covers", params={"lecture_id": lecture_id})
    assert covers.status_code == 200, covers.text
    cover = httpx2.get(covers.json()["urls"][lecture_id])
    assert cover.status_code == 200
    assert cover.content == image.content

    # Indexed for search before it was marked ready.
    search = client.get("/v1/search", params={"q": "big O notation", "lecture_id": lecture_id})
    hits = search.json()["hits"]
    assert (hits[0]["segment_id"], hits[0]["chapter"]) == ("s002", "Growth")
    assert {hit["lecture_id"] for hit in hits} == {lecture_id}

    (run,) = client.get(f"/v1/lectures/{lecture_id}/runs").json()
    assert run["status"] == "succeeded"
    completed = {s["stage"] for s in run["stages"]}
    assert completed >= {"probe", "asr", "slides", "notes", "embed", "index"}
    assert run["llm_usage"]["requests"] > 0


def test_study_material_precedes_search(
    processing_client: TestClient, synthetic_video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = threading.Event()
    original = pipeline_stages.embed

    def pause(*args: Any, **kwargs: Any) -> Any:
        assert release.wait(45)
        return original(*args, **kwargs)

    monkeypatch.setattr(pipeline_stages, "embed", pause)
    client = processing_client
    lecture = upload_lecture(client, synthetic_video.read_bytes(), "Preview")
    url = f"/v1/lectures/{lecture}"
    run = client.post(f"{url}/process").json()
    try:
        deadline = time.monotonic() + 40
        while time.monotonic() < deadline:
            notes = client.get(f"{url}/notes")
            if notes.status_code == 200:
                break
            time.sleep(0.1)
        assert notes.json()["run_id"] == run["id"]
        assert client.get(url).json()["status"] == "processing"
        assert client.get(f"{url}/transcript").json()
        assert client.get(f"{url}/slides").json()
        result = client.get("/v1/search", params={"q": "memoisation", "lecture_id": lecture})
        assert result.json()["hits"] == []
        assert client.post(f"{url}/ask", json={"question": "What?"}).status_code == 409
    finally:
        release.set()
    assert wait_for(client, lecture)["status"] == "ready"


def test_progress_stream_ends_with_the_run(
    processing_client: TestClient, synthetic_video: Path
) -> None:
    client = processing_client
    lecture_id = upload_lecture(client, synthetic_video.read_bytes(), "Streamed")
    client.post(f"/v1/lectures/{lecture_id}/process")

    events = []
    with client.stream("GET", f"/v1/lectures/{lecture_id}/events") as response:
        assert response.headers["content-type"].startswith("text/event-stream")
        for line in response.iter_lines():
            if line.startswith("data: "):
                events.append(json.loads(line.removeprefix("data: ")))

    assert events[-1]["progress"]["status"] == "succeeded"
    assert events[-1]["lecture_status"] == "ready"


def test_a_file_that_isnt_video_fails_fast(processing_client: TestClient) -> None:
    client = processing_client
    lecture_id = upload_lecture(client, b"definitely not a video", "Broken")

    client.post(f"/v1/lectures/{lecture_id}/process")

    assert wait_for(client, lecture_id, timeout_s=60)["status"] == "failed"
    (run,) = client.get(f"/v1/lectures/{lecture_id}/runs").json()
    assert run["status"] == "failed"
    assert "isn't a readable video" in run["error"]
    # Retrying can't fix bad input, so the stage isn't retried: the run fails in seconds.
    assert client.get(f"/v1/lectures/{lecture_id}/notes").status_code == 404


def test_processing_needs_an_upload(processing_client: TestClient) -> None:
    created = processing_client.post(
        "/v1/lectures",
        json={"title": "Not uploaded", "filename": "x.mp4", "content_type": "video/mp4"},
    ).json()
    response = processing_client.post(f"/v1/lectures/{created['lecture']['id']}/process")
    assert response.status_code == 409


def test_deleting_a_lecture_removes_it_everywhere(
    processing_client: TestClient, processed_lecture: str, processing_settings: Settings
) -> None:
    client = processing_client
    lecture_id = processed_lecture
    filename = client.get(f"/v1/lectures/{lecture_id}").json()["source_filename"]
    thread_id = ask(client, f"/v1/lectures/{lecture_id}/ask", "What is memoisation?")[0][
        "thread_id"
    ]
    storage = ObjectStorage(processing_settings)
    video = source_key(uuid.UUID(lecture_id), filename)
    qdrant = QdrantClient(url=processing_settings.qdrant_url)
    its_points = models.Filter(
        must=[models.FieldCondition(key="lecture_id", match=models.MatchValue(value=lecture_id))]
    )

    def points() -> int:
        return qdrant.count(processing_settings.qdrant_collection, count_filter=its_points).count

    assert storage.head(video) is not None
    assert points() > 0

    assert client.delete(f"/v1/lectures/{lecture_id}").status_code == 204

    assert client.get(f"/v1/lectures/{lecture_id}").status_code == 404
    assert client.get(f"/v1/threads/{thread_id}").status_code == 404
    assert storage.head(video) is None
    assert points() == 0
    assert client.delete(f"/v1/lectures/{lecture_id}").status_code == 404
    qdrant.close()


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        pass


@pytest.fixture(scope="module")
def site(synthetic_video: Path) -> Iterator[str]:
    """A web server on this machine with the synthetic lecture on it."""
    handler = functools.partial(_QuietHandler, directory=str(synthetic_video.parent))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def test_a_lecture_from_a_link_is_downloaded_then_processed(
    processing_client: TestClient, site: str, synthetic_video: Path
) -> None:
    client = processing_client
    url = f"{site}/{synthetic_video.name}"

    created = client.post("/v1/lectures/from-url", json={"url": url})

    assert created.status_code == 201, created.text
    lecture = created.json()
    assert (lecture["status"], lecture["source_url"]) == ("processing", url)
    assert lecture["title"] == "Video from 127.0.0.1"
    done = wait_for(client, lecture["id"])
    assert done["status"] == "ready", done
    # Named by the download: a direct link's title is its file's name.
    assert (done["title"], done["source_filename"]) == ("lecture", "lecture.mp4")
    assert done["size_bytes"] == synthetic_video.stat().st_size
    (run,) = client.get(f"/v1/lectures/{lecture['id']}/runs").json()
    assert (run["stages"][0]["stage"], run["stages"][0]["cached"]) == ("fetch", False)
    # Processed again, it isn't downloaded again.
    client.post(f"/v1/lectures/{lecture['id']}/process")
    assert wait_for(client, lecture["id"])["status"] == "ready"
    latest = client.get(f"/v1/lectures/{lecture['id']}/runs").json()[0]
    assert (latest["stages"][0]["stage"], latest["stages"][0]["cached"]) == ("fetch", True)


def test_a_link_that_cant_be_downloaded_fails_with_the_reason(
    processing_client: TestClient, site: str
) -> None:
    client = processing_client
    created = client.post(
        "/v1/lectures/from-url", json={"url": f"{site}/missing.mp4", "title": "Missing"}
    ).json()

    done = wait_for(client, created["id"], timeout_s=60)

    assert (done["status"], done["title"]) == ("failed", "Missing")
    (run,) = client.get(f"/v1/lectures/{created['id']}/runs").json()
    assert "Nothing was found at that link." in run["error"]


def test_stage_refresh_is_scoped_and_reused(
    processing_client: TestClient, synthetic_video: Path
) -> None:
    client = processing_client
    lecture = upload_lecture(client, synthetic_video.read_bytes(), "Refresh")
    url = f"/v1/lectures/{lecture}"
    for suffix in ("", "?refresh=embed", ""):
        assert client.post(f"{url}/process{suffix}").status_code == 202
        assert wait_for(client, lecture)["status"] == "ready"
    latest, refreshed, first = client.get(f"{url}/runs").json()
    assert len({latest["id"], refreshed["id"], first["id"]}) == 3
    cached = {stage["stage"]: stage["cached"] for stage in refreshed["stages"]}
    assert cached["asr"]
    assert cached["draft_notes"]
    assert not cached["embed"]
    assert next(s for s in latest["stages"] if s["stage"] == "embed")["cached"]
    assert client.post(f"{url}/runs/{latest['id']}/cancel").status_code == 409
    assert client.post(f"{url}/process?refresh=invalid").status_code == 422


def test_cached_transcript_skips_busy_speech_worker(
    processing_client: TestClient,
    processed_lecture: str,
    synthetic_video: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = processing_client
    other = upload_lecture(client, synthetic_video.read_bytes(), "Forced transcription")
    cached = f"/v1/lectures/{processed_lecture}"
    forced = f"/v1/lectures/{other}"
    transcript = client.get(f"{cached}/transcript").json()
    entered, release = threading.Event(), threading.Event()
    original = FakeTranscriber.transcribe

    def pause(*args: Any, **kwargs: Any) -> Any:
        entered.set()
        assert release.wait(60)
        result = original(*args, **kwargs).model_copy(deep=True)
        result.segments[0] = fake_segment(0.2, "refreshed introduction")
        return result

    monkeypatch.setattr(FakeTranscriber, "transcribe", pause)
    try:
        assert client.post(f"{forced}/process?refresh=asr").status_code == 202
        assert entered.wait(30)
        assert client.post(f"{cached}/process?refresh=embed").status_code == 202
        assert wait_for(client, processed_lecture, timeout_s=30)["status"] == "ready"
        stages = client.get(f"{cached}/runs").json()[0]["stages"]
        assert [s["cached"] for s in stages if s["stage"] == "asr"] == [True]
        assert [s["cached"] for s in stages if s["stage"] == "embed"] == [False]
        assert client.get(f"{cached}/transcript").json() == transcript
    finally:
        release.set()
    assert wait_for(client, other)["status"] == "ready"
    assert client.get(f"{forced}/transcript").json()[0]["text"] == "refreshed introduction"
    assert client.post(f"{forced}/process").status_code == 202
    assert wait_for(client, other)["status"] == "ready"
    latest, refresh = client.get(f"{forced}/runs").json()
    first = next(s for s in refresh["stages"] if s["stage"] == "asr")
    again = next(s for s in latest["stages"] if s["stage"] == "asr")
    assert not first["cached"]
    assert again["cached"]
    assert client.get(f"{forced}/transcript").json()[0]["text"] == "refreshed introduction"


def test_stop_only_the_requested_run(
    processing_client: TestClient, synthetic_video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = processing_client
    lecture = upload_lecture(client, synthetic_video.read_bytes(), "Stop")
    url = f"/v1/lectures/{lecture}"
    entered, release = threading.Event(), threading.Event()
    original = pipeline_stages.probe

    def pause(*args: Any, **kwargs: Any) -> Any:
        entered.set()
        assert release.wait(30)
        return original(*args, **kwargs)

    monkeypatch.setattr(pipeline_stages, "probe", pause)
    run = client.post(f"{url}/process").json()
    try:
        assert entered.wait(30)
        assert client.post(f"{url}/runs/{uuid.uuid4()}/cancel").status_code == 409
        assert client.post(f"{url}/runs/{run['id']}/cancel").status_code == 202
    finally:
        release.set()
    assert wait_for(client, lecture)["status"] == "failed"
    assert "cancelled" in client.get(f"{url}/runs").json()[0]["error"]
