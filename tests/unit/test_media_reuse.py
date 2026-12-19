import asyncio
import hashlib
import uuid
from io import BytesIO
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest
from botocore.exceptions import ClientError
from temporalio.exceptions import ApplicationError

from lecture_core.processing import ProcessInput
from lecture_core.storage import ObjectStorage
from lecture_perception import fetch
from lecture_pipeline.temporal.activities import PipelineActivities, Resources
from lecture_pipeline.temporal.contracts import FetchInput

KEY = "raw/test/source.mp4"


class _Store(ObjectStorage):
    """In-memory stage artifacts, real source streaming and metadata handling."""

    def __init__(self, client: Mock) -> None:
        self._client = client
        self.bucket = "test"
        self.artifacts: dict[str, bytes] = {}

    def get_bytes(self, key: str) -> bytes | None:
        return self.artifacts.get(key)

    def put_bytes(
        self, key: str, data: bytes, content_type: str = "application/octet-stream"
    ) -> None:
        self.artifacts[key] = data


def _worker(tmp_path: Path, client: Mock) -> PipelineActivities:
    return PipelineActivities(Resources(storage=_Store(client), media_dir=tmp_path))


@pytest.mark.parametrize("validator", [{"VersionId": "v1"}, {"ETag": '"opaque-7"'}])
def test_repeat_ingest_reuses_source_probe_and_audio(
    tmp_path: Path, synthetic_video: Path, validator: dict[str, str]
) -> None:
    data = synthetic_video.read_bytes()
    client = Mock()
    info = {"ContentLength": len(data), **validator}
    client.get_object.return_value = {**info, "Body": BytesIO(data)}
    client.head_object.return_value = info
    worker = _worker(tmp_path, client)
    request = ProcessInput(lecture_id=uuid.uuid4(), run_id=uuid.uuid4(), source_key=KEY)
    first = worker.ingest(request)
    client.head_object.assert_not_called()
    second = worker.ingest(request)
    assert first.video_sha256 == second.video_sha256 == hashlib.sha256(data).hexdigest()
    assert [stage.stage for stage in second.info if stage.cached] == ["probe", "audio"]
    client.get_object.assert_called_once_with(Bucket="test", Key=KEY)
    client.head_object.assert_called_once_with(Bucket="test", Key=KEY)


def test_replacement_during_refresh_uses_identity_from_get(tmp_path: Path) -> None:
    client = Mock()
    client.get_object.side_effect = [
        {"Body": BytesIO(b"old"), "ContentLength": 3, "VersionId": "a"},
        {"Body": BytesIO(b"new"), "ContentLength": 3, "VersionId": "c"},
    ]
    client.head_object.side_effect = [
        {"ContentLength": 3, "VersionId": "b"},
        {"ContentLength": 3, "VersionId": "c"},
    ]
    worker = _worker(tmp_path, client)
    original = worker._video(KEY, None)
    latest = worker._video(KEY, None)
    assert original != latest
    assert latest[0].read_bytes() == b"new"
    assert worker._video(KEY, None) == latest
    assert client.get_object.call_count == 2


def test_unavailable_metadata_falls_back_to_a_fresh_get(tmp_path: Path) -> None:
    client = Mock()
    client.get_object.side_effect = [
        {"Body": BytesIO(b"old"), "ContentLength": 3, "VersionId": "a"},
        {"Body": BytesIO(b"new"), "ContentLength": 3, "VersionId": "b"},
    ]
    client.head_object.side_effect = ClientError({"Error": {"Code": "503"}}, "HeadObject")
    worker = _worker(tmp_path, client)
    worker._video(KEY, None)
    assert worker._video(KEY, None)[0].read_bytes() == b"new"
    assert client.get_object.call_count == 2


def test_changed_size_rejects_same_etag_and_incomplete_refresh(tmp_path: Path) -> None:
    client = Mock()
    client.get_object.side_effect = [
        {"Body": BytesIO(b"old"), "ContentLength": 3, "ETag": '"one"'},
        {"Body": BytesIO(b"trunc"), "ContentLength": 9, "ETag": '"one"'},
    ]
    client.head_object.return_value = {"ContentLength": 9, "ETag": '"one"'}
    worker = _worker(tmp_path, client)
    path, _ = worker._video(KEY, None)
    with pytest.raises(OSError, match="Incomplete download"):
        worker._video(KEY, None)
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == b"old"


@pytest.mark.parametrize("damage", [None, b"", b"bad"])
def test_missing_truncated_or_corrupt_local_copy_is_repaired(
    tmp_path: Path, damage: bytes | None
) -> None:
    client = Mock()
    info = {"ContentLength": 3, "ETag": '"one"'}
    client.get_object.side_effect = [{**info, "Body": BytesIO(b"abc")} for _ in range(2)]
    client.head_object.return_value = info
    worker = _worker(tmp_path, client)
    path, sha = worker._video(KEY, None)
    if damage is None:
        path.unlink()
    else:
        path.write_bytes(damage)
    assert worker._video(KEY, None) == (path, sha)
    assert path.read_bytes() == b"abc"
    assert client.get_object.call_count == 2


def test_only_pinned_stages_can_reuse_verified_bytes_after_removal(tmp_path: Path) -> None:
    client = Mock()
    missing = ClientError({"Error": {"Code": "404"}}, "HeadObject")
    client.get_object.side_effect = [
        {"Body": BytesIO(b"old"), "ContentLength": 3, "ETag": '"one"'},
        missing,
        {"Body": BytesIO(b"new"), "ContentLength": 3, "ETag": '"two"'},
    ]
    client.head_object.side_effect = missing
    worker = _worker(tmp_path, client)
    path, sha = worker._video(KEY, None)
    with pytest.raises(ClientError):
        worker._video(KEY, None)
    restarted = _worker(tmp_path, client)
    assert restarted._video(KEY, sha) == (path, sha)
    path.write_bytes(b"bad")
    with pytest.raises(ApplicationError, match="changed during processing"):
        restarted._video(KEY, sha)
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("validator", [{}, {"VersionId": "null"}, {"ETag": 'W/"weak"'}])
def test_unverifiable_source_is_downloaded_again(tmp_path: Path, validator: dict[str, str]) -> None:
    client = Mock()
    info = {"ContentLength": 3, **validator}
    client.get_object.side_effect = [{**info, "Body": BytesIO(data)} for data in (b"old", b"new")]
    client.head_object.return_value = info
    worker = _worker(tmp_path, client)
    assert worker._video(KEY, None) != worker._video(KEY, None)
    assert client.get_object.call_count == 2


@pytest.mark.parametrize("status", ["ok", "replaced", "unavailable"])
def test_link_upload_reuses_only_its_own_validated_file(
    tmp_path: Path, synthetic_video: Path, monkeypatch: pytest.MonkeyPatch, status: str
) -> None:
    data = synthetic_video.read_bytes()
    client = Mock()

    def head(**kwargs: str) -> dict[str, object]:
        if not client.upload_file.called:
            raise ClientError({"Error": {"Code": "404"}}, "HeadObject")
        if status == "unavailable":
            raise ClientError({"Error": {"Code": "503"}}, "HeadObject")
        metadata = client.upload_file.call_args.kwargs["ExtraArgs"]["Metadata"]
        return {
            "ContentLength": len(data),
            "ETag": '"one"',
            "Metadata": {} if status == "replaced" else metadata,
        }

    def download(url: str, out_dir: Path, **kwargs: object) -> fetch.Fetched:
        path = out_dir / "lecture.mp4"
        path.write_bytes(data)
        return fetch.Fetched(path=path, ext="mp4", size_bytes=len(data))

    client.head_object.side_effect = head
    client.get_object.return_value = {"Body": BytesIO(b"other"), "ContentLength": 5}
    worker = _worker(tmp_path / "media", client)
    maker = MagicMock()
    maker.return_value.__aenter__.return_value = MagicMock()
    maker.return_value.__aenter__.return_value.get = AsyncMock(return_value=None)
    worker.resources.sessionmaker = maker
    monkeypatch.setattr(fetch, "download", AsyncMock(side_effect=download))
    request = FetchInput(
        lecture_id=uuid.uuid4(),
        url="https://example.com/lecture.mp4",
        source_key=KEY,
        max_bytes=len(data),
        title_from_source=False,
    )
    assert not asyncio.run(worker.fetch_source(request)).cached
    path, _ = worker._video(KEY, None)
    assert path.read_bytes() == (data if status == "ok" else b"other")
    assert client.get_object.call_count == int(status != "ok")
