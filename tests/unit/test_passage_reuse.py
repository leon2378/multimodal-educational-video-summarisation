"""Incremental embedding must give the same chunks as a fresh encode."""

from pathlib import Path
from unittest.mock import Mock

import pytest

from lecture_core.artifacts import artifact_path
from lecture_core.storage import LocalStorage
from lecture_core.timeline import Timeline, TimelineSegment
from lecture_pipeline import stages
from lecture_pipeline.cache import StageCache, StageResult
from lecture_pipeline.temporal.contracts import EmbedInput, StageRef
from lecture_rag.chunks import build_chunks
from lecture_rag.encoders import embed_chunks
from tests.unit.fakes import FakeDense, FakeSparse


def _timeline(key: str, *texts: str) -> StageResult[Timeline]:
    segments = [
        TimelineSegment(
            id=f"{key}-{i}",
            start_s=10 * i,
            end_s=10 * (i + 1),
            transcript=text,
            slide_id=None,
            words=[],
        )
        for i, text in enumerate(texts)
    ]
    return StageResult(
        key, Timeline(duration_s=len(texts) * 10, segments=segments, slides=[]), cached=False
    )


def _context(root: Path, revision: str | None = None) -> stages.Context:
    store = LocalStorage(root)
    return stages.Context(StageCache(store, revision), store)


def _encoders() -> tuple[Mock, Mock]:
    return (
        Mock(wraps=FakeDense(), model_id=FakeDense.model_id),
        Mock(wraps=FakeSparse(), model_id=FakeSparse.model_id),
    )


def test_reuse_preexisting_hit_then_only_encode_new_text(tmp_path: Path) -> None:
    ctx = _context(tmp_path)
    old = _timeline("old", "first", "second", "third")
    original = stages.embed(ctx, old, FakeDense(), FakeSparse())
    dense, sparse = _encoders()
    hit = stages.embed(ctx, old, dense, sparse, video_sha256="video")
    assert hit.cached
    assert hit.key == original.key
    new = _timeline("new", "third", "changed", "changed", "first")
    result = stages.embed(_context(tmp_path), new, dense, sparse, video_sha256="video")
    assert not result.cached
    assert result.output == embed_chunks(build_chunks(new.output), FakeDense(), FakeSparse())
    for encoder in (dense, sparse):
        encoder.embed_documents.assert_called_once_with(["changed"])

    dense, sparse = _encoders()
    moved = _timeline("moved", "changed", "third")
    moved_result = stages.embed(ctx, moved, dense, sparse, video_sha256="video")
    assert moved_result.output == embed_chunks(
        build_chunks(moved.output), FakeDense(), FakeSparse()
    )
    for encoder in (dense, sparse):
        encoder.embed_documents.assert_not_called()


@pytest.mark.parametrize("change", ["video", "dense", "sparse", "overlap", "refresh"])
def test_reuse_is_scoped_and_retries_hit(tmp_path: Path, change: str) -> None:
    stages.embed(
        _context(tmp_path),
        _timeline("old", "same"),
        FakeDense(),
        FakeSparse(),
        video_sha256="video",
    )
    ctx = _context(tmp_path, "forced" if change == "refresh" else None)
    dense, sparse = _encoders()
    if change == "dense":
        dense.model_id += "@v2"
    if change == "sparse":
        sparse.model_id += "@v2"
    video = "other" if change == "video" else "video"
    overlap = 5 if change == "overlap" else 0
    new = _timeline("new", "same")
    assert not stages.embed(ctx, new, dense, sparse, overlap, video_sha256=video).cached
    assert stages.embed(ctx, new, dense, sparse, overlap, video_sha256=video).cached
    for encoder in (dense, sparse):
        encoder.embed_documents.assert_called_once_with(["same"])


def test_failed_encoding_keeps_last_successful_result(tmp_path: Path) -> None:
    ctx = _context(tmp_path)
    stages.embed(ctx, _timeline("old", "same"), FakeDense(), FakeSparse(), video_sha256="video")
    dense, sparse = _encoders()
    dense.embed_documents.side_effect = RuntimeError("encoder unavailable")
    new = _timeline("new", "same", "edit")
    with pytest.raises(RuntimeError, match="encoder unavailable"):
        stages.embed(ctx, new, dense, sparse, video_sha256="video")
    dense, sparse = _encoders()
    assert not stages.embed(ctx, new, dense, sparse, video_sha256="video").cached
    dense.embed_documents.assert_called_once_with(["edit"])


@pytest.mark.parametrize("damage", ["hint", "artifact"])
def test_corrupt_reuse_data_falls_back_to_full_encoding(tmp_path: Path, damage: str) -> None:
    ctx = _context(tmp_path)
    old = stages.embed(ctx, _timeline("old", "same"), FakeDense(), FakeSparse(), video_sha256="v")
    path = (
        next((tmp_path / "artifacts/embed-reuse").iterdir())
        if damage == "hint"
        else tmp_path / artifact_path("embed", old.key)
    )
    path.write_bytes(b"\xff")
    dense, sparse = _encoders()
    result = stages.embed(ctx, _timeline("new", "same"), dense, sparse, video_sha256="v")
    assert not result.cached
    dense.embed_documents.assert_called_once_with(["same"])


def test_old_embedding_activity_payload_is_supported() -> None:
    old = StageRef(stage="timeline", key="abc", revision="forced")
    request = EmbedInput.model_validate_json(old.model_dump_json())
    assert request.video_sha256 is None
    assert request.revision == old.revision
