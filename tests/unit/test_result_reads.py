"""Result reads release the connection before preparing responses."""

import asyncio
import threading
import uuid
from unittest.mock import Mock, patch

import pytest
from fastapi import HTTPException, Response
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.concurrency import run_in_threadpool

from lecture_api.auth import ANONYMOUS, LOCAL
from lecture_api.routes import lectures, results
from lecture_core.models import Lecture, SlideRow, Visibility
from lecture_core.settings import Settings
from lecture_core.storage import ObjectStorage


def test_transcript_selects_only_sentence_fields() -> None:
    session = Mock(spec=AsyncSession)
    row = {"index": 2, "start_s": 1.5, "end_s": 3.0, "text": "Hello"}
    result = Mock()
    result.mappings.return_value.all.return_value = [row]
    session.execute.return_value = result

    (line,) = asyncio.run(results.transcript(uuid.uuid4(), session, LOCAL))

    query = session.execute.await_args.args[0]
    assert query.selected_columns.keys() == list(row)
    assert line.model_dump() == row
    session.close.assert_awaited_once()


def test_slide_signing_runs_as_one_batch_after_releasing_the_connection() -> None:
    session = Mock(spec=AsyncSession)
    result = Mock()
    result.all.return_value = [
        SlideRow(
            slide_id=i,
            image_key=f"slide-{i}",
            first_seen_s=10.0 * i,
            title="Complexity",
            text="Cost O(n)",
            latex=["O(n)", "O(1)"],
            reader="vlm",
            figure_description="",
            code="",
            spans=[{"start_s": 10.0 * i, "end_s": 10.0 * (i + 1)}],
        )
        for i in range(2)
    ]
    session.scalars.return_value = result
    main_thread = threading.get_ident()
    storage = Mock(spec=ObjectStorage)

    def sign(key: str, expires_in_s: int) -> str:
        session.close.assert_awaited_once()
        assert threading.get_ident() != main_thread
        return f"{key}?expires={expires_in_s}"

    storage.presign_get.side_effect = sign
    with patch.object(results, "run_in_threadpool", wraps=run_in_threadpool) as dispatch:
        slides = asyncio.run(
            results.slides(uuid.uuid4(), session, storage, Settings(upload_url_ttl_s=90), LOCAL)
        )

    dispatch.assert_awaited_once()
    assert [s.image_url for s in slides] == ["slide-0?expires=90", "slide-1?expires=90"]
    assert slides[0].text_parts[-1].math
    assert slides[0].latex_not_in_text == ["O(1)"]
    assert slides[1].spans[0].start_s == 10.0


def test_inaccessible_slides_never_get_signed() -> None:
    session = Mock(spec=AsyncSession)
    session.get.return_value = Lecture(visibility=Visibility.PRIVATE)
    storage = Mock(spec=ObjectStorage)
    with pytest.raises(HTTPException) as caught:
        asyncio.run(results.slides(uuid.uuid4(), session, storage, Settings(), ANONYMOUS))
    assert caught.value.status_code == 404
    session.scalars.assert_not_awaited()
    storage.presign_get.assert_not_called()


def test_cover_signing_uses_one_worker_after_one_read_and_releases_the_session() -> None:
    ids = [uuid.uuid4() for _ in range(3)]
    session = Mock(spec=AsyncSession)
    session.execute.return_value = [(ids[0], "a.jpg"), (ids[1], None), (ids[2], "b.jpg")]
    storage = Mock(spec=ObjectStorage)
    main_thread = threading.get_ident()

    def sign(key: str, expires_in_s: int) -> str:
        session.close.assert_awaited_once()
        assert threading.get_ident() != main_thread
        return f"{key}?expires={expires_in_s}"

    storage.presign_get.side_effect = sign
    with patch.object(lectures, "run_in_threadpool", wraps=run_in_threadpool) as dispatch:
        covers = asyncio.run(
            lectures.lecture_covers(
                ids, session, ANONYMOUS, storage, Settings(upload_url_ttl_s=90), Response()
            )
        )
    session.execute.assert_awaited_once()
    dispatch.assert_awaited_once()
    assert covers.expires_in_s == 90
    assert covers.urls == {ids[0]: "a.jpg?expires=90", ids[2]: "b.jpg?expires=90"}
    assert storage.presign_get.call_count == 2
