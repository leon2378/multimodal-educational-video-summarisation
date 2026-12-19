"""Exercise the search route's eligibility SQL without Postgres or a vector server."""

import asyncio
import uuid
from collections.abc import Iterator
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import HTTPException
from sqlalchemy import create_engine, event
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from lecture_api.auth import ANONYMOUS, LOCAL, Viewer
from lecture_api.routes.search import search
from lecture_core.models import Base, Lecture, LectureStatus, User, Visibility
from lecture_core.settings import Settings

PUBLIC = [uuid.uuid4() for _ in range(100)]
PRIVATE, PENDING = uuid.uuid4(), uuid.uuid4()
OWNER = Viewer(user=User(id=uuid.uuid4(), subject="owner"))


@pytest.fixture
def db() -> Iterator[tuple[AsyncMock, Mock]]:
    engine = create_engine("sqlite://")
    Base.metadata.tables["lectures"].create(engine)
    with Session(engine) as session:
        for key in [*PUBLIC, PRIVATE, PENDING]:
            session.add(
                Lecture(
                    id=key,
                    title="test",
                    source_key="source",
                    source_filename="video.mp4",
                    content_type="video/mp4",
                    owner_id=OWNER.user_id,
                    visibility=Visibility.PRIVATE if key == PRIVATE else Visibility.PUBLIC,
                    status=LectureStatus.PROCESSING if key == PENDING else LectureStatus.READY,
                )
            )
        session.commit()
        reads = Mock()
        event.listen(engine, "before_cursor_execute", reads)
        yield AsyncMock(spec=AsyncSession, wraps=session), reads
    engine.dispose()


@pytest.mark.parametrize(
    ("viewer", "ids", "expected"),
    [
        (ANONYMOUS, [*PUBLIC, PENDING, PUBLIC[0]], PUBLIC),
        (OWNER, [PRIVATE, PENDING], [PRIVATE]),
        (LOCAL, [PRIVATE], [PRIVATE]),
        (ANONYMOUS, [PENDING], []),
        (ANONYMOUS, None, PUBLIC),
    ],
)
def test_one_read_releases_connection_before_search(
    db: tuple[AsyncMock, Mock],
    viewer: Viewer,
    ids: list[uuid.UUID] | None,
    expected: list[uuid.UUID],
) -> None:
    session, reads = db
    client = Mock()

    def retrieve(*args: object, **kwargs: object) -> list[object]:
        session.close.assert_awaited_once()
        return []

    client.search.side_effect = retrieve
    result = asyncio.run(search(client, Settings(), session, viewer, "test", lecture_id=ids))
    reads.assert_called_once()
    session.close.assert_awaited_once()
    if expected:
        client.search.assert_called_once()
        assert sorted(client.search.call_args.kwargs["lecture_ids"]) == sorted(expected)
    else:
        assert result.hits == []
        client.search.assert_not_called()


@pytest.mark.parametrize("denied", [PRIVATE, uuid.uuid4()])
def test_missing_or_private_id_denies_the_whole_search(
    db: tuple[AsyncMock, Mock], denied: uuid.UUID
) -> None:
    session, reads = db
    client = Mock()
    with pytest.raises(HTTPException) as caught:
        asyncio.run(search(client, Settings(), session, ANONYMOUS, "test", [PUBLIC[0], denied]))
    assert (caught.value.status_code, caught.value.detail) == (404, "Lecture not found.")
    reads.assert_called_once()
    client.search.assert_not_called()
