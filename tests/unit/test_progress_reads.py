"""Progress streams must not pin a DB connection or poll once per viewer."""

import asyncio
import uuid
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from temporalio.api.workflowservice.v1 import DescribeTaskQueueResponse

from lecture_api.deps import get_temporal
from lecture_api.routes import processing
from lecture_api.schemas import ProgressEvent
from lecture_core.models import LectureStatus, PipelineRun
from lecture_core.processing import QUEUE_CPU, Progress


def test_waiting_without_pollers_stays_running() -> None:
    temporal = MagicMock()
    temporal.namespace = "default"
    temporal.workflow_service.describe_task_queue = AsyncMock(
        return_value=DescribeTaskQueueResponse()
    )
    run = PipelineRun(started_at=datetime.now(UTC) - timedelta(seconds=15))
    progress = Progress()

    asyncio.run(processing._queue_status(temporal, run, progress))

    assert progress.status == "running"
    assert progress.waiting_seconds is not None
    assert progress.waiting_seconds >= 15
    assert progress.missing_pollers == [QUEUE_CPU]


@pytest.mark.parametrize("allowed", [True, False])
def test_stream_releases_authorization_before_polling(allowed: bool) -> None:
    app = FastAPI()
    app.include_router(processing.router)
    app.state.settings = MagicMock()
    app.state.verifier = None
    app.dependency_overrides[get_temporal] = lambda: MagicMock()
    authorization = AsyncMock(spec=AsyncSession)
    authorization.get.return_value = MagicMock() if allowed else None
    poll = AsyncMock(spec=AsyncSession)

    async def read_latest(statement: object) -> MagicMock:
        authorization.close.assert_awaited_once()
        result = MagicMock()
        result.one_or_none.return_value = (LectureStatus.READY, None)
        return result

    poll.execute.side_effect = read_latest
    sessions = [authorization, poll]
    for session in sessions:
        session.__aenter__.return_value = session
    app.state.sessionmaker = MagicMock(side_effect=sessions)
    with TestClient(app) as client:
        response = client.get(f"/lectures/{uuid.uuid4()}/events")
    if allowed:
        assert response.status_code == 200
        assert '"lecture_status":"ready"' in response.text
        poll.execute.assert_awaited_once()
    else:
        assert response.status_code == 404
        poll.execute.assert_not_awaited()


def test_progress_poll_shares_running_result_but_never_reuses_a_terminal_event() -> None:
    lecture_id = uuid.uuid4()
    running = ProgressEvent(
        lecture_status=LectureStatus.PROCESSING, run_id=uuid.uuid4(), progress=Progress()
    )
    done = ProgressEvent(
        lecture_status=LectureStatus.READY,
        run_id=running.run_id,
        progress=Progress(status="succeeded"),
    )
    poll = processing._ProgressPoll()
    maker = MagicMock(spec=async_sessionmaker)
    temporal = MagicMock()

    async def check() -> None:
        with patch.object(
            processing, "_progress_event", side_effect=[running, done, running]
        ) as read:
            viewers = await asyncio.gather(
                *(poll.read(maker, temporal, lecture_id) for _ in range(5))
            )
            assert viewers == [running] * 5
            read.assert_awaited_once()
            poll.expires = 0
            assert await poll.read(maker, temporal, lecture_id) == done
            assert await poll.read(maker, temporal, lecture_id) == running
            assert read.await_count == 3

    asyncio.run(check())
