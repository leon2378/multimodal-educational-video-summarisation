"""Search across processed lectures: hybrid retrieval with reranking (packages/rag)."""

import uuid
from typing import Annotated

import httpx
from fastapi import APIRouter, HTTPException, Query, status
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from sqlalchemy import select
from starlette.concurrency import run_in_threadpool

from lecture_api.access import course_or_404, readable
from lecture_api.auth import ViewerDep
from lecture_api.deps import SearcherDep, SessionDep, SettingsDep
from lecture_api.schemas import SearchHitOut, SearchResults
from lecture_core.models import Lecture, LectureStatus
from lecture_rag.search import SearchMode

router = APIRouter(tags=["search"])


@router.get("/search")
async def search(
    searcher: SearcherDep,
    settings: SettingsDep,
    session: SessionDep,
    viewer: ViewerDep,
    q: Annotated[str, Query(min_length=1, max_length=500, pattern=r"\S")],
    lecture_id: Annotated[
        list[uuid.UUID] | None, Query(description="Search only these lectures (repeatable).")
    ] = None,
    course_id: Annotated[
        uuid.UUID | None, Query(description="Search only the lectures in this course.")
    ] = None,
    limit: Annotated[int, Query(ge=1, le=20)] = 6,
    mode: Annotated[
        SearchMode | None,
        Query(description="Default: the server's `SEARCH_MODE`. `rerank` ranks best."),
    ] = None,
) -> SearchResults:
    """The passages that best match `q`, best first, each with its place in the video. Only
    lectures the caller may read are searched: the public ones, and their own."""
    mode = mode or SearchMode(settings.search_mode)
    if course_id is not None and lecture_id:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT, "Search a course or lectures, not both."
        )
    visible = readable(Lecture, viewer)
    if lecture_id:
        # Authorize every distinct ID before filtering by readiness. An inaccessible or
        # missing lecture must fail the whole request, even alongside a public hit.
        wanted = set(lecture_id)
        rows = await session.execute(
            select(Lecture.id, Lecture.status).where(visible, Lecture.id.in_(wanted))
        )
        lectures = rows.all()
        if len(lectures) != len(wanted):
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Lecture not found.")
        lecture_ids = [key for key, state in lectures if state == LectureStatus.READY]
    else:
        eligible = select(Lecture.id).where(visible, Lecture.status == LectureStatus.READY)
        if course_id is not None:
            await course_or_404(session, course_id, viewer)
            eligible = eligible.where(Lecture.course_id == course_id)
        lecture_ids = list(await session.scalars(eligible))
    # Release the database connection before waiting on the encoder and vector index.
    await session.close()
    if not lecture_ids:
        return SearchResults(query=q, mode=mode, hits=[])
    try:
        # The clients are synchronous (the workers share them), so run them off the event loop.
        hits = await run_in_threadpool(
            searcher.search, q, lecture_ids=lecture_ids, limit=limit, mode=mode
        )
    except (httpx.HTTPError, ResponseHandlingException, UnexpectedResponse) as error:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "Search is unavailable right now."
        ) from error
    return SearchResults(
        query=q, mode=mode, hits=[SearchHitOut.model_validate(hit.model_dump()) for hit in hits]
    )
