"""What processing produced: transcript, slides, timeline and study notes.

Each returns an empty list (or 404 for notes) until the lecture has been processed.
"""

import uuid
from collections.abc import Sequence

from fastapi import APIRouter, HTTPException, status
from sqlalchemy import select
from starlette.concurrency import run_in_threadpool

from lecture_api.access import lecture_or_404
from lecture_api.auth import ViewerDep
from lecture_api.deps import SessionDep, SettingsDep, StorageDep
from lecture_api.schemas import (
    NotesOut,
    SlideOut,
    SlideTextPart,
    TimelineSegmentOut,
    TimeSpan,
    TranscriptLineOut,
)
from lecture_core.latex import place_formulas
from lecture_core.models import SlideRow, SummaryRow, TimelineSegmentRow, TranscriptSegmentRow
from lecture_core.notes import StudyNotes
from lecture_core.storage import ObjectStorage
from lecture_core.timeline import SlideReading

router = APIRouter(prefix="/lectures", tags=["results"])


@router.get("/{lecture_id}/transcript")
async def transcript(
    lecture_id: uuid.UUID, session: SessionDep, viewer: ViewerDep
) -> list[TranscriptLineOut]:
    await lecture_or_404(session, lecture_id, viewer)
    # The player needs sentence timings. Leave per-word timestamps and scores in Postgres.
    line = TranscriptSegmentRow
    result = await session.execute(
        select(line.index, line.start_s, line.end_s, line.text)
        .where(line.lecture_id == lecture_id)
        .order_by(line.index)
    )
    rows = result.mappings().all()
    await session.close()
    return [TranscriptLineOut.model_validate(row) for row in rows]


@router.get("/{lecture_id}/slides")
async def slides(
    lecture_id: uuid.UUID,
    session: SessionDep,
    storage: StorageDep,
    settings: SettingsDep,
    viewer: ViewerDep,
) -> list[SlideOut]:
    """Image URLs are presigned, so the browser loads slides straight from storage."""
    await lecture_or_404(session, lecture_id, viewer)
    result = await session.scalars(
        select(SlideRow).where(SlideRow.lecture_id == lecture_id).order_by(SlideRow.slide_id)
    )
    # Detach the loaded rows and release the connection before waiting for a worker.
    rows = result.all()
    await session.close()
    if not rows:
        return []
    return await run_in_threadpool(_format_slides, rows, storage, settings.upload_url_ttl_s)


def _format_slides(
    rows: Sequence[SlideRow], storage: ObjectStorage, expires_in_s: int
) -> list[SlideOut]:
    """Format formulas and sign URLs in one worker dispatch per deck."""
    out = []
    for row in rows:
        # Through SlideReading, which tidies what the model wrote, as Q&A reads it.
        reading = SlideReading(
            slide_id=row.slide_id,
            title=row.title,
            text=row.text,
            figure_description=row.figure_description,
            latex=row.latex,
            code=row.code,
            reader=row.reader,
        )
        parts, elsewhere = place_formulas(reading.text, reading.latex)
        out.append(
            SlideOut(
                **reading.model_dump(),
                text_parts=[SlideTextPart(value=part.value, math=part.math) for part in parts],
                latex_not_in_text=elsewhere,
                image_url=storage.presign_get(row.image_key, expires_in_s),
                first_seen_s=row.first_seen_s,
                spans=[TimeSpan.model_validate(span) for span in row.spans],
            )
        )
    return out


@router.get("/{lecture_id}/timeline")
async def timeline(
    lecture_id: uuid.UUID, session: SessionDep, viewer: ViewerDep
) -> list[TimelineSegmentOut]:
    await lecture_or_404(session, lecture_id, viewer)
    segment = TimelineSegmentRow
    result = await session.execute(
        select(
            segment.segment_id, segment.start_s, segment.end_s, segment.transcript, segment.slide_id
        )
        .where(segment.lecture_id == lecture_id)
        .order_by(segment.index)
    )
    rows = result.mappings().all()
    await session.close()
    return [TimelineSegmentOut.model_validate(row) for row in rows]


@router.get("/{lecture_id}/notes")
async def notes(lecture_id: uuid.UUID, session: SessionDep, viewer: ViewerDep) -> NotesOut:
    await lecture_or_404(session, lecture_id, viewer)
    row = await session.get(SummaryRow, (lecture_id, "study_notes"))
    await session.close()
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No notes yet: process the lecture first.")
    return NotesOut(
        notes=StudyNotes.model_validate(row.content),
        model=row.model,
        run_id=row.run_id,
        created_at=row.created_at,
    )
