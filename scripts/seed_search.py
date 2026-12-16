"""Index saved passages inside the disposable benchmark CPU worker, without an LLM."""

import asyncio
import json
import math
import os
import re
import sys
from contextlib import closing
from uuid import UUID


async def seed(lecture_id: UUID, passages: list[dict]) -> None:
    from sqlalchemy import select

    from lecture_core.db import create_engine, create_sessionmaker
    from lecture_core.models import Lecture, LectureStatus, Visibility
    from lecture_core.settings import Settings
    from lecture_rag.chunks import Chunk
    from lecture_rag.encoders import embed_chunks
    from lecture_rag.services import SearchServices

    chunks = [
        Chunk(
            segment_id=f"s{i}",
            start_s=p["start"],
            end_s=p["end"],
            slide_id=None,
            slide_title=None,
            transcript=p["text"],
            text=p["text"],
        )
        for i, p in enumerate(passages)
    ]
    if not chunks or any(
        not c.text.strip() or not 0 <= c.start_s < c.end_s < math.inf for c in chunks
    ):
        raise ValueError("Expected nonempty passages with valid time ranges")

    settings = Settings()
    engine = create_engine(settings)
    try:
        async with create_sessionmaker(engine).begin() as session:
            if await session.scalar(select(Lecture.id).limit(1)) is not None:
                raise RuntimeError("The benchmark requires an empty lecture database")
            session.add(
                Lecture(
                    id=lecture_id,
                    title="Search benchmark",
                    status=LectureStatus.READY,
                    visibility=Visibility.PUBLIC,
                    source_key=f"benchmark/{lecture_id}",
                    source_filename="benchmark.mp4",
                    content_type="video/mp4",
                )
            )
            # Reserve the new ID before writing any points. Commit only after indexing.
            await session.flush()
            with closing(SearchServices.from_settings(settings)) as services:
                embedded = embed_chunks(chunks, services.dense, services.sparse)
                services.index.replace_lecture(lecture_id, embedded.chunks, [])
    finally:
        await engine.dispose()


if __name__ == "__main__":
    if not re.fullmatch(r"lecture-test-[0-9a-f]{12}", os.getenv("BENCHMARK_PROJECT", "")):
        raise SystemExit("Run this helper inside the disposable benchmark worker only")
    asyncio.run(seed(UUID(sys.argv[1]), json.load(sys.stdin)))
