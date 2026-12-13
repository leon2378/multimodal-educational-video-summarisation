"""Prepare local thumbs-down questions for human review without saving chat transcripts."""

import argparse
import asyncio
from collections.abc import Iterable, Sequence
from pathlib import Path

from sqlalchemy import select

from lecture_core.db import create_engine, create_sessionmaker
from lecture_core.models import Feedback, Lecture, QAMessage, QAThread, Rating
from lecture_core.settings import Settings
from lecture_evals.golden import GoldenQuestion, GoldenSet


def draft(base: GoldenSet, queries: Iterable[str | None]) -> GoldenSet:
    seen = {q.question.casefold() for q in base.questions}
    questions: list[GoldenQuestion] = []
    for query in queries:
        text = " ".join((query or "").split())
        if not text or text.casefold() in seen:
            continue
        seen.add(text.casefold())
        questions.append(
            GoldenQuestion(
                id=f"review-{len(questions) + 1}",
                kind="feedback",
                question=text,
                answer=None,
                spans=[],
            )
        )
    return base.model_copy(update={"questions": questions, "status": "needs-review"})


async def _collect(base: GoldenSet) -> GoldenSet:
    settings = Settings()
    if settings.auth_issuer:
        raise ValueError("Feedback export is for the single-user local stack only")
    engine = create_engine(settings)
    try:
        async with create_sessionmaker(engine)() as session:
            queries = await session.scalars(
                select(QAMessage.search_query)
                .join(Feedback, Feedback.message_id == QAMessage.id)
                .join(QAThread, QAThread.id == QAMessage.thread_id)
                .join(Lecture, Lecture.id == QAThread.lecture_id)
                .where(
                    Lecture.content_hash == base.lecture.video_sha256,
                    QAThread.user_id.is_(None),
                    Feedback.rating == Rating.DOWN,
                )
                .order_by(Feedback.updated_at.desc())
                .limit(100)
            )
            return draft(base, queries)
    finally:
        await engine.dispose()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("golden", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    result = asyncio.run(_collect(GoldenSet.load(args.golden)))
    if result.questions:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as out:
            out.write(result.model_dump_json(indent=2) + "\\n")
    print(f"{len(result.questions)} questions to review")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
