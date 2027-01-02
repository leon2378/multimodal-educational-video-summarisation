"""Q&A stream errors and verification warnings with offline model and database doubles."""

import asyncio
import json
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import httpx
import pytest
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models.function import AgentInfo
from sqlalchemy.ext.asyncio import AsyncSession

from lecture_api.routes import qa
from lecture_core.models import MessageRole, QAMessage
from lecture_core.qa import ChatTurn
from lecture_core.settings import Settings
from lecture_llm.qa import AnswerLLM, QAPrompts
from lecture_rag.index import Hit
from lecture_rag.search import Searcher
from tests.unit.fakes import FakeQA

PROMPTS = QAPrompts.load(Path(__file__).resolve().parents[2] / "prompts/qa")


async def _events(
    reply: str = "",
    *,
    course: bool = False,
    rewrite_error: Exception | None = None,
    search_error: Exception | None = None,
    stream_error: Exception | None = None,
    stop_at: str | None = None,
) -> list[dict[str, Any]]:
    class ScriptedQA(FakeQA):
        def _rewrite(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if rewrite_error:
                raise rewrite_error
            return super()._rewrite(messages, info)

        async def _answer(
            self, messages: list[ModelMessage], info: AgentInfo
        ) -> AsyncIterator[str]:
            yield reply
            if stream_error:
                raise stream_error

    answerer = AnswerLLM(ScriptedQA().model, PROMPTS)
    previous = ChatTurn(question="What does it do?", answer="It stores results.")
    lecture = uuid.uuid4()
    scope = qa._Scope(
        lecture_ids=[lecture],
        titles={lecture: "Algorithms"},
        course_id=uuid.uuid4() if course else None,
        numbers={lecture: 1},
    )
    hit = Hit(
        lecture_id=lecture,
        segment_id="s1",
        start_s=2,
        end_s=8,
        slide_id=None,
        slide_title=None,
        chapter=None,
        transcript="Memoisation stores results.",
        text="Memoisation stores results.",
        score=1,
    )
    searcher = Mock(spec=Searcher)
    search = searcher.search_course if course else searcher.search
    search.side_effect = search_error
    search.return_value = [hit]
    question = QAMessage(
        id=uuid.uuid4(),
        thread_id=uuid.uuid4(),
        role=MessageRole.USER,
        content="Who wrote the algorithm?",
        created_at=datetime.now(UTC),
    )
    session = MagicMock(spec=AsyncSession)
    session.__aenter__.return_value = session
    session.get.return_value = None
    session.execute.return_value = MagicMock()  # No neighbours. Use the hit's transcript.

    def save(row: QAMessage) -> None:
        row.id = uuid.uuid4()
        row.created_at = datetime.now(UTC)

    session.add.side_effect = save
    stream = qa._answer(
        question=question,
        history=[previous] if rewrite_error or stop_at else [],
        scope=scope,
        sessionmaker=Mock(return_value=session),
        searcher=searcher,
        answerer=answerer,
        settings=Settings(qa_verify_claims=True),
    )
    events = []
    async for line in stream:
        event = json.loads(line.removeprefix("data: "))
        events.append(event)
        if stop_at == event["type"]:
            await stream.aclose()
            session.add.assert_not_called()
            return events
    session.add.assert_called_once()
    saved = session.add.call_args.args[0]
    assert saved.content == "".join(e["text"] for e in events if e["type"] == "delta")
    assert events[-1]["answer"]["content"] == saved.content
    assert events[-1]["answer"]["error"] == saved.error
    return events


@pytest.mark.parametrize("stop", ["sources", "delta"])
def test_stop_records_completed_rewrite_and_leaves_incomplete_call_pending(stop: str) -> None:
    ledger = Mock()
    ledger.start = AsyncMock(side_effect=[uuid.uuid4(), uuid.uuid4()])
    ledger.settle = AsyncMock()
    with patch.object(qa, "UsageLedger", return_value=ledger):
        events = asyncio.run(_events("First words. ", stop_at=stop))
    assert events[-1]["type"] == stop
    expected = ["rewrite", "answer"] if stop == "delta" else ["rewrite"]
    assert [call.args[0] for call in ledger.start.await_args_list] == expected
    ledger.settle.assert_awaited_once()
    assert ledger.settle.await_args.args[1].requests == 1


@pytest.mark.parametrize(
    "error", [httpx.ReadTimeout("upstream"), TimeoutError(), ModelHTTPError(408, "fake")]
)
def test_rewrite_timeout_is_not_a_search_error(error: Exception) -> None:
    events = asyncio.run(_events(rewrite_error=error))
    assert [e["type"] for e in events] == ["start", "error"]
    assert events[-1]["detail"] == "The language model timed out. Please try again."
    assert events[-1]["answer"]["error"] == events[-1]["detail"]


@pytest.mark.parametrize("course", [False, True])
def test_search_timeout_still_identifies_search(course: bool) -> None:
    events = asyncio.run(_events(search_error=httpx.ReadTimeout("upstream"), course=course))
    assert [e["type"] for e in events] == ["start", "error"]
    assert events[-1]["detail"] == "Search is unavailable right now."


@pytest.mark.parametrize(
    ("error", "detail"),
    [
        (httpx.ReadTimeout("upstream"), "The language model timed out. Please try again."),
        (TimeoutError(), "The language model timed out. Please try again."),
        (
            httpx.HTTPStatusError(
                "gateway timeout",
                request=httpx.Request("POST", "https://model.invalid"),
                response=httpx.Response(504),
            ),
            "The language model timed out. Please try again.",
        ),
        (httpx.ConnectError("upstream"), "The language model is unavailable. Please try again."),
        (
            ModelHTTPError(429, "fake"),
            "The language model is busy right now. Try again in a minute.",
        ),
    ],
)
def test_interrupted_answer_keeps_partial_text(error: Exception, detail: str) -> None:
    events = asyncio.run(_events("See [S1].", stream_error=error))
    assert [e["type"] for e in events] == ["start", "sources", "delta", "error"]
    assert events[-1]["detail"] == detail
    assert events[-1]["answer"]["content"] == "See [00:02]."
    assert events[-1]["answer"]["citations"][0]["valid"]


@pytest.mark.parametrize("course", [False, True])
def test_verifier_accepts_uncited_refusal_despite_retrieving_passages(course: bool) -> None:
    where = "course" if course else "lecture"
    reply = f"I couldn't find anything about that in this {where}."
    events = asyncio.run(_events(reply, course=course))
    assert events[1]["sources"]
    assert events[-1]["type"] == "done"
    assert events[-1]["answer"]["content"] == reply
    assert events[-1]["answer"]["citations"] == []
    assert events[-1]["answer"]["usage"]["requests"] == 1


def test_verifier_still_warns_on_uncited_claim() -> None:
    events = asyncio.run(_events("The lecturer wrote the algorithm."))
    assert events[-1]["type"] == "done"
    assert "Some claims could not be verified" in events[-1]["answer"]["content"]
    assert events[-1]["answer"]["usage"]["requests"] == 1
