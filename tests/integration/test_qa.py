"""Phase 3b end to end: ask about a processed lecture, follow up, rate the answer.

The lecture is processed by the in-process workers, then answered by the fake Q&A model
(tests/unit/fakes.py), which cites the first sentence it's shown and one time outside every
passage.
"""

import asyncio
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from lecture_core.db import create_engine, create_sessionmaker
from lecture_core.models import TimelineSegmentRow
from lecture_core.settings import Settings
from lecture_llm.qa import FittedEvidence
from tests.integration.helpers import ask as ask_at
from tests.integration.helpers import upload_lecture
from tests.unit.fakes import FakeQA

pytestmark = pytest.mark.integration


def ask(
    client: TestClient, lecture_id: str, question: str, thread_id: str | None = None
) -> list[dict[str, Any]]:
    return ask_at(client, f"/v1/lectures/{lecture_id}/ask", question, thread_id)


def test_ask_adds_neighbours_from_the_same_lecture(
    processing_client: TestClient,
    processed_lecture: str,
    processing_settings: Settings,
    fake_qa: FakeQA,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = processing_client
    # A second lecture reuses a segment key but has different timing and speech.
    other = upload_lecture(client, b"other synthetic lecture", "Other")

    async def seed_other_lecture() -> None:
        engine = create_engine(processing_settings)
        try:
            async with create_sessionmaker(engine)() as session, session.begin():
                session.add(
                    TimelineSegmentRow(
                        lecture_id=uuid.UUID(other),
                        segment_id="s001",
                        index=1,
                        start_s=81.0,
                        end_s=85.0,
                        transcript="Unrelated speech",
                        slide_id=None,
                    )
                )
        finally:
            await engine.dispose()

    asyncio.run(seed_other_lecture())
    # Search supplies only s002. The surrounding passages must come from the timeline.
    monkeypatch.setattr(processing_settings, "qa_passages", 1)
    events = ask(client, processed_lecture, "big O notation")

    assert events[-1]["type"] == "done"
    sources = events[1]["sources"]
    assert [s["segment_id"] for s in sources] == ["s002", "s001", "s003"]
    assert {s["lecture_id"] for s in sources} == {processed_lecture}
    assert [s["score"] for s in sources[1:]] == [0.0, 0.0]
    assert [s["slide_title"] for s in sources[1:]] == ["Slide 0", "Slide 0"]
    answer = events[-1]["answer"]
    assert answer["sources"] == sources
    prompt = fake_qa.prompts[-1]
    assert "Unrelated speech" not in prompt
    assert "welcome back everyone" not in prompt
    assert prompt.index("today memoisation") < prompt.index("big O notation describes growth")
    assert prompt.index("big O notation describes growth") < prompt.index("so memoisation again")
    # The fake model cites the first sentence, now in the preceding passage.
    citation = answer["citations"][0]
    assert (citation["valid"], citation["segment_id"], citation["at_s"]) == (True, "s001", 2)
    assert not any(event["type"] in {"fixture", "evidence"} for event in events)
    evaluated = ask_at(
        client, f"/v1/lectures/{processed_lecture}/ask", "big O notation", evaluation="evidence"
    )
    snapshot = FittedEvidence.model_validate(evaluated[2]["evidence"])
    assert [p.segment_id for p in snapshot.passages] == ["s001", "s002", "s003"]
    assert snapshot.selection == ["context", "ranked", "context"]
    assert "\n\n".join(snapshot.blocks) in fake_qa.prompts[-1]
    assert snapshot.refs is not None
    assert snapshot.refs["S1"] == "00:02"
    assert (
        snapshot.revisions[processed_lecture]
        == client.get(f"/v1/lectures/{processed_lecture}/notes").json()["run_id"]
    )
    assert not any(event["type"] == "fixture" for event in evaluated)


def test_stream_and_saved_answer_drop_stray_numbers_beside_citations(
    processing_client: TestClient,
    processed_lecture: str,
    processing_settings: Settings,
    fake_qa: FakeQA,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def reply(_messages: object, _info: object) -> AsyncIterator[str]:
        yield "The lecture covers memoisation and growth [1"
        yield "] [S"
        yield "1] [S2]. Big O describes growth [S2] [8"
        yield "6]. Already calculated [7],"
        yield " [S2]. Keep items[1] and `values[86]`."

    # Searching for the middle passage puts its memoisation lead-in first in the prompt.
    monkeypatch.setattr(processing_settings, "qa_passages", 1)
    monkeypatch.setattr(fake_qa.model, "stream_function", reply)
    events = ask(processing_client, processed_lecture, "big O notation")

    assert events[-1]["type"] == "done"
    expected = (
        "The lecture covers memoisation and growth [00:02] [00:06]. "
        "Big O describes growth [00:06]. Already calculated [00:06]. "
        "Keep items[1] and `values[86]`."
    )
    assert "".join(e["text"] for e in events if e["type"] == "delta") == expected
    answer = events[-1]["answer"]
    assert answer["content"] == expected
    assert [(c["label"], c["segment_id"], c["valid"]) for c in answer["citations"]] == [
        ("[00:02]", "s001", True),
        ("[00:06]", "s002", True),
    ]
    thread = processing_client.get(f"/v1/threads/{events[0]['thread_id']}").json()
    saved = thread["messages"][-1]
    assert saved["content"] == expected
    assert saved["citations"] == answer["citations"]
    captured = ask_at(
        processing_client,
        f"/v1/lectures/{processed_lecture}/ask",
        "big O notation",
        evaluation="fixture",
    )
    assert captured[-2]["type"] == "fixture"
    assert "[1] [S1]" in "".join(captured[-2]["raw_deltas"])
    assert captured[-1]["answer"]["content"] == expected
    assert "raw_deltas" not in captured[-1]["answer"]


def test_quoted_evidence_for_one_claim_is_playable_in_the_stream_and_saved_thread(
    processing_client: TestClient,
    processed_lecture: str,
    processing_settings: Settings,
    fake_qa: FakeQA,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def reply(_messages: object, _info: object) -> AsyncIterator[str]:
        yield "The first two topics are related `"
        yield "[S1] [S"
        yield "2]`"
        yield ". Keep `a[S1]` literal. Growth comes second [S2]."

    monkeypatch.setattr(processing_settings, "qa_passages", 1)
    monkeypatch.setattr(fake_qa.model, "stream_function", reply)
    events = ask(processing_client, processed_lecture, "big O notation")
    expected = (
        "The first two topics are related [00:02] [00:06]. "
        "Keep `a[S1]` literal. Growth comes second [00:06]."
    )
    assert events[-1]["type"] == "done"
    assert "".join(e["text"] for e in events if e["type"] == "delta") == expected
    answer = events[-1]["answer"]
    assert answer["content"] == expected
    assert [(c["label"], c["segment_id"], c["valid"]) for c in answer["citations"]] == [
        ("[00:02]", "s001", True),
        ("[00:06]", "s002", True),
    ]
    saved = processing_client.get(f"/v1/threads/{events[0]['thread_id']}").json()["messages"][-1]
    assert saved["content"] == expected
    assert saved["citations"] == answer["citations"]


def test_verification_preserves_refusal_and_saves_only_the_streamed_warning(
    processing_client: TestClient,
    processed_lecture: str,
    processing_settings: Settings,
    fake_qa: FakeQA,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(processing_settings, "qa_verify_claims", True)
    refusal = "I couldn't find anything about that in this lecture."
    replies = iter((refusal, "Caching is free.", "Caching is free [S1]."))

    async def reply(_messages: object, _info: object) -> AsyncIterator[str]:
        for char in next(replies):
            yield char

    monkeypatch.setattr(fake_qa.model, "stream_function", reply)
    # All three queries retrieve evidence. Only a cited answer calls the fake verifier,
    # which returns UNSUPPORTED. A factual reply without links still needs a warning.
    for requests, warning in ((1, False), (1, True), (2, True)):
        events = ask(processing_client, processed_lecture, "Does memoisation cost nothing?")
        assert events[1]["sources"]
        assert events[-1]["type"] == "done"
        answer = events[-1]["answer"]
        text = "".join(e["text"] for e in events if e["type"] == "delta")
        assert text == answer["content"]
        assert text.count("**Check the sources.**") == int(warning)
        if not warning:
            assert text == refusal
        assert answer["usage"]["requests"] == requests
        thread = processing_client.get(f"/v1/threads/{events[0]['thread_id']}").json()
        saved = thread["messages"][-1]
        assert saved["content"] == text
        assert saved["citations"] == answer["citations"]
        assert saved["usage"] == answer["usage"]


def test_ask_follow_up_and_rate(
    processing_client: TestClient, processed_lecture: str, fake_qa: FakeQA
) -> None:
    lecture_id = processed_lecture
    client = processing_client

    events = ask(client, lecture_id, "What does memoisation store?")

    # The model also saw the lecture's outline, from its notes: their summary, then each
    # chapter's start and title, with the chapter's summary below.
    outline = fake_qa.prompts[-1].split("<outline>\n")[1].split("\n</outline>")[0]
    lines = outline.splitlines()
    assert lines[0].startswith("<summary>")
    titles = [line.split("] ", 1)[1] for line in lines if " [C" in line]
    assert titles == ["Memoisation", "Growth"]

    assert [e["type"] for e in events[:2]] == ["start", "sources"]
    assert events[-1]["type"] == "done"
    thread_id = events[0]["thread_id"]
    assert events[0]["question"]["content"] == "What does memoisation store?"
    sources = events[1]["sources"]
    assert sources
    assert {source["lecture_id"] for source in sources} == {lecture_id}
    answer = events[-1]["answer"]
    assert answer["content"] == "".join(e["text"] for e in events if e["type"] == "delta")
    # The first citation copies a sentence time from the passages; [59:59] is past the end.
    grounded, made_up = answer["citations"]
    assert (grounded["valid"], grounded["lecture_id"]) == (True, lecture_id)
    assert grounded["segment_id"] in {source["segment_id"] for source in sources}
    assert made_up == {
        "label": "[59:59]",
        "at_s": 3599.0,
        "lecture_id": None,
        "segment_id": None,
        "valid": False,
    }
    assert answer["search_query"] == "What does memoisation store?"
    assert 0 < answer["first_token_ms"] <= answer["total_ms"]
    assert answer["model"] == "function:fake-qa"
    assert answer["usage"]["requests"] == 1

    follow_up = ask(client, lecture_id, "Why does that help?", thread_id)

    assert follow_up[0]["thread_id"] == thread_id
    # Rewritten to stand on its own before searching.
    assert follow_up[1]["search_query"] == "Why does that help? (standalone)"

    thread = client.get(f"/v1/threads/{thread_id}").json()
    assert thread["title"] == "What does memoisation store?"
    assert [m["role"] for m in thread["messages"]] == ["user", "assistant"] * 2
    assert thread["messages"][1]["citations"] == answer["citations"]
    threads = client.get(f"/v1/lectures/{lecture_id}/threads").json()
    assert [t["id"] for t in threads] == [thread_id]

    answer_id = answer["id"]
    down = client.post(
        "/v1/feedback", json={"message_id": answer_id, "rating": "down", "reason": "Too short"}
    )
    assert down.status_code == 200, down.text
    assert (down.json()["rating"], down.json()["reason"]) == ("down", "Too short")
    up = client.post("/v1/feedback", json={"message_id": answer_id, "rating": "up"}).json()
    assert (up["rating"], up["reason"]) == ("up", None)  # replaces the earlier rating
    rated = client.get(f"/v1/threads/{thread_id}").json()["messages"][1]
    assert rated["feedback"]["rating"] == "up"
    question_id = thread["messages"][0]["id"]
    not_an_answer = {"message_id": question_id, "rating": "up"}
    assert client.post("/v1/feedback", json=not_an_answer).status_code == 404

    assert client.delete(f"/v1/threads/{thread_id}").status_code == 204
    assert client.get(f"/v1/threads/{thread_id}").status_code == 404
    assert client.get(f"/v1/lectures/{lecture_id}/threads").json() == []
    assert client.delete(f"/v1/threads/{thread_id}").status_code == 404


def test_a_failed_answer_is_saved_and_reported(
    processing_client: TestClient, processed_lecture: str, fake_qa: FakeQA
) -> None:
    lecture_id = processed_lecture
    fake_qa.fail = True

    events = ask(processing_client, lecture_id, "What is memoisation?")

    assert events[-1]["type"] == "error"
    assert events[-1]["detail"] == "The language model is busy right now. Try again in a minute."
    failed = events[-1]["answer"]
    assert (failed["content"], failed["error"]) == ("", events[-1]["detail"])

    fake_qa.fail = False
    follow_up = ask(processing_client, lecture_id, "And then?", events[0]["thread_id"])
    # A failed answer isn't history: there was nothing to follow up on, so no rewrite.
    assert follow_up[1]["search_query"] == "And then?"
    assert follow_up[-1]["type"] == "done"


def test_history_finds_recent_successes_behind_failed_requests(
    processing_client: TestClient, processed_lecture: str, fake_qa: FakeQA
) -> None:
    def send(question: str, thread: str | None = None) -> str:
        return str(ask(processing_client, processed_lecture, question, thread)[0]["thread_id"])

    thread = send("oldest")
    for text in ("recent1", "recent2", "recent3"):
        send(text, thread)
    fake_qa.fail = True
    for _ in range(4):
        send("unsuccessful", thread)
    fake_qa.fail = False
    send("Why?", thread)
    prompt = fake_qa.prompts[-1]
    assert "oldest" not in prompt
    assert "unsuccessful" not in prompt
    assert prompt.index("recent1") < prompt.index("recent2") < prompt.index("recent3")


def test_asking_needs_a_processed_lecture_and_its_own_thread(
    processing_client: TestClient, processed_lecture: str, synthetic_video: Path
) -> None:
    lecture_id = processed_lecture
    client = processing_client
    unprocessed = upload_lecture(client, synthetic_video.read_bytes(), "Not processed yet")
    body = {"question": "Why?"}

    assert client.post(f"/v1/lectures/{unprocessed}/ask", json=body).status_code == 409
    other_thread = {"question": "Why?", "thread_id": str(uuid.uuid4())}
    assert client.post(f"/v1/lectures/{lecture_id}/ask", json=other_thread).status_code == 404
    assert client.get(f"/v1/threads/{uuid.uuid4()}").status_code == 404
