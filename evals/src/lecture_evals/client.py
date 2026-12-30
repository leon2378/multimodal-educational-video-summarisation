"""The eval suites call the running API like any client, so what they score is what users get."""

import json
import time
import uuid
from dataclasses import dataclass
from typing import Any

import httpx

from lecture_core.client import iter_lectures, json_body
from lecture_evals.golden import GoldenLecture


def get(client: httpx.Client, path: str, params: dict[str, Any] | None = None) -> Any:
    return json_body(client.get(path, params=params))


def find_lecture(client: httpx.Client, lecture: GoldenLecture) -> uuid.UUID:
    """The most recently processed lecture made from the dataset's video, found by its hash."""
    matches = [
        found
        for found in iter_lectures(client)
        if found["content_hash"] == lecture.video_sha256 and found["status"] == "ready"
    ]
    if not matches:
        raise LookupError(f"no processed lecture has the video {lecture.video}: process it first")
    return uuid.UUID(max(matches, key=lambda found: found["updated_at"])["id"])


@dataclass(frozen=True)
class TimedAnswer:
    events: list[dict[str, Any]]
    first_text_ms: float | None
    elapsed_ms: float


def ask(
    client: httpx.Client, lecture_id: uuid.UUID, question: str, *, fixture: bool = False
) -> TimedAnswer:
    """Time the entire HTTP request, including the initial database work and stream."""
    events: list[dict[str, Any]] = []
    first = None
    started = time.perf_counter()
    with client.stream(
        "POST",
        f"/v1/lectures/{lecture_id}/ask",
        json={"question": question},
        headers={"X-Lecture-Eval": "fixture" if fixture else "evidence"},
    ) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if line.startswith("data: "):
                event = json.loads(line.removeprefix("data: "))
                if first is None and event["type"] == "delta" and event["text"].strip():
                    first = (time.perf_counter() - started) * 1000
                events.append(event)
    if not events or events[-1]["type"] not in {"done", "error"}:
        raise RuntimeError("Answer stream ended before a terminal event")
    return TimedAnswer(events, first, (time.perf_counter() - started) * 1000)


def delete_thread(client: httpx.Client, thread_id: str) -> None:
    client.delete(f"/v1/threads/{thread_id}").raise_for_status()
