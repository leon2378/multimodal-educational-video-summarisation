"""Citation resolution across arbitrary streaming boundaries."""

import asyncio
from collections.abc import AsyncIterator

import pytest

from lecture_llm.references import resolve_references

REFS = {"S1": "01:30", "S2": "01:45", "S12": "1:02:03", "C1": "00:00"}


async def _stream(*parts: str) -> AsyncIterator[str]:
    for part in parts:
        yield part


async def _collect(*parts: str) -> str:
    return "".join([text async for text in resolve_references(_stream(*parts), REFS)])


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("One [S1] then [C1].", "One [01:30] then [00:00]."),
        ("[S12][S1]", "[1:02:03][01:30]"),
        ("[S1, S2] and [C1; S12]", "[01:30] [01:45] and [00:00] [1:02:03]"),
        ("[S1-S2] [S1 - S12]", "[01:30] [01:45] [01:30] [1:02:03]"),
        ("[S3] [S1, S9] [C1-S99] [S2]", "[S3] [S1, S9] [C1-S99] [01:45]"),
        ("**Bold [S1]** [S2](url)", "**Bold [01:30]** [S2](url)"),
        ("`[S1]` and [S1]", "`[S1]` and [01:30]"),
        ("```py\na[S2] = '`'\n```\n[C1]", "```py\na[S2] = '`'\n```\n[00:00]"),
    ],
)
def test_resolve_references_at_every_split(answer: str, expected: str) -> None:
    async def check() -> None:
        assert await _collect(*answer) == expected
        for index in range(len(answer) + 1):
            assert await _collect(answer[:index], "", answer[index:]) == expected

    asyncio.run(check())


@pytest.mark.parametrize(
    "literal",
    [
        "",
        "Plain text and [an explanation](https://example.org)\n",
        "[01:30] [1:02:03] [L2 00:00] [1, 2] [Set] [C1 is a chapter]",
        r"\[S1] and ``a[`S1`] [C1]``",
        "[s1] [S01] [S1,] [S] [S1 S2] [S1-2] [S12",
        "Ends with [",
    ],
)
def test_literal_brackets_and_incomplete_labels_survive(literal: str) -> None:
    assert asyncio.run(_collect(*literal)) == literal


def test_partial_label_does_not_delay_prose_or_buffer_unbounded_input() -> None:
    async def check() -> None:
        long_id = "S" + "1" * 1000
        stream = resolve_references(_stream("Here [", long_id, "] [S1]"), REFS)
        assert await anext(stream) == "Here "
        assert await anext(stream) == "[" + long_id
        assert "".join([text async for text in stream]) == "] [01:30]"

    asyncio.run(check())
