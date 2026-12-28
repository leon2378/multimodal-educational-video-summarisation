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
        # A model wrapped only the evidence for the first of two claims in inline code.
        (
            "Put `5` inside the parentheses `[S1] [S2] [S12]`. Use `float(3)` [S2].",
            "Put `5` inside the parentheses [01:30] [01:45] [1:02:03]. Use `float(3)` [01:45].",
        ),
        ("It doubles `[S1] [S2]`", "It doubles [01:30] [01:45]"),
        ("It doubles `[S1]\t[S2]`\nNext [S12]", "It doubles [01:30] [01:45]\nNext [1:02:03]"),
        ("Return `[S1] [S2]` [S1].", "Return `[S1] [S2]` [01:30]."),
        ("Use ``[S1] [S2]``. See [S1].", "Use ``[S1] [S2]``. See [01:30]."),
        # A model can put a stray number on either side of the evidence it actually cites.
        ("Data grows [S1] [S2] [1].", "Data grows [01:30] [01:45]."),
        ("Search is slow [1] [S1] [S2].", "Search is slow [01:30] [01:45]."),
        ("Nested loops [S1] [S2] [S12] [86].", "Nested loops [01:30] [01:45] [1:02:03]."),
        ("Cost is $O(n^2)$ [1] [S1] [S2] [S12].", "Cost is $O(n^2)$ [01:30] [01:45] [1:02:03]."),
        ("See this chapter [C1]\t[1]", "See this chapter [00:00]"),
        ("See this [S1] [7] [C1].", "See this [01:30] [00:00]."),
        ("Already calculated [7], [S1].", "Already calculated [01:30]."),
        ("Already calculated [7], [S1] [S2].", "Already calculated [01:30] [01:45]."),
        ("Found the name [Slide 3] [S2].", "Found the name [01:45]."),
        ("The result is [7], [S1].", "The result is [7], [01:30]."),
        ("The list [7], [S1].", "The list [7], [01:30]."),
        ("Print [7], [S1].", "Print [7], [01:30]."),
        ("Use [7], [S1].", "Use [7], [01:30]."),
        ("Append [7], [S1].", "Append [7], [01:30]."),
        ("The input [7], [S1].", "The input [7], [01:30]."),
        ("Write [Slide 3] [S1].", "Write [Slide 3] [01:30]."),
        ("The answer would be [7], [S1].", "The answer would be [7], [01:30]."),
        ("It stores a value `[S1] [S2]`.", "It stores a value [01:30] [01:45]."),
        ("Use xs[7], [S1].", "Use xs[7], [01:30]."),
        ("Read [7], [S1](url).", "Read [7], [S1](url)."),
        ("See [7], [S2] for details.", "See [7], [01:45] for details."),
        ("See [Slide 3](url) [S1].", "See [Slide 3](url) [01:30]."),
        ("Use `[Slide 3]` [S2].", "Use `[Slide 3]` [01:45]."),
        ("First [7], [8], [S2].", "First [7], [8], [01:45]."),
        ("Check [7], [S9].", "Check [7], [S9]."),
        # Keep literal brackets, including numbers beside a real citation.
        ("Use a[1] [S1] [S2].", "Use a[1] [01:30] [01:45]."),
        ("For [S1][1] [S2] [C1].", "For [01:30][1] [01:45] [00:00]."),
        ("Two examples [1] [2] [S1].", "Two examples [1] [2] [01:30]."),
        ("The result is [1] [S2].", "The result is [1] [01:45]."),
        ("The result is [1] [S1] [S2].", "The result is [1] [01:30] [01:45]."),
        ("Return [1] [S1] [S2].", "Return [1] [01:30] [01:45]."),
        ("x = [1] [S1] [S2].", "x = [1] [01:30] [01:45]."),
        ("[1] [S1] [S2].", "[1] [01:30] [01:45]."),
        ("Examples  \n[1] [S1] [S2].", "Examples  \n[1] [01:30] [01:45]."),
        ("Cost [1] [S1] [S2] per call.", "Cost [1] [01:30] [01:45] per call."),
        ("See [S1] [1] is the answer.", "See [01:30] [1] is the answer."),
        ("Read [1] [S1] [S99].", "Read [1] [01:30] [S99]."),
        ("Read [1] [S1] [S2", "Read [1] [01:30] [S2"),
        ("Return [1, 2] [S1] [S2].", "Return [1, 2] [01:30] [01:45]."),
        ("Return `[1]` [S1] [S2].", "Return `[1]` [01:30] [01:45]."),
        (r"Value \[1] [S1] [S2].", r"Value \[1] [01:30] [01:45]."),
        ("Read [S1] [S2] [1](url).", "Read [01:30] [01:45] [1](url)."),
        ("Read [1] [S1] [S2](url).", "Read [1] [01:30] [S2](url)."),
        ("First [S1] [S2]\n[1] Next", "First [01:30] [01:45]\n[1] Next"),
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
        "Literal [1] [01:30] [86] [L2 00:00] [1].",
        "Unknown [1] [S99] [86] and mixed [S1, S99] [1].",
        "Links [1] [S1](url) and [S2](url) [86].",
        "```py\na[1] = [S1] [86]\n```",
        "The code `[S1] [S2]`.",
        "Write the placeholders `[S1] [S2]`.",
        "These are the labels `[S1] [S2]`.",
        "Type `[S1] [S2]`.",
        "The exact string `[S1] [S2]`.",
        "Copy the literal text `[S1] [S2]`.",
        "Read the tokens `[S1] [S2]`.",
        "The claim holds `[S1] [S2]` in this case.",
        "The result is `[S1] [S2]`.",
        "Return `[S1] [S2]`.",
        "The example `[S1] [S2]` works.",
        "It doubles `[S1]`.",
        "It doubles `[S1] [S1]`.",
        "It doubles `[S1] [S99] [S2]`.",
        "It doubles `[S1] [S2] [S…]`.",
        "It doubles `[S1] [S2]",
        "It doubles `[S1] [S2]`(url).",
        "It doubles `[S1] [C1]`.",
        "It doubles `[S1][S2]`.",
        "It doubles `xs[S1] [S2]`.",
        "It doubles `[S1, S2]`.",
        "It doubles `[S1] [S2] [1]`.",
        "It doubles ``[S1] [S2]``.",
        "It doubles ```\nSome text `[S1] [S2]`.\n```",
        "`[S1] [S2]`.",
        "x = `[S1] [S2]`.",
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


def test_inline_code_streams_without_waiting_for_a_closing_tick() -> None:
    async def check() -> None:
        long_span = "`[S1]" + " " * 1000
        stream = resolve_references(_stream("Here ", long_span, "[S2]`. See [S1]."), REFS)
        assert await anext(stream) == "Here "
        assert await anext(stream) == long_span
        assert "".join([text async for text in stream]) == "[S2]`. See [01:30]."

    asyncio.run(check())


def test_long_citation_sequences_and_gaps_are_streamed_incrementally() -> None:
    async def check() -> None:
        seen_end = False

        async def parts() -> AsyncIterator[str]:
            nonlocal seen_end
            yield "[S1] " * 100
            seen_end = True
            yield " " * 1000 + "[S2]."

        stream = resolve_references(parts(), REFS)
        first = await anext(stream)
        assert first.startswith("[01:30]")
        assert not seen_end
        answer = first + "".join([delta async for delta in stream])
        assert answer == "[01:30] " * 100 + " " * 1000 + "[01:45]."

    asyncio.run(check())
