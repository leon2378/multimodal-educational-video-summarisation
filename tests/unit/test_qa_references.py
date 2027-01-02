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
        (
            "Arguments are passed [S1, slide 5], then stored.",
            "Arguments are passed [01:30], then stored.",
        ),
        ("Arguments [S99, slide 1].", "Arguments [S99, slide 1]."),
        ("Use [S1, slide 5].", "Use [S1, slide 5]."),
        ("[S1, slide 5](url)", "[S1, slide 5](url)"),
        ("[S1-S2] [S1 - S12]", "[01:30] [01:45] [01:30] [1:02:03]"),
        ("[S3] [S1, S9] [C1-S99] [S2]", "[S3] [S1, S9] [C1-S99] [01:45]"),
        ("**Bold [S1]** [S2](url)", "**Bold [01:30]** [S2](url)"),
        ("`[S1]` and [S1]", "`[S1]` and [01:30]"),
        (
            "It says ``no match'' [S1] and stops [S2].",
            "It says “no match” [01:30] and stops [01:45].",
        ),
        ("It says ``no match`` [S1].", "It says ``no match`` [01:30]."),
        ("It uses ``word''`` [S1].", "It uses ``word''`` [01:30]."),
        ("It uses ``x[S1] = ''`` [S2].", "It uses ``x[S1] = ''`` [01:45]."),
        (
            "```py\nprint(\"``word'' [S1]\")\n```\n[S2]",
            "```py\nprint(\"``word'' [S1]\")\n```\n[01:45]",
        ),
        (
            "A result [S1]. The value is `'A+'` [C1: Code on slide 1].",
            "A result [01:30]. The value is `'A+'`.",
        ),
        ("```py\na[S2] = '`'\n```\n[C1]", "```py\na[S2] = '`'\n```\n[00:00]"),
        ("~~~py\na[S2] = '`'\n~~~\n[C1]", "~~~py\na[S2] = '`'\n~~~\n[00:00]"),
        (
            "Before [S1].\r\n   ~~~~ lang [S2]\r\n[C1]\r\n ~~~~~ \t\r\nAfter [S2].",
            "Before [01:30].\r\n   ~~~~ lang [S2]\r\n[C1]\r\n ~~~~~ \t\r\nAfter [01:45].",
        ),
        (
            "~~~~\n~~~\n[S1]\n~~~~ text\n[C1]\n    ~~~~\n[S2]\n~~~~\n[S12]",
            "~~~~\n~~~\n[S1]\n~~~~ text\n[C1]\n    ~~~~\n[S2]\n~~~~\n[1:02:03]",
        ),
        (
            "~~~\n\\~~~\n[S1]\n```\n[S2]\n~~~\n[S1]",
            "~~~\n\\~~~\n[S1]\n```\n[S2]\n~~~\n[01:30]",
        ),
        ("```\n~~~\n[S2]\n```\n[S1]", "```\n~~~\n[S2]\n```\n[01:30]"),
        ("\\~~~~\n[S1]\n    ~~~\n[S2]", "\\~~~~\n[01:30]\n    ~~~\n[01:45]"),
        ("a ~~~ [S1] ~~~\n~~[S2]~~", "a ~~~ [01:30] ~~~\n~~[01:45]~~"),
        ("Intro [S1].\n~~~\nCode [S337]. [S2]", "Intro [01:30].\n~~~\nCode [S337]. [S2]"),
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
        (
            "It recurs [S1] as `step(k)` [Slide 2], then stops.",
            "It recurs [01:30] as `step(k)`, then stops.",
        ),
        ("Keep letters [S2] (`'abc'`) [slide 4].", "Keep letters [01:45] (`'abc'`)."),
        (
            "Repeat [S1] `while b > 0:` [Slide 2]:\n- Subtract one [S2].",
            "Repeat [01:30] `while b > 0:`:\n- Subtract one [01:45].",
        ),
        (
            "Repeat [01:30] `while b > 0:` [Slide 2]:\n- Subtract one [01:45].",
            "Repeat [01:30] `while b > 0:`:\n- Subtract one [01:45].",
        ),
        ("Repeat `while b > 0:` [Slide 2]:", "Repeat `while b > 0:` [Slide 2]:"),
        (
            "Repeat [04:50] `while b > 0:` [Slide 2]:",
            "Repeat [04:50] `while b > 0:` [Slide 2]:",
        ),
        ("Cited [S1]. Label [Slide 2]:", "Cited [01:30]. Label [Slide 2]:"),
        ("Cited [S1]. Use `[Slide 2]`:", "Cited [01:30]. Use `[Slide 2]`:"),
        ("Cited [S1]. `x` [Slide 2, 3]:", "Cited [01:30]. `x` [Slide 2, 3]:"),
        ("Cited [S1]. `x` [Slide 2](url):", "Cited [01:30]. `x` [Slide 2](url):"),
        ("Here [S1] [S1] [S2]. Again [S2].", "Here [01:30] [01:45]. Again [01:45]."),
        ("Here [S1,S1] [S1,S2].", "Here [01:30] [01:45]."),
        ("Quoted `[S1] [S1]` [S1].", "Quoted `[S1] [S1]` [01:30]."),
        ("See [S1] and `run()` [Slide 2](url).", "See [01:30] and `run()` [Slide 2](url)."),
        # Unissued labels after a cited explanation must not become playback links.
        (
            "Use a for loop [S1]. Remove the original counter [S337], indexing and the loop [S2].",
            "Use a for loop [01:30]. Remove the original counter, indexing and the loop [01:45].",
        ),
        (
            "Use negative indexing [S1]. `s[-2]` selects the second-to-last character [Slide 2].",
            "Use negative indexing [01:30]. `s[-2]` selects the second-to-last character.",
        ),
        (
            "The loop runs n times [S1]. It needs n passes in the worst case [slide 4]. "
            "The loops are nested [S1] [S2] [slide 4].",
            "The loop runs n times [01:30]. It needs n passes in the worst case. "
            "The loops are nested [01:30] [01:45].",
        ),
        (
            "Data sets grow [S1] [S2]. Simple solutions may not scale in an acceptable manner [1].",
            "Data sets grow [01:30] [01:45]. "
            "Simple solutions may not scale in an acceptable manner.",
        ),
        (
            "They agree [S1]. The second claim also holds [C9]",
            "They agree [01:30]. The second claim also holds",
        ),
        ("This is slow [slide 3] [S1].", "This is slow [01:30]."),
        (
            "Already cited [S1]. It doubles `[S1] [S2]`.",
            "Already cited [01:30]. It doubles [01:30] [01:45].",
        ),
        (
            "It doubles `[S1] [S2]`. Both terms then grow [S99].",
            "It doubles [01:30] [01:45]. Both terms then grow.",
        ),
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
        ("The list contains [7], [S1].", "The list contains [7], [01:30]."),
        ("The final item equals [1] [S1] [S2].", "The final item equals [1] [01:30] [01:45]."),
        ("It stores [1] [S1] [S2].", "It stores [1] [01:30] [01:45]."),
        ("Repeated [S1][S1]. Next [S1].", "Repeated [01:30]. Next [01:30]."),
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
        "The first item is [1].",
        "This function returns the list [1].",
        "Use the indices s[0] and s[1].",
        "The first list contains [1].",
        "The list has only one element [1].",
        "Use a singleton array [1].",
        "The first item should equal [1].",
        "As an example we initialize to [1].",
        "The teacher suggests using [1].",
        "The answer should become [1].",
        "The exact label [S337].",
        "The token is called [S337].",
        "Write [slide 4].",
        "The code is `[S337]`, then `[slide 4]`.",
        "The order is $x [1]$.",
        "A citation in prose [S337](https://example.org).",
        "A citation in prose [slide 4](url).",
        "A citation in prose [1](url).",
        "The clause ends here [S1, S337].",
        "The claim might have a note [1] in the middle.",
        "The chapter concerns lists [S337",
        r"The rest is escaped \[S337].",
        "The code follows\n```py\nassert x == [1]\n```",
        "The trailing spaces stay   ",
    ],
)
def test_literal_brackets_after_evidence_survive(literal: str) -> None:
    actual = asyncio.run(_collect("Cited [S1]. ", *literal))
    assert actual == "Cited [01:30]. " + literal


@pytest.mark.parametrize(
    "literal",
    [
        "",
        "Plain text and [an explanation](https://example.org)\n",
        "[01:30] [1:02:03] [L2 00:00] [1, 2] [Set] [C1 is a chapter]",
        "Literal [1] [01:30] [86] [L2 00:00] [1].",
        "Unknown [1] [S99] [86] and mixed [S1, S99] [1].",
        "This could be a literal [S99].",
        "It doubles `[S1] [S99]`. Keep the marker [S99].",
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


def test_distinct_sources_can_share_the_same_playback_second() -> None:
    async def check() -> None:
        refs = {"S1": "00:45", "S2": "00:45", "C1": "00:45"}
        stream = resolve_references(_stream(*"Claim [S1, S2] [C1]. Next [S2]."), refs)
        assert "".join([part async for part in stream]) == "Claim [00:45]. Next [00:45]."

    asyncio.run(check())


def test_quoted_speech_ids_require_matching_prose_and_issued_evidence() -> None:
    speech = {
        "S1": ("It performs a lot of calculations.", ""),
        "S2": ("A billion calculations per second.", "S1"),
        "S12": ("That is really fast.", "S2"),
    }
    raw = "It performs calculations `[S1]` at a rate of a billion per second `[S2]`."
    expected = "It performs calculations [01:30] at a rate of a billion per second [01:45]."

    async def check() -> None:
        for pos in range(len(raw) + 1):
            stream = resolve_references(_stream(raw[:pos], raw[pos:]), REFS, speech=speech)
            assert "".join([part async for part in stream]) == expected
        late = "It can do a billion calculations per second `[S12]`."
        stream = resolve_references(_stream(*late), REFS, speech=speech)
        assert (
            "".join([part async for part in stream])
            == "It can do a billion calculations per second [01:45]."
        )
        for keep in (
            "It performs calculations `[S12]`.",
            "It performs calculations `[S9]`.",
            "The code for calculations uses the label `[S1]`.",
            "It performs calculations `[S1]`(url).",
            "~~~\nIt performs calculations `[S1]`.\n~~~",
            "It performs calculations ``[S1]``.",
        ):
            stream = resolve_references(_stream(*keep), REFS, speech=speech)
            assert "".join([part async for part in stream]) == keep

    asyncio.run(check())


def test_mixed_slide_label_does_not_link_to_unrelated_speech() -> None:
    async def check() -> None:
        raw = "Lists are stored [S1]. Pass them as arguments [S2, slide 2], then use the index."
        speech = {"S1": ("Lists are stored.", ""), "S2": ("The value is zero.", "")}
        stream = resolve_references(_stream(*raw), REFS, speech=speech)
        assert "".join([part async for part in stream]) == (
            "Lists are stored [01:30]. Pass them as arguments, then use the index."
        )
        speech["S2"] = ("We pass the lists as arguments.", "")
        stream = resolve_references(_stream(*raw), REFS, speech=speech)
        assert "".join([part async for part in stream]) == (
            "Lists are stored [01:30]. Pass them as arguments [01:45], then use the index."
        )

    asyncio.run(check())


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


def test_tilde_fence_streams_without_waiting_for_a_closing_line() -> None:
    async def check() -> None:
        opening = "  ~~~py\n"
        code = "xs[S1]" * 1000
        stream = resolve_references(_stream(opening, code, "\n~~~\n[S2]"), REFS)
        assert await anext(stream) == opening
        assert await anext(stream) == code
        assert "".join([text async for text in stream]) == "\n~~~\n[01:45]"

    asyncio.run(check())


def test_long_citation_sequences_and_gaps_are_streamed_incrementally() -> None:
    async def check() -> None:
        seen_end = False

        async def parts() -> AsyncIterator[str]:
            nonlocal seen_end
            yield "[S1] [S2] " * 50
            seen_end = True
            yield " " * 1000 + "[S2]."

        stream = resolve_references(parts(), REFS)
        first = await anext(stream)
        assert first.startswith("[01:30]")
        assert not seen_end
        answer = first + "".join([delta async for delta in stream])
        assert answer == "[01:30] [01:45] " * 50 + " " * 1000 + "[01:45]."

    asyncio.run(check())
