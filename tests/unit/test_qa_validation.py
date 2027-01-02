"""Stream deliberately flawed model answers through the same path used for playback."""

import asyncio
from collections.abc import AsyncIterator

import pytest
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo

from lecture_core.qa import Outline, Passage
from lecture_llm.agents import Usage
from tests.unit.fakes import FakeQA
from tests.unit.test_qa import _answerer, _excerpt


def _answer(question: str, reply: str, *evidence: Passage, outline: Outline | None = None) -> str:
    class Replay(FakeQA):
        async def _answer(
            self, messages: list[ModelMessage], info: AgentInfo
        ) -> AsyncIterator[str]:
            for char in reply:
                yield char

    async def collect() -> str:
        usage = Usage()
        stream = _answerer(Replay()).stream_answer(question, evidence, [], usage, outline)
        answer = "".join([part async for part in stream])
        assert usage.requests == 1
        return answer

    return asyncio.run(collect())


_ACTIONS = "Which six primitive operations does the lecturer name?"


def test_infix_syntax_uses_the_expression_even_when_speech_reverses_the_terms() -> None:
    q = "What does adding a number to a word show about syntax and static semantics?"
    p = _excerpt(
        20,
        "The syntax is OK because you have operator, operand, operator.",
        "This operation makes no sense for a word and a number.",
        slide='2 * 5 is syntactically valid\n5 + "AB" is a static semantic error',
    )
    reply = (
        'It follows the `operator, operand, operator` pattern [S1], but "it does not work" [S2].'
    )
    fixed = _answer(q, reply, p)
    assert "places the operator between two operands [00:20]" in fixed
    assert '"it does not work" [00:21].' in fixed
    assert "operator, operand, operator" in _answer(q, reply, p.model_copy(update={"slide": None}))
    quoted = 'The lecturer says "it follows the `operator, operand, operator` pattern [S1]".'
    assert "operator, operand, operator" in _answer(q, quoted, p)
    assert "operator, operand, operator" in _answer(q, reply.replace("S1", "S2"), p)


def test_infix_replaces_a_repeated_speech_slip_with_the_worked_syntax() -> None:
    q = "What does adding a number to a word show about syntax and static semantics?"
    p = _excerpt(
        20,
        "Operator, operand, operator is okay.",
        "Syntax is OK because you have operator, operand, operator.",
        slide='2 * 5 is syntactically valid\n5 + "AB" is a static semantic error',
    )
    reply = (
        '- `5 + "AB"` has valid syntax [S2] because it follows an `operator, operand, operator` '
        "structure (with the lecturer noting `operator, operand, operator` is okay) [S1]."
    )
    assert _answer(q, reply, p) == (
        '- `5 + "AB"` has valid syntax [00:21] because it places the operator between two '
        "operands [00:20]."
    )
    assert "operator, operand, operator" in _answer(q, "She says " + reply, p)


def test_infix_preserves_literal_quotes_and_checks_all_cited_lines() -> None:
    q = "What does adding a word to a number show about syntax and static semantics?"
    p = _excerpt(
        20,
        "The expression has the form operator, operand, operator.",
        "Syntax is OK because you have operator, operand, operator.",
        "There is no meaning to this operation.",
        slide='2 * 5 is syntactically valid\n5 + "AB" is a static semantic error',
    )
    reply = (
        '* Syntax: An expression such as `5 + "AB"` follows the correct syntactic form of '
        "operator, operand, operator [S1], [S2]."
    )
    assert _answer(q, reply, p) == (
        '* Syntax: An expression such as `5 + "AB"` places the operator between two operands '
        "[00:20], [00:21]."
    )
    pattern = reply.replace(
        "the correct syntactic form of operator, operand, operator",
        "an `operator, operand, operator` pattern",
    )
    assert _answer(q, pattern, p) == _answer(q, reply, p)
    for original in (
        reply.replace("[S2]", "[S3]"),
        reply.replace("An expression", "The lecturer said an expression"),
        reply.replace("follows", "never follows"),
    ):
        assert "operator, operand, operator" in _answer(q, original, p)


_TAPE = _excerpt(
    45,
    "And the six primitives are",
    "Move left, move right, read right, scan, and do nothing.",
)


def test_count_does_not_justify_splitting_a_clear_phrase() -> None:
    reply = (
        "Here are six operations.\n- `move left` [S2]\n- `move right` [S2]\n"
        "- `read right` [S2]\n- `scan` [S2]\n- `do` (uncertain split of 'do nothing') [S2]\n"
        "- `nothing` (uncertain split of 'do nothing') [S2]\n\n"
        "Both groups end with the same sound [S2]."
    )
    result = _answer(_ACTIONS, reply, _TAPE).lower()
    assert "do nothing" in result
    assert "scan" in result
    assert "move left" in result
    assert "`nothing`" not in result
    assert "same sound" not in result
    assert "read right" in result
    assert "unclear" in result
    assert "write" not in result
    assert "[00:45]" in result
    assert "[00:46]" in result


def test_heading_cannot_claim_more_distinct_items_than_the_bullets() -> None:
    p = _excerpt(60, "The five actions are", "Go in, go out, tap out, and sit still.")
    reply = (
        "The lecturer lists the following five actions:\n\n"
        "* Go in [S2]\n* Go out [S2]\n* Tap out [S2]\n* Sit still [S2]"
    )
    answer = _answer("List the five actions.", reply, p)
    assert "count of 5 [01:00]" in answer
    assert "4 phrases" in answer
    assert "tap out” is ambiguous" in answer
    assert answer.endswith("Sit still [01:01]")
    assert "following five" not in answer


def test_short_list_with_a_quoted_transcription_is_not_presented_as_complete() -> None:
    reply = (
        "The six primitive operations attributed to the tape example are:\n"
        "* Move left [S2]\n* Move right [S2]\n"
        '* Read [S2] ("read right" [S2])\n* Scan [S2]\n* Do nothing [S2]'
    )
    result = _answer(_ACTIONS, reply, _TAPE)
    assert "count of 6 [00:45]" in result
    assert "5 phrases" in result
    assert "“read right” is ambiguous [00:46]" in result
    assert "six primitive operations attributed" not in result
    assert "write" not in result
    assert "Do nothing [00:46]" in result
    assert "Scan [00:46]" in result
    # A real spoken list with individual items still needs no repair.
    clear = _excerpt(
        45, "The six primitives are", "Move left, move right, read, write, scan, and do nothing."
    )
    assert _answer(_ACTIONS, reply, clear) == reply.replace("[S2]", "[00:46]")
    # A sound-alike in the same passage can suggest a reading without proving it.
    related = _excerpt(
        45, "The six primitives are", _TAPE.sentences[1].text, "You can write a program."
    )
    inferred = _answer(_ACTIONS, reply, related).lower()
    assert "read right" in inferred
    assert "write" in inferred
    assert "uncertain" in inferred
    assert "write" not in _answer(_ACTIONS, reply, _TAPE, _excerpt(145, "Write a program."))


def test_partial_list_repair_preserves_unrelated_explanations_and_unknown_annotations() -> None:
    p = _excerpt(45, *(s.text for s in _TAPE.sentences), "These commands act on a tape.")
    reply = (
        "The six actions are:\n- Move left [S2]\n- Move right [S2]\n"
        '- Read [S2] ("read right" [S2])\n- Scan [S2]\n- Do nothing [S2]\n\n'
        "These commands act on a tape [S3]."
    )
    assert _answer(_ACTIONS, reply, p).endswith("These commands act on a tape [00:47].")
    different = reply.replace('"read right"', '"read the right cell"')
    assert _answer(_ACTIONS, different, p) == different.replace("[S2]", "[00:46]").replace(
        "[S3]", "[00:47]"
    )


def test_headerless_list_distinguishes_a_possible_split_from_the_spoken_count() -> None:
    reply = "- Move left [S2]\n- move right [S2]\n- read right [S2]\n- scan [S2]\n- do nothing [S2]"
    related = _excerpt(45, *(s.text for s in _TAPE.sentences), "You can write a program.")
    result = _answer(_ACTIONS, reply, related)
    assert "count of 6 [00:45]" in result
    assert "5 phrases" in result
    assert "“read right” is ambiguous [00:46]" in result
    assert "uncertain" in result
    assert result.split("\n\n")[1].splitlines() == [
        f"- {item} [00:46]"
        for item in ("Move left", "move right", "read", "write", "scan", "do nothing")
    ]

    # A mention in a different passage cannot resolve this phrase.
    separate = _answer(_ACTIONS, reply, _TAPE, _excerpt(60, "Write a program."))
    assert "ambiguous" in separate
    assert "write" not in separate.lower()
    # An annotation or an unrelated citation makes the list unsafe to rewrite.
    for different in (
        reply.replace("read right", "read the right cell"),
        reply.replace("scan [S2]", "scan [S1]"),
    ):
        assert _answer(_ACTIONS, different, related) == different.replace(
            "[S2]", "[00:46]"
        ).replace("[S1]", "[00:45]")


def test_repeated_word_moved_to_next_item_is_regrouped_before_counting() -> None:
    p = _excerpt(45, *(s.text for s in _TAPE.sentences), "You can write a program.")
    reply = (
        "Based on the lecture, the six primitive operations are:\n\n"
        "* Move left [S2]\n* Move right [S2]\n* Read [S2]\n* Right scan [S2]\n* Do nothing [S2]\n\n"
        "Note: The spoken phrasing `Read right, scan` [S2] groups the words together, "
        "so this possible split is uncertain."
    )
    result = _answer(_ACTIONS, reply, p)
    assert "“read right” is ambiguous" in result
    assert result.count("uncertain") == 1
    assert result.split("\n\n")[1].splitlines() == [
        f"- {item} [00:46]"
        for item in ("Move left", "move right", "read", "write", "scan", "do nothing")
    ]
    assert "write" not in _answer(_ACTIONS, reply, _TAPE)
    assert "right scan" not in _answer(_ACTIONS, reply, _TAPE).lower()
    assert "Right jump" in _answer(_ACTIONS, reply.replace("Right scan", "Right jump"), p)
    different = reply.replace("Right scan [S2]", "Right scan [S1]")
    assert "Right scan [00:45]" in _answer(_ACTIONS, different, p)
    extra = reply + "\nThe commands act on a tape [S3]."
    assert "act on a tape [00:47]" in _answer(_ACTIONS, extra, p)


def test_quoted_short_list_keeps_the_ambiguity_on_the_repeated_word() -> None:
    p = _excerpt(45, *(s.text for s in _TAPE.sentences), "You can write a program.")
    reply = (
        "The lecturer gives a count of 6 [S1]. I hear five groups [S2].\n\n"
        f"“{p.sentences[1].text}”\n\n"
        "The phrase “read right” is unclear, so I can't verify the full list.\n"
        "The split of “do nothing” is uncertain [S2]."
    )
    fixed = _answer(_ACTIONS, reply, p)
    assert "“read right” is ambiguous" in fixed
    assert fixed.count("uncertain") == 1
    assert "- write [00:46]" in fixed
    assert fixed.endswith("- do nothing [00:46]")
    assert "write" not in _answer(_ACTIONS, reply, _TAPE)
    extra = reply + "\nThese commands operate on a tape [S3]."
    assert "operate on a tape" in _answer(_ACTIONS, extra, p)


def test_split_action_with_spoken_note_preserves_uncertainty() -> None:
    reply = (
        "The lecturer attributes the following six primitive operations to the tape example:\n"
        "- Move left [S2]\n- Move right [S2]\n- Read [S2]\n"
        '- "right" (the possible reading of the spoken "read right" split) [S2]\n'
        "- Scan [S2]\n- Do nothing [S2]"
    )
    related = _excerpt(45, *(s.text for s in _TAPE.sentences), "You can write a program.")
    result = _answer(_ACTIONS, reply, related)
    assert "“read right” is ambiguous [00:46]" in result
    assert "uncertain" in result
    assert "- read [00:46]\n- write [00:46]" in result
    assert '- "right"' not in result
    assert result.endswith("- do nothing [00:46]")
    assert "write" not in _answer(_ACTIONS, reply, _TAPE)
    assert "write" not in _answer(_ACTIONS, reply, _TAPE, _excerpt(70, "Write a program."))
    annotation = ' (the possible reading of the spoken "read right" split)'
    assert "write" in _answer(_ACTIONS, reply.replace(annotation, ""), related)
    assert "write" in _answer(
        _ACTIONS, reply.replace(annotation, ' (uncertain split of "read right")'), related
    )
    for other in (
        reply.replace('"read right" split', '"read a cell" split'),
        reply.replace("- Read [S2]", "- Read [S1]"),
        reply.replace("- Read [S2]", "- Read [S2] first"),
        reply.replace('- "right"', '- "left"'),
    ):
        assert _answer(_ACTIONS, other, related) == other.replace("[S2]", "[00:46]").replace(
            "[S1]", "[00:45]"
        )


def test_only_standalone_refusals_can_be_recovered_from_fitted_speech() -> None:
    question = "What theoretical claim is made about the same result in Rust and another language?"
    evidence = _excerpt(
        50,
        "If you can compute it in Rust, in theory you",
        "can compute the same result in any other language.",
    )
    refusal = "I couldn't find anything about that in this lecture."
    answer = _answer(question, refusal, evidence)
    assert "Rust" in answer
    assert "any other language" in answer
    assert "[00:50] [00:51]" in answer
    assert _answer(question, "The evidence cannot answer the question.", evidence) == answer
    for text in (refusal + " A separate claim.", refusal + " [S1]", ">" + refusal):
        assert _answer(question, text, evidence) == text.replace("[S1]", "[00:50]")
    assert _answer(question, refusal, _excerpt(60, "A different topic.")) == refusal
    assert _answer(question, refusal, evidence.model_copy(update={"label": "L1"})) == refusal


def test_refusal_prefix_does_not_buffer_an_ordinary_stream() -> None:
    from lecture_llm.qa import _recover_refusals

    async def exercise() -> None:
        advanced = False

        async def source() -> AsyncIterator[str]:
            nonlocal advanced
            yield "The "
            yield "example"
            advanced = True
            yield " applies here."

        stream = _recover_refusals(source(), "A supported answer [S1].")
        assert await anext(stream) == "The example"
        assert not advanced
        assert await anext(stream) == " applies here."

    asyncio.run(exercise())


def test_list_repair_is_local_and_requires_corroboration_for_a_split() -> None:
    line = "Go in, go out, tap out, and sit still."
    p = _excerpt(60, "The five actions are", line, "These actions control a robot.")
    q = "List the five actions."
    bad = "- Go in [S2]\n- Go out [S2]\n- Tap out [S2]\n- Sit [S2]\n- Still [S2]"
    reply = f"These actions control a robot [S3].\n\n{bad}\n\nThe robot moves [S3]."
    fixed = _answer(q, reply, p)
    assert "control a robot [01:02]" in fixed
    assert "robot moves [01:02]" in fixed
    assert "unclear" in fixed
    assert line in fixed
    slide = "Go in, go out, tap, shout, and sit still."
    clear = _excerpt(60, "The five actions are", line, slide=slide)
    assert slide in _answer(q, bad, clear)
    conflict = _excerpt(
        60, "The five actions are", line, slide=slide + "\n" + slide.replace("shout", "pout")
    )
    assert "unclear" in _answer(q, bad, conflict)
    other = _excerpt(70, "Something else.", slide=slide)
    assert "shout" not in _answer(q, bad, p, other)


def test_list_does_not_destroy_quoted_or_mixed_explanations() -> None:
    p = _excerpt(60, "The five actions are", "Go in, go out, tap out, and sit still.")
    reply = "- Go in [S2]\n- Go out [S2]\n- Tap out [S2]\n- Sit [S2]\n- Still [S2]"
    quoted = f"An incorrect proposal was\n{reply}"
    annotated = reply.replace("Go in [S2]", "Go in [S2] because the gate is open")
    for answer in [quoted, annotated]:
        assert _answer("List the five actions.", answer, p) == answer.replace("[S2]", "[01:01]")


def test_short_enumeration_with_a_different_count_and_vocabulary() -> None:
    reply = (
        "The five actions are\n1. go in [S2]\n2. go out [S2]\n3. tap out [S2]\n"
        "4. sit [S2]\n5. still [S2]"
    )
    p = _excerpt(60, "The five actions are", "Go in, go out, tap out, and sit still.")
    answer = _answer("List the five actions.", reply, p)
    assert "sit still" in answer.lower()
    assert "unclear" in answer.lower()
    assert "[01:01]" in answer
    # Do not supply even a conjunction inside a quotation of the transcript.
    line = "Go in, go out, tap out, sit still."
    no_and = _excerpt(60, "The five actions are", line)
    assert line in _answer("List the five actions.", reply, no_and)


def test_preserve_an_explicitly_tentative_reading_and_a_clear_enumeration() -> None:
    reply = "'Read right' may mean read and write. The split is uncertain [S2]."
    assert _answer(_ACTIONS, reply, _TAPE) == reply.replace("[S2]", "[00:46]")
    clear = _excerpt(45, "The six primitives are", "Left, right, read, write, scan, and wait.")
    bullets = "\n".join(
        f"- {word} [S2]" for word in ["left", "right", "read", "write", "scan", "wait"]
    )
    assert _answer(_ACTIONS, bullets, clear) == bullets.replace("[S2]", "[00:46]")


def test_recover_distinct_spoken_groups_merged_to_fit_an_incorrect_total() -> None:
    reply = (
        "- Move left [S2]\n- Move right [S2]\n- Read right [S2]\n"
        "- Scan and do nothing [S2] (uncertain)\n\nThis list contains four distinct items."
    )
    result = _answer(_ACTIONS, reply, _TAPE).lower()
    assert "four distinct" not in result
    assert "scan, and do nothing" in result
    assert "unclear" in result
    compound = "Which six primitives are there and what do they operate on?"
    extra = "\n\nThe head works on a tape [S1]."
    assert "works on a tape [00:45]" in _answer(compound, reply + extra, _TAPE)


_SHELL = "How do I check the type of 5 in the shell and convert integer 3 to a float?"
_CONSOLE = _excerpt(
    90,
    "Put the object in parentheses.",
    "So you can write into the shell type of five.",
    "And the shell will tell you that's an integer.",
    slide=">>>\ntype(5)\nint\n>>> type(3.0)\nfloat",
)
_CAST = _excerpt(
    125,
    "So float 3 will convert the integer 3 to the float 3 .0.",
    slide="float (3) converts integer 3 to float 3.0\nint (3.9) truncates float 3.9 to integer 3",
)
_OTHER = _excerpt(5, "Begin with a recipe.", "Click to open the editor.")


def test_citations_for_shell_claims_follow_the_input_and_its_own_output() -> None:
    reply = (
        "Start with the editor [S2]. Write `type(5)` [S3] [S4], and the shell outputs `int` [S1]."
        "\n\nUse `float(3)` [S2], which results in `3.0` [S2]."
    )
    answer = _answer(_SHELL, reply, _CAST, _OTHER, _CONSOLE)
    assert answer == (
        "Start with the editor [00:06]. Write `type(5)` [01:30] [01:31], "
        "and the shell outputs `int` [01:32]."
        "\n\nUse `float(3)` [02:05], which results in `3.0` [02:05]."
    )


def test_distinguish_executable_input_from_a_spoken_command() -> None:
    reply = (
        "To check the type of 5 you write `type of five` in the parentheses of the "
        "type command [S1] [S2]. To convert, use `float(3)` [S4]."
    )
    result = _answer(_SHELL, reply, _CONSOLE, _CAST)
    assert "`type of five`" not in result
    assert "`type(5)`" in result
    assert "`int` [01:32]" in result
    assert "`float(3)`" in result


def test_shell_value_requires_a_unique_demonstration_and_matching_operand() -> None:
    p = _excerpt(
        40, "In the shell type of seven.", "The shell says integer.", slide=">>> type(7)\nint"
    )
    question = "What does type(7) output in the shell?"
    reply = "`type(7)` [S1] outputs `float` [S2]."
    assert _answer(question, reply, _OTHER, p) == "`type(7)` [00:40] outputs `int` [00:41]."
    # Missing, conflicting or unrelated evidence cannot justify a guessed correction.
    expected = "`type(7)` [00:05] outputs `float` [00:06]."
    conflict = _excerpt(
        80, "In the shell type of seven.", "The shell says float.", slide=">>> type(7)\nfloat"
    )
    assert _answer(question, reply, _OTHER, p, conflict) == expected
    assert _answer(question, reply, _OTHER, _CONSOLE) == expected
    assert _answer(_SHELL, reply, _OTHER, p) == expected


def test_complete_a_cited_command_only_with_its_demonstrated_output() -> None:
    reply = "To convert it, write `float(3)` [S1]."
    assert (
        _answer(_SHELL, reply, _CAST)
        == "To convert it, write `float(3)`, which returns `3.0` [02:05]."
    )
    assert "3.0" not in _answer(_SHELL, reply, _OTHER, _CAST)
    passive = "To convert the integer 3 to a float, the command used is `float(3)` [S1]."
    assert _answer(_SHELL, passive, _CAST) == (
        "To convert the integer 3 to a float, the command used is `float(3)`, "
        "which returns `3.0` [02:05]."
    )
    assert "3.0" not in _answer(_SHELL, passive, _OTHER, _CAST)
    already = passive[:-1] + ", which returns `3.0` [S1]."
    assert _answer(_SHELL, already, _CAST).count("`3.0`") == 1


def test_negated_or_inconsistent_evidence_cannot_override_a_correct_answer() -> None:
    p = _excerpt(
        90, "Type of five.", "The result is an integer, not a float.", slide=">>> type(5)\nfloat"
    )
    reply = "`type(5)` [S1] returns `int` [S2]."
    assert _answer(_SHELL, reply, p) == "`type(5)` [01:30] returns `int` [01:31]."


def test_a_local_shell_link_does_not_validate_an_unrelated_one_beside_it() -> None:
    reply = "`type(5)` [S1] [S4] outputs `int` [S5]."
    assert _answer(_SHELL, reply, _OTHER, _CONSOLE) == "`type(5)` [01:31] outputs `int` [01:32]."


@pytest.mark.parametrize(
    "reply",
    [
        "The excerpts don't answer this question.",
        "The `int` type [S1] differs from `float` [S2].",
        "```python\nx = '`type(5)` [S1] outputs `float` [S2].'\n```",
        "`type(5)` [S1](link) outputs `float` [S2](url).",
        "~~~\n`type(5)` [S1] outputs `float` [S2].\n~~~",
        "It is false that `type(5)` [S1] outputs `float` [S2].",
        "`type(5)` does not return `float` [S2].",
        "`type(5)` [S4] outputs `int` [S5].",
        "`type(5)` [S1] outputs `float` [S2]." + "x" * 5000,
    ],
)
def test_ambiguous_or_unsupported_shell_edits_are_skipped(reply: str) -> None:
    expected = (
        reply
        if "```" in reply or "~~~" in reply or "(link)" in reply
        else (
            reply.replace("[S1]", "[00:05]")
            .replace("[S2]", "[00:06]")
            .replace("[S4]", "[01:31]")
            .replace("[S5]", "[01:32]")
        )
    )
    assert _answer(_SHELL, reply, _OTHER, _CONSOLE) == expected


_BINDING = "What happens to s for s = 'y' + s[1:] starting with 'hello'?"
_STRINGS = 's = "hello"\ns = \'y\'+s[1:len(s)]\ns bound to new object\n"yello"'


def test_spelling_beats_a_later_homophone_for_the_result_only() -> None:
    p = _excerpt(50, "So this makes y, e, l, l, o.", slide=_STRINGS)
    q = _excerpt(55, "Break the bond.", "Bind s to the new object, yellow.", slide=_STRINGS)
    reply = "In the yellow box, `s` binds to the new object `yellow` [S2] [S3]."
    result = _answer(_BINDING, reply, p, q)
    assert "yellow box" in result
    assert "`yello`" in result
    assert "`yellow`" not in result
    assert "[00:50]" in result
    assert "[00:55]" in result
    assert "[00:56]" in result


@pytest.mark.parametrize("slide", ["", 's = "hello"\ns = "yellow"', '"hello" "y" "yello" "yellow"'])
def test_spelling_alone_cannot_change_a_result(slide: str) -> None:
    p = _excerpt(50, "This gives y, e, l, l, o.", "Bind it to yellow.", slide=slide)
    reply = "The result is `yellow` [S2]."
    assert _answer(_BINDING, reply, p) == "The result is `yellow` [00:51]."


def test_exclusive_stop_does_not_subtract_one_twice() -> None:
    p = _excerpt(
        70,
        "The next one here, 3, 6, 2, goes every other one.",
        "Start at 3.",
        slide='s = "abcdefgh"\ns[3:6:2]\ndf',
    )
    q = "Why does 'abcdefgh'[3:6:2] give 'df'?"
    reply = "Up to stop index 6 (stopping before index 6 minus 1) [S2], giving `df` [S1]."
    answer = _answer(q, reply, p)
    assert "minus 1" not in answer
    assert "3 and 5" in answer
    assert "6" in answer
    assert "[01:10]" in answer
    assert "`df`" in answer
    good = "Take indices 3 and 5, stopping before index 6 [S1]."
    assert _answer(q, good, p) == good.replace("[S1]", "[01:10]")
    assert _answer("How do slice bounds work?", reply, p) == reply.replace(
        "[S2]", "[01:11]"
    ).replace("[S1]", "[01:10]")
    cluster = "Step by 2 (stopping before index 6 minus 1) [S1] [S2]."
    corrected = _answer(q, cluster, p)
    assert corrected.count("[01:10]") == 1
    assert "minus 1" not in corrected


def test_slice_correction_needs_a_cited_claim_outside_code() -> None:
    p = _excerpt(90, "Start 0, 4, 2, skip every other one.", slide='s = "sample"\ns[0:4:2]')
    q = "What is 'sample'[0:4:2]?"
    reply = "Do not write `(stopping before index 4 minus 1)` [S1]."
    assert _answer(q, reply, p) == reply.replace("[S1]", "[01:30]")
    answer = _answer(q, "Step by 2 (stopping before index 4 minus 1) [S1].", p)
    assert "0 and 2" in answer
    assert "minus 1" not in answer
    other = "For `s[1:5:2]` (stopping before index 4 minus 1) [S1]."
    assert _answer(q, other, p) == other.replace("[S1]", "[01:30]")


def test_rebinding_includes_independently_supported_suffix_and_original() -> None:
    p = _excerpt(
        90,
        "From position 1, that is e, l, l, o.",
        "This makes y, e, l, l, o.",
        "Now bind the variable to yellow.",
        "Strings are immutable.",
        slide=_STRINGS,
    )
    reply = "The result is `yellow` [S3]."
    fixed = _answer(_BINDING, reply, p)
    assert "`ello` [01:30]" in fixed
    assert "`yello` [01:31]" in fixed
    assert "original `hello` stays unchanged [01:33]" in fixed
    new = 'It is bound to a new string object, `"yello"` [S3].'
    assert "`ello` [01:30]" in _answer(_BINDING, new, p)
    postscript = "It binds to the new object `yello`. [S3]"
    corrected = _answer(_BINDING, postscript, p)
    assert "`yello` [01:31] [01:32]." in corrected
    assert "`ello` [01:30]" in corrected
    assert "original `hello` stays unchanged [01:33]." in corrected
    assert "stays unchanged" not in _answer(_BINDING, postscript.replace("S3", "S2"), p)
    alternative = postscript + " That is a separate observation."
    assert "That is a separate observation." in _answer(_BINDING, alternative, p)
    other = _excerpt(10, "Strings are immutable.")
    unrelated = _excerpt(20, "This makes y, e, l, l, o.", "Bind it to yellow.", slide=_STRINGS)
    assert "unchanged" not in _answer(_BINDING, "The result is `yellow` [S3].", other, unrelated)


@pytest.mark.parametrize(
    "opening", ["Someone said “", "Perhaps ", "One might assume that ", "Suppose "]
)
def test_protect_tentative_and_quoted_commands(opening: str) -> None:
    reply = opening + "`type(5)` [S1] returns `float` [S2]."
    assert "`float` [00:06]" in _answer(_SHELL, reply, _OTHER, _CONSOLE)


def test_check_each_claim_before_the_rest_of_the_reply_arrives() -> None:
    from lecture_llm.qa_focus import reading_checks
    from lecture_llm.qa_validation import validate_answer

    async def exercise() -> None:
        advanced = False

        async def source() -> AsyncIterator[str]:
            nonlocal advanced
            yield "`type(5)` [00:05] returns `float` [00:06]."
            yield " "
            advanced = True
            yield "It is false that `type(5)` [00:05] returns `float` [00:06]."

        refs = {"S1": "01:30", "S2": "01:31", "S3": "01:32"}
        checks = reading_checks(_SHELL, [_CONSOLE], None, refs)
        stream = validate_answer(source(), _SHELL, [_CONSOLE], refs, checks)
        assert await anext(stream) == "`type(5)` [01:31] returns `int` [01:32]. "
        assert not advanced
        assert "`float` [00:06]" in "".join([chunk async for chunk in stream])

    asyncio.run(exercise())


def test_oversize_and_chunk_boundaries_agree() -> None:
    from lecture_llm.qa_focus import reading_checks
    from lecture_llm.qa_validation import validate_answer

    claim = "`type(5)` [00:05] returns `float` [00:06]."
    response = claim + " " + "x" * 4200 + claim

    async def collect(chunk: int) -> str:
        async def source() -> AsyncIterator[str]:
            for i in range(0, len(response), chunk):
                yield response[i : i + chunk]

        refs = {"S1": "01:30", "S2": "01:31", "S3": "01:32"}
        checks = reading_checks(_SHELL, [_CONSOLE], None, refs)
        stream = validate_answer(source(), _SHELL, [_CONSOLE], refs, checks)
        return "".join([part async for part in stream])

    result = asyncio.run(collect(1))
    assert result == asyncio.run(collect(len(response)))
    assert result.startswith("`type(5)` [01:31] returns `int` [01:32]. ")
    assert result.endswith(claim)


def test_list_with_interleaved_evidence_is_not_replaced() -> None:
    p = _excerpt(
        60,
        "The five actions are",
        "Go in, go out, tap out, and sit still.",
        "A separate example.",
    )
    reply = (
        "- Go in [S2]\n- Go out [S2]\nA separate example [S3].\n"
        "- Tap out [S2]\n- Sit [S2]\n- Still [S2]"
    )
    fixed = _answer("List the five actions.", reply, p)
    assert "A separate example [01:02]." in fixed


def test_ambiguous_spoken_result_cannot_set_the_answer_or_its_links() -> None:
    p = _excerpt(
        90, "Type of five.", "The result could be an integer or a float.", slide=">>> type(5)\nint"
    )
    reply = "`type(5)` [S1] returns `float` [S2]."
    assert _answer(_SHELL, reply, _OTHER, p) == "`type(5)` [00:05] returns `float` [00:06]."


@pytest.mark.parametrize(
    "speech",
    ["It might be an integer.", "It cannot be an integer.", "Perhaps it is an integer."],
)
def test_a_tentative_or_denied_result_is_not_confirmation(speech: str) -> None:
    p = _excerpt(90, "Type of five.", speech, slide=">>> type(5)\nint")
    reply = "`type(5)` [S1] returns `int` [S2]."
    assert _answer(_SHELL, reply, _OTHER, p) == "`type(5)` [00:05] returns `int` [00:06]."
