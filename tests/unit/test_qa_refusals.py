"""A refusal can be recovered only from a complete, matching explanation."""

from uuid import UUID

import pytest

from lecture_core.qa import Passage
from lecture_llm.qa import render_passages
from lecture_llm.qa_refusals import recover_refusal
from tests.unit.test_qa import _excerpt


def _recover(question: str, *passages: Passage) -> str | None:
    refs: dict[str, str] = {}
    render_passages(passages, refs)
    return recover_refusal(question, passages, refs)


_LANGUAGE = (
    "What theoretical claim does the lecturer make about computing the same result "
    "in Python and another programming language?"
)
_PROGRAM = _excerpt(
    10,
    "One interesting thing is that if you can compute something in Python, let's say, "
    "if you write a program that computes something in Python, then in theory you",
    "can write a program that computes the exact same thing in any other language.",
)
_LETTERS = "Which letters trigger the print statement in both versions of the string example?"
_CODE = (
    "for k in range(len(s)):\n"
    "    if s[k] == 'i' or s[k] == 'u':\n"
    '        print("Found one")\n'
    "for char in s:\n"
    "    if char == 'i' or char == 'u':\n"
    '        print("Found one")'
)
_SPEECH = (
    "For a char in a string s, if the char is equal to i or a char is equal to u, print.",
    "If s at position index is an i or s at position index is a u, print there is an i or a u.",
)
_PRINT = _excerpt(20, *_SPEECH, slide=_CODE)
_LOOKUP = "What comparison would justify sorting an unsorted list to make a single lookup faster?"
_COST = _excerpt(
    30,
    "Let's let sort be the cost of sorting the list.",
    "I want to know when that cost plus something that's order log n, which is what's "
    "going to cost me to do the search, when is that less than something that's order n?",
)
_STOP = "What made the lecturer stop the run on 10,000 with Ctrl+C?"
_RUN = (
    "And with 8, 1, 2, 0, 6, 0, 1, I had already gotten an answer.",
    "But with 10 ,000, I'm not getting an answer yet.",
    "So I'm thinking that there might be something wrong.",
    "So I'm going to stop my code.",
    "So I just hit Control -C because I feel like I've entered an infinite loop.",
    "And in fact, I have.",
)


@pytest.mark.parametrize("value", ["10,000", "10000", "10 ,000"])
def test_recover_reason_for_stopping_a_specific_run(value: str) -> None:
    answer = _recover(_STOP.replace("10,000", value), _excerpt(30, *_RUN))
    assert answer == (
        "A larger input had already produced an answer [S1]. "
        "The run on 10,000 still had no answer [S2]. "
        "The lecturer pressed Ctrl+C because they suspected an infinite loop [S5]."
    )


def test_interruption_without_an_earlier_comparison() -> None:
    answer = _recover(_STOP, _excerpt(30, *_RUN[1:]))
    assert answer == (
        "The run on 10,000 still had no answer [S1]. "
        "The lecturer pressed Ctrl+C because they suspected an infinite loop [S4]."
    )


@pytest.mark.parametrize(
    ("question", "speech"),
    [
        (_STOP.replace("10,000", "20,000"), _RUN),
        (_STOP.replace("10,000", "10,000 or 50,000"), _RUN),
        ("What does Ctrl+C do to a run on 10,000?", _RUN),
        (_STOP, _RUN[2:]),
        (_STOP, (*_RUN[:4], "I hit Control-C to demonstrate the keyboard shortcut.")),
        (_STOP, (*_RUN[:4], "I hit Control-C because I thought it was not an infinite loop.")),
        (_STOP, (*_RUN[:3], "Now let's run it on 20,000.", *_RUN[4:])),
        (_STOP, (*_RUN[:3], "I hit Control-C to stop a different run.", *_RUN[4:])),
    ],
)
def test_do_not_transfer_a_cause_between_runs(question: str, speech: tuple[str, ...]) -> None:
    assert _recover(question, _excerpt(10, *speech)) is None


def test_interruption_recovery_requires_the_same_demonstration() -> None:
    assert _recover(_STOP, _excerpt(10, *_RUN[:3]), _excerpt(100, *_RUN[3:])) is None


_ENUMERATION = "Why is guess and check also called exhaustive enumeration?"
_NAME = _excerpt(
    10,
    "The guess and check method is also sometimes called exhaustive enumeration.",
    "Let's start with a candidate.",
)
_DEMO = (
    "This works if you can check whether your solution is correct.",
    "If it isn't, guess another value.",
    "Do it systematically until you find the solution or you've guessed all of the values.",
)


def test_recover_enumeration_across_adjacent_passages() -> None:
    demo = _excerpt(15, *_DEMO)
    expected = (
        "Guess and check is called exhaustive enumeration because you test candidates "
        "systematically [S1]. You need a way to check each guess [S3]. You stop when you "
        "find a solution or have tried every possible value [S5]."
    )
    assert _recover(_ENUMERATION, _NAME, demo) == expected
    combined = _excerpt(10, *(s.text for s in _NAME.sentences), *_DEMO)
    assert _recover(_ENUMERATION, combined) == expected
    assert _recover(_ENUMERATION, _NAME, _excerpt(90, *_DEMO)) is None
    assert _recover(_ENUMERATION, _NAME, demo.model_copy(update={"chapter": "Next"})) is None
    assert _recover(_ENUMERATION, _NAME) is None
    assert _recover(_ENUMERATION, demo) is None
    assert _recover(_ENUMERATION, _NAME, _excerpt(15, *_DEMO[:-1])) is None
    assert _recover(_ENUMERATION, _NAME, _excerpt(15, *_DEMO[1:])) is None
    assert _recover(_ENUMERATION, _NAME, _excerpt(15, "A different method.", *_DEMO)) is None
    assert _recover(_ENUMERATION.replace("guess and check", "bisection"), _NAME, demo) is None
    assert _recover(_ENUMERATION, _NAME, _excerpt(15, *_DEMO[:2], "Try random values.")) is None


@pytest.mark.parametrize(
    ("question", "passage", "expected"),
    [
        (
            _LANGUAGE,
            _PROGRAM,
            "In theory, a program in any other language can compute "
            "the same result as one in Python [S2] [S3].",
        ),
        (_LETTERS, _PRINT, "Both versions print when they encounter `i` or `u` [S2] [S3]."),
        (
            _LOOKUP,
            _COST,
            "Sorting once plus a logarithmic search would have to cost less "
            "than a linear scan [S2] [S3].",
        ),
    ],
)
def test_recovery_uses_issued_speech_ids(question: str, passage: Passage, expected: str) -> None:
    assert _recover(question, _excerpt(1, "Earlier example."), passage) == expected


def test_extracted_terms_come_from_the_example() -> None:
    claim = _excerpt(
        20,
        "If you can compute it in Rust, then in theory you can compute the same value "
        "in any other programming language.",
    )
    assert _recover(_LANGUAGE.replace("Python", "Rust"), claim) == (
        "In theory, a program in any other language can compute the same result "
        "as one in Rust [S1]."
    )
    code = _CODE.replace("'i'", "'x'").replace("'u'", "'q'")
    lines = [text.replace(" i ", " x ").replace(" u,", " q,") for text in _SPEECH]
    assert _recover(_LETTERS, _excerpt(3, *lines, slide=code)) == (
        "Both versions print when they encounter `x` or `q` [S1] [S2]."
    )


def test_one_line_comparison_needs_only_its_own_link() -> None:
    line = "The cost of sorting plus a logarithmic search must be less than a linear scan."
    answer = _recover(_LOOKUP, _excerpt(8, line, "A different example."))
    assert (
        answer
        == "Sorting once plus a logarithmic search would have to cost less than a linear scan [S1]."
    )


_BISECTION = (
    "The bisection function shows two recursive calls. "
    "Why does the work not branch into two searches at each step?"
)
_RANGES = (
    "If the element is bigger than e, call this from the low point to the midpoint.",
    "Otherwise, call this with the midpoint to high.",
)
_RECAP = (
    "There are the two recursive calls.",
    "I'm only going to do one because I'm making a decision.",
    "At each step, I'm cutting down the problem by half.",
)


def test_bisection_recovery_needs_the_comparison_and_the_one_call_explanation() -> None:
    ranges = _excerpt(10, *_RANGES, "Keep cutting down the size of the list.")
    recap = _excerpt(14, *_RECAP)
    expected = (
        "The comparison with the midpoint selects just one of the two recursive "
        "calls [S1] [S2] [S5]. Each step searches only one half of the remaining list [S6]."
    )
    assert _recover(_BISECTION, ranges, recap) == expected
    assert _recover(_BISECTION, _excerpt(10, *_RANGES, "One half.", *_RECAP)) == expected
    assert _recover(_BISECTION, ranges, _excerpt(90, *_RECAP)) is None
    assert _recover(_BISECTION, recap) is None
    assert _recover(_BISECTION, ranges, _excerpt(14, *_RECAP[:-1])) is None
    assert _recover(_BISECTION, ranges, _excerpt(14, _RECAP[0], "We do both.", _RECAP[2])) is None
    assert _recover(_BISECTION, _excerpt(10, _RANGES[0], "Then call both.", *_RECAP)) is None
    assert _recover(_BISECTION.replace("bisection", "Fibonacci"), ranges, recap) is None
    assert _recover(_BISECTION.replace("not branch", "branch"), ranges, recap) is None
    assert _recover(_BISECTION.replace("shows", "does not show"), ranges, recap) is None
    assert (
        _recover("Why does bisection use only one of the two recursive calls?", ranges, recap)
        == expected
    )
    assert _recover("Why do the two recursive calls in bisection differ?", ranges, recap) is None


def test_constant_work_requires_the_bisection_explanation_without_copying() -> None:
    q = "What keeps the work per bisection step constant in the version presented?"
    reason = "It's constant work because I'm just passing the pointers, not copying the list."
    context = "With bisection search we can do it in log time."
    p = _excerpt(40, reason, context)
    assert _recover(q, p) == (
        "Each bisection step passes pointers into the original list instead of copying it, "
        "so the work per step stays constant [S1]."
    )
    assert _recover(q, _excerpt(40, reason)) is None
    assert _recover(q, _excerpt(40, reason.replace("not copying", "copying"), context)) is None
    assert _recover(q, _excerpt(40, "Perhaps " + reason, context)) is None
    assert _recover(q.replace("bisection", "linear search"), p) is None
    assert _recover(q[:-1] + " and how many steps are needed?", p) is None


@pytest.mark.parametrize(
    ("question", "passages"),
    [
        (_LANGUAGE.replace("Python", "Java"), [_PROGRAM]),
        (_LANGUAGE, [_excerpt(10, _PROGRAM.sentences[0].text)]),
        (
            _LANGUAGE,
            [
                _excerpt(
                    10,
                    _PROGRAM.sentences[0].text,
                    "cannot compute the same result in any other language.",
                )
            ],
        ),
        (
            _LANGUAGE,
            [_excerpt(10, _PROGRAM.sentences[0].text), _excerpt(100, _PROGRAM.sentences[1].text)],
        ),
        (_LETTERS, [_excerpt(10, *_SPEECH)]),
        (_LETTERS, [_excerpt(10, _SPEECH[0], slide=_CODE)]),
        (_LETTERS, [_excerpt(10, *_SPEECH, slide=_CODE.replace("'u'", "'q'", 1))]),
        (_LETTERS, [_excerpt(10, *_SPEECH, slide=_CODE.replace(" or ", " and ", 1))]),
        (_LETTERS, [_excerpt(10, *_SPEECH, slide=_CODE.replace("Found one", "No match", 1))]),
        (_LETTERS, [_excerpt(10, *_SPEECH, slide=_CODE + "\nprint('done')")]),
        (_LOOKUP, [_excerpt(10, _COST.sentences[1].text)]),
        (
            _LOOKUP,
            [
                _excerpt(
                    10,
                    _COST.sentences[0].text,
                    _COST.sentences[1].text.replace("less than", "greater than"),
                )
            ],
        ),
        (_LOOKUP.replace("a single lookup", "many lookups"), [_COST]),
        (_LOOKUP, [_excerpt(10, _COST.sentences[0].text), _excerpt(100, _COST.sentences[1].text)]),
        ("What does the lecture say about decorators?", [_PROGRAM, _PRINT, _COST]),
        (
            "Which letters trigger the print statement in both versions? What else happened?",
            [_PRINT],
        ),
    ],
)
def test_incomplete_or_unrelated_examples_leave_a_refusal_intact(
    question: str, passages: list[Passage]
) -> None:
    assert _recover(question, *passages) is None


def test_never_invent_a_speech_id_or_mix_lectures() -> None:
    assert recover_refusal(_LANGUAGE, [_PROGRAM], {"S1": "00:10", "C1": "00:11"}) is None
    assert recover_refusal(_LANGUAGE, [_PROGRAM], {"S1": "00:09", "S2": "00:10"}) is None
    other = _excerpt(3, "Another introduction.").model_copy(update={"lecture_id": UUID(int=2)})
    assert _recover(_LANGUAGE, other, _PROGRAM) is None
