"""Only edit a claim when the fitted passages disambiguate it."""

import pytest

from tests.unit.test_qa import _excerpt
from tests.unit.test_qa_validation import _answer

_DRAW = _excerpt(
    40,
    "Let's talk about knowledge.",
    "One person will win the prize.",
    "Imperative knowledge gives the sequence of steps.",
    slide="Imperative knowledge\n"
    "1) Students sign up\n2) Choose a random number\n3) Check the sheet",
)
_OTHER = _excerpt(8, "Please make your code readable.", "You get the idea.")
_PRIZE = "How do the two types of knowledge apply to the prize?"


def test_numbered_procedure_does_not_inherit_unrelated_links() -> None:
    claim = "Imperative knowledge gives the sequence of steps, including choosing a random number"
    reply = f"Someone wins [S4]. {claim} [S3] [S5] [S1]."
    expected = f"Someone wins [00:41]. {claim} [00:42]."
    assert _answer(_PRIZE, reply, _DRAW, _OTHER) == expected
    assert _answer(_PRIZE, reply.replace("[S1]", "[08:01]"), _DRAW, _OTHER) == expected
    unrelated = "A comparison of both examples [S1] [S5]."
    assert _answer(_PRIZE, unrelated, _OTHER, _DRAW).endswith("[00:08] [00:42].")


def test_extra_comparison_after_complete_requested_list_needs_support() -> None:
    q = "Which three ways to measure cost are compared?"
    methods = _excerpt(20, "Use a timer.", "Count steps.", "Look at growth.")
    bullets = "- Use a timer [S3]\n- Count steps [S4]\n- Look at growth [S5]\n\n"
    extra = "Counting is better than timing because it is independent of the computer"
    reply = bullets + extra + " [S2]. Look at growth [S5]."
    result = _answer(q, reply, _OTHER, methods)
    assert "independent" not in result
    numbered = (
        reply.replace("- Use", "1. Use").replace("- Count", "2. Count").replace("- Look", "3. Look")
    )
    assert "independent" not in _answer(q, numbered, _OTHER, methods)
    assert result.endswith("Look at growth [00:22].")
    assert "timer [00:20]" in result
    support = _excerpt(30, "Counting steps is independent of the computer.")
    better = reply.replace("[S2]", "[S6]")
    assert extra in _answer(q, better, _OTHER, methods, support)
    assert extra in _answer("Why is counting preferable?", reply, _OTHER, methods)


_GROWTH = "Is logarithmic growth better than linear growth?"
_CHANGES = _excerpt(
    80,
    "Log growth slows down more than linear growth.",
    "Increasing the size by 10 increases time by a factor of 2.",
    "From another 10, it increases by another 50%.",
)


def test_successive_ratios_are_local_to_the_example() -> None:
    claim = (
        "Logarithmic growth increases by a factor of 2 [S2], whereas linear growth is faster [S1]."
    )
    fixed = _answer(_GROWTH, claim, _CHANGES)
    assert "example" in fixed.lower()
    assert "50%" in fixed
    assert "[01:22]" in fixed
    assert "whereas linear" in fixed
    other = _excerpt(82, "Another 10 adds 25% to the cost of a ticket.")
    first = _excerpt(80, "Log versus linear.", "Increase size by 10, time by a factor of 2.")
    assert "25%" not in _answer(_GROWTH, claim, first, other)
    for preamble in ["It is false that ", "One might guess that ", "The lecturer said “"]:
        assert "50%" not in _answer(_GROWTH, preamble + claim, _CHANGES)
    good = "In this example log growth first doubles [S2], then rises by 50% [S3]."
    assert _answer(_GROWTH, good, _CHANGES).count("50%") == 1


_COST = "Why is the worst case for this sort quadratic?"
_PASSES = _excerpt(
    30,
    "There are order n things inside the loop.",
    "We do that loop n times.",
    "The result is order n squared.",
    slide="while not swap:\nfor j in range(1, len(L)):\nMultiple passes until no more swaps",
)


@pytest.mark.parametrize("amount", ["`len(L)-1`", "`n - 1`", "$n-1$"])
def test_comparisons_per_pass_do_not_determine_number_of_passes(amount: str) -> None:
    reply = (
        "The inner loop has linear cost [S1]. "
        f"It requires {amount} comparisons and {amount} passes in the worst case [slide 2]. "
        "The product is quadratic [S3]."
    )
    fixed = _answer(_COST, reply, _PASSES)
    assert f"{amount} passes" not in fixed
    assert "linear" in fixed
    assert "[00:31]" in fixed
    assert "quadratic [00:32]" in fixed
    other = _excerpt(30, "A different sort.", "One pass.", "No more swaps.")
    assert amount in _answer(_COST, reply, other)


def test_qualified_loop_counts_and_unrelated_code_are_untouched() -> None:
    for body in [
        "It may take `n-1` passes and one more without swaps",
        "An alternative algorithm requires `n-1` passes",
        "A pass requires `n-1` comparisons",
        "Do not assume `n-1` passes",
        "The claim \u2018it requires `n-1` passes\u2019 is wrong",
    ]:
        assert _answer(_COST, body + " [S1].", _PASSES) == body + " [00:30]."


def test_initial_midpoint_uses_the_shown_division_in_this_example() -> None:
    q = "How does this version choose its initial bounds and first guess?"
    p = _excerpt(
        90,
        "The low boundary is zero and the high boundary is the input.",
        "We make our first guess halfway in between.",
        "We use floating point division.",
        slide="low = 0\nhigh = x\nguess = (low + high)/2.0",
    )
    reply = "The bounds are zero and `x` [S1]. The first guess is halfway between them [S2]."
    fixed = _answer(q, reply, p)
    assert "floating" in fixed.lower()
    assert "(low + high)/2.0" in fixed
    assert "[01:32]" in fixed
    assert "example" in fixed.lower()
    conflict = _excerpt(90, *(s.text for s in p.sentences), slide="guess = (low + high)//2")
    assert "floating" not in _answer(q, reply, conflict)
    assert "floating" not in _answer("What happens to the next interval?", reply, p)


def test_explicit_ordered_positions_before_a_pointing_recap() -> None:
    q = "Which positions are guaranteed after two passes of a sort?"
    p = _excerpt(
        20,
        "After the first pass the largest element is at the end.",
        "After the second pass the largest thing left is in the next place.",
        "After the first pass the biggest thing is here.",
        "After the second pass the second biggest thing is there.",
    )
    reply = "The largest is at the end [S3] and the second largest is next to last [S4] [S3]."
    assert _answer(q, reply, p) == (
        "The largest is at the end [00:20] and the second largest is next to last [00:21]."
    )
    assert "[00:22]" in _answer("What does he point at?", reply, p)


def test_successive_claims_do_not_duplicate_the_next_value() -> None:
    q = "By how much does the output change as the input increases tenfold?"
    reply = "The time doubles [S2]. The next increase gives another 50% [S3]."
    assert _answer(q, reply, _CHANGES).count("50%") == 1
    always = "Logarithmic growth always doubles [S2]."
    result = _answer(_GROWTH, always, _CHANGES)
    assert "always" not in result
    assert "50%" in result
    other = _excerpt(
        40, "Increase by 10, time by a factor of 2.", "Another 10 increases time by 42%."
    )
    assert "50%" not in _answer(_GROWTH, always, _CHANGES, other)


def test_exception_to_the_initial_bounds_needs_its_own_support() -> None:
    q = "How does root bisection choose its initial bounds and first guess?"
    p = _excerpt(
        50,
        "The low bound is 0 and the high bound is x.",
        "Guess halfway in between.",
        "Use floating point division.",
        slide="low = 0\nhigh = x\nguess = (high + low)/2.0",
    )
    reply = (
        "We set the low boundary to `0` and the high boundary to `x` "
        "because the result cannot be greater than x [S1]."
    )
    assert "below one" not in _answer(q, reply, p)
    exception = _excerpt(200, "The root of numbers less than 1 is outside that boundary.")
    result = _answer(q, reply, p, exception)
    assert "below one" in result
    assert "[03:20]" in result
    assert "cannot be" not in result


def test_unsupported_counts_do_not_trigger_corrections_without_a_local_link() -> None:
    reply = "It requires `n-1` passes."
    assert _answer(_COST, reply, _PASSES) == reply
    wrong_sort = "Why is insertion sort quadratic?"
    assert "n-1" in _answer(wrong_sort, reply[:-1] + " [S1].", _PASSES)


def test_preserve_valid_steps_and_named_subjects_despite_poor_other_citations() -> None:
    q = "How do the types of knowledge apply?"
    steps = _excerpt(61, "We use the student register for this draw.")
    claim = (
        "Imperative knowledge gives the sequence of steps, "
        "using the register to choose a random number"
    )
    result = _answer(q, f"{claim} [S5] [S6] [S1].", _DRAW, steps, _OTHER)
    assert "[00:42] [01:01]." in result
    assert "[00:08]" not in result
    assert "[00:08]" in _answer("Where is the editor?", f"{claim} [S5] [S1].", _DRAW, _OTHER)


def test_list_with_focus_only_or_colliding_times() -> None:
    q = "Name the three approaches."
    bullets = "- Timer [S1]\n- Count [S2]\n- Growth [S3]\n"
    p = _excerpt(10, "One", "Two", "Three", "This is the one we're going to focus on.")
    extra = "Growth is the best method for every problem [S4]."
    assert "best method" not in _answer(q, bullets + extra, p)
    both = _excerpt(13, "This is the best method.")
    assert "best method" in _answer(q, bullets + extra, p, both)


def test_formula_link_needs_the_named_rule_and_matching_math_on_its_slide() -> None:
    a = _excerpt(15, "Here is the law of addition.")
    b = _excerpt(
        30,
        "This is called the law of multiplication.",
        slide="Law of Multiplication\n- O(h(n)) * O(k(n)) is O(h(n) * k(n))",
    )
    question = "Explain the law of multiplication."
    reply = r"Mathematically, $O(h(n)) \times O(k(n))$ is $O(h(n) \times k(n))$ [S1]."
    assert _answer(question, reply, a, b) == reply.replace("[S1]", "[00:30]")
    changed = reply.replace("h(n)", "h(m)")
    assert "[00:15]" in _answer(question, changed, a, b)
    assert "[00:15]" in _answer("What is the law of division?", reply, a, b)
    assert "[00:15]" in _answer(question, reply.replace("[S1]", "[S1] [S2]"), a, b)
    assert "[00:15]" in _answer(question, reply, a, _excerpt(30, "Law of multiplication."))
