"""Only edit a claim when the fitted passages disambiguate it."""

import pytest

from lecture_api.qa_context import _prioritise_setup
from lecture_rag.index import Hit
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


@pytest.mark.parametrize(
    ("question", "speech", "slide", "phrase", "expected"),
    [
        (
            "Is this valid syntax?",
            "Operator, operand, operator.",
            '4+"cat" → static semantic error',
            "`operator, operand, operator`",
            "`operand, operator, operand`",
        ),
        (
            "Move a tower of pieces?",
            "What remains is a stack of size one.",
            "move(n-1, a, c)\nmove(1, a, b)\nmove(n-1, c, b)",
            "bottom disk of size 1",
            "single remaining bottom disk",
        ),
        (
            "How do we prepare the string?",
            "Loop over the mutated string.",
            "text = text.lower()",
            "mutated string",
            "lowercase string",
        ),
        (
            "How does the cache work?",
            "Initialize it to the base cases.",
            "seen = {0: 1, 1: 1}",
            "initializing a dictionary",
            "initializing a dictionary with the base cases",
        ),
    ],
)
def test_example_slips_require_matching_code_and_cited_speech(
    question: str, speech: str, slide: str, phrase: str, expected: str
) -> None:
    p = _excerpt(50, speech, "A different example.", slide=slide)
    reply = f"Consider the {phrase} [S1]."
    assert _answer(question, reply, p) == f"Consider the {expected} [00:50]."
    assert phrase in _answer(question, reply.replace("S1", "S2"), p)
    assert phrase in _answer(question, reply, _excerpt(50, speech))
    assert phrase in _answer(question, "It is wrong to say " + reply, p)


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


def test_pass_count_must_not_cite_another_algorithms_stopping_rule() -> None:
    other = _excerpt(2, "We stop after a pass without a swap.", slide="Another algorithm")
    fixed = _answer(_COST, "It requires `n-1` passes [S2].", other, _PASSES)
    assert "linear in the worst case [00:31]" in fixed
    assert "[00:02]" not in fixed


def test_a_disputed_loop_count_cannot_correct_an_answer() -> None:
    p = _excerpt(
        45,
        "There are order n things inside the loop.",
        "We don't repeat the loop n times.",
        slide="while changes:\nMultiple passes until no more swaps",
    )
    assert (
        _answer(_COST, "It requires `n-1` passes [S1].", p) == "It requires `n-1` passes [00:45]."
    )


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
    conflict = _excerpt(
        90,
        "Set the bounds.",
        "We make our first guess halfway in between.",
        "We don't use floating point division.",
        slide="guess = (low + high)/2.0",
    )
    assert "floating" not in _answer(q, reply, conflict)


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


def test_separate_position_bullets_use_the_explicit_pass_explanation() -> None:
    q = "Which positions are guaranteed after two passes of a sort?"
    p = _excerpt(
        20,
        "After the first one the largest element is at the end.",
        "After the second one the largest thing left is in the next place.",
        "After the first pass the biggest thing is here.",
        "After the second pass the second biggest thing is there.",
    )
    reply = (
        "- The largest element is at the end of the list [S3].\n"
        "- The second biggest thing is in the second-from-the-end position [S4]."
    )
    assert _answer(q, reply, p) == reply.replace("[S3]", "[00:20]").replace("[S4]", "[00:21]")
    assert "[00:22]" in _answer(q, reply.replace("end of the list", "start of the list"), p)
    assert "[00:23]" in _answer(q, reply.replace("second biggest", "smallest"), p)
    assert "[00:22]" in _answer(q, reply, _excerpt(20, *(s.text for s in p.sentences[1:])))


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
    conflict = _excerpt(200, "The root of numbers less than 1 is not outside that boundary.")
    assert "below one" not in _answer(q, reply, p, conflict)
    reply = "The midpoint is `(high + low)/2.0` [S2]."
    assert "floating-point division [00:52]" in _answer(q, reply, p)


def test_initial_assignments_and_midpoint_use_their_own_walkthrough() -> None:
    q = "How does cube root bisection choose its initial bounds and first guess?"
    other = _excerpt(10, "We will see three different algorithms.")
    setup = _excerpt(
        50,
        "We initialize the two bounds.",
        "The low bound is 0 and the high bound is cube.",
        "The guess cubed cannot be greater than cube.",
        "The first guess is halfway between them.",
        "Use floating point division.",
        slide="low = 0\nhigh = cube\nguess = (high + low)/2.0",
    )
    exception = _excerpt(200, "The root of numbers less than 1 is outside that boundary.")
    reply = (
        "The lecturer sets the low boundary to `0` [S3] and the high boundary to the cube "
        "itself (`high = cube`) [S2] [S1] because a guess to the power of `3` cannot be greater "
        "than the cube [S4]. The first guess is made halfway between these boundaries using "
        "floating-point division (`guess = (high + low)/2.0`) [S5] [S6] [S1]."
    )
    fixed = _answer(q, reply, other, setup, exception)
    assert "`low = 0` and `high = cube` [00:51]" in fixed
    assert "positive inputs below one" in fixed
    assert "[03:20]" in fixed
    assert "[00:53] [00:54]" in fixed
    assert "[00:10]" not in fixed
    assert _answer(q, fixed, other, setup, exception) == fixed
    assert "cannot be greater" in _answer(q, reply, other, setup)
    assert "[00:10]" in _answer(q, reply.replace("/2.0", "/3.0"), other, setup, exception)
    assert "[00:10]" in _answer(
        q, reply, other, setup.model_copy(update={"slide": None}), exception
    )


def test_step_total_ignores_conflicting_totals_but_preserves_supporting_steps() -> None:
    p = _excerpt(
        12,
        "So 2x plus 3 operations.",
        "Count the return.",
        "4n plus 2 is the total number of steps.",
    )
    q = "How many steps are there?"
    reply = "Counting the return brings the total to $4n + 2$ [S1] [S2] [S3]."
    assert _answer(q, reply, p).endswith("$4n + 2$ [00:13] [00:14].")
    assert "[00:12]" in _answer(q, reply.replace("4n", "6n"), p)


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
    # The same second can hold a chapter preview and a distinct supporting sentence.
    preview = _excerpt(61, "Let's talk about the drawing.")
    collision = _answer(q, f"{claim} [S3] [S5].", _DRAW, steps, preview)
    assert "[00:42] [01:01]." in collision


def test_list_with_focus_only_or_colliding_times() -> None:
    q = "Name the three approaches."
    bullets = "- Timer [S1]\n- Count [S2]\n- Growth [S3]\n"
    p = _excerpt(10, "One", "Two", "Three", "This is the one we're going to focus on.")
    extra = "Growth is the best method for every problem [S4]."
    assert "best method" not in _answer(q, bullets + extra, p)
    both = _excerpt(13, "This is the best method.")
    assert "best method" in _answer(q, bullets + extra, p, both)


def test_loop_cost_distinguishes_element_visits_and_accumulated_scans() -> None:
    q = "What is the worst case for linear search?"
    p = _excerpt(
        40,
        "It is order n.",
        "In the worst case we look n times through the loop.",
        slide="for j in range(len(data)):\n    if data[j] == v: return True",
    )
    reply = "In the worst case we look through the list $n$ times [S1]."
    assert "inspect all $n$ elements once [00:41]" in _answer(q, reply, p)
    assert "inspect" not in _answer(q, reply, p.model_copy(update={"slide": None}))
    q = "Why is this quadratic if the inner loop shrinks?"
    p = _excerpt(
        12,
        "The remainder takes n minus 1 then n minus 2.",
        "This is still quadratic.",
        slide="inner loop executes len(items) - i times",
    )
    reply = "Although it shrinks to $n - 1$ [S1], the outer $n$ term dominates the complexity [S2]."
    assert "total work" in _answer(q, reply, p)
    assert "total work" not in _answer(q, reply, p.model_copy(update={"slide": None}))


def test_worst_case_scan_distinguishes_one_pass_from_n_repeated_scans() -> None:
    q = "Does early stopping improve the worst case in sequential search?"
    p = _excerpt(
        40,
        "It's still order n.",
        "In the worst case we're looking n times through the loop.",
        slide="for i in range(len(L)):\n    if L[i] > e: return False",
    )
    reply = (
        "In the worst case you still have to look through the list $n$ times "
        "before you can decide to bail out [S1]."
    )
    assert _answer(q, reply, p) == (
        "In the worst case you still have to inspect all $n$ elements once [00:41] [00:40]."
    )
    assert "inspect" not in _answer(q, reply, p.model_copy(update={"slide": None}))
    alternate = reply.replace(
        "before you can decide", "before reaching a point where you can decide"
    )
    assert _answer(q, alternate, p) == _answer(q, reply, p)


def test_shrinking_selection_sort_work_is_a_sum_even_across_sentences() -> None:
    q = "Why is selection sort quadratic?"
    p = _excerpt(
        12,
        "The remainder has n minus 1, then n minus 2 elements.",
        "This is still quadratic.",
        "The n term dominates.",
        "That is quadratic.",
        slide="Selection sort\ninner loop executes len(items) - start times",
    )
    reply = (
        "The passes shrink to $n - 1$ [S1]. "
        "Even though $n$ gets smaller, the $n$ term dominates [S3], "
        "resulting in an overall quadratic complexity of $O(n^2)$ [S4]."
    )
    fixed = _answer(q, reply, p)
    assert r"$n + (n - 1) + \cdots + 1 = n(n + 1)/2$" in fixed
    assert "dominates" not in fixed
    assert "dominates" in _answer(q.replace("selection", "bubble"), reply, p)
    assert "dominates" in _answer(q, reply.replace("[S3]", "[S5]"), p)
    alternate = (
        "The passes shrink to $n - 1$ [S1]. "
        "Although the inner work gets smaller, the leading $n$ term dominates [S3]."
    )
    assert "The total work is" in _answer(q, alternate, p)
    assert "dominates" in _answer(q, alternate.replace("[S1]", "[S2]"), p)


def test_addition_rule_supplies_formula_and_worked_example_for_sequential_pieces() -> None:
    q = "What is the law of addition for orders of growth?"
    p = _excerpt(
        10,
        "For sequential pieces, use the law of addition for orders of growth.",
        "That is order of n plus order of n squared.",
        "Consider n plus n squared.",
        "That's the dominant term.",
        "It is n squared.",
    )
    reply = (
        "The law of addition says that for sequential pieces the result is the "
        "combination of the orders of growth [S1]."
    )
    fixed = _answer(q, reply, p)
    assert "$O(f) + O(g) = O(f + g)$ [00:10]" in fixed
    assert "$O(n) + O(n^2)$ [00:11] gives $O(n + n^2)$ [00:12]" in fixed
    assert "simplifies to $O(n^2)$ [00:14]" in fixed
    assert "$O(f)" not in _answer(q, reply, _excerpt(10, p.sentences[0].text))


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
    intro = _excerpt(15, "Consider each part separately.", "Here is the law of addition.")
    latex = reply.replace("Mathematically,", "This is expressed as").replace("O(", r"\mathcal{O}(")
    assert "[00:30]" in _answer(question, latex, intro, b)
    assert "[00:15]" in _answer(question, latex, _excerpt(15, "Another rule."), b)


_STEP = "How do a smaller increment and a larger epsilon affect speed and accuracy?"
_TRADEOFF = _excerpt(
    14,
    "You can get more accurate answers if your step size is really, really small.",
    "If you increment by 0.001, your program will be a lot slower.",
    "A bigger epsilon sacrifices accuracy but finds a solution faster.",
    slide="decreasing increment size → slower program\n→ less accurate answer",
)


def test_spoken_tradeoff_resolves_conflicting_accuracy_claims() -> None:
    reply = (
        "A smaller increment or a decreasing increment size results in a slower program "
        "and a less accurate answer [S2], but you can get more accurate answers [S1].\n\n"
        "A larger epsilon sacrifices accuracy but is faster [S3]."
    )
    result = _answer(_STEP, reply, _TRADEOFF)
    assert "less accurate" not in result
    assert "more accurate" in result
    assert "[00:14]" in result
    assert "slower" in result
    assert "[00:15]" in result
    assert result.endswith("A larger epsilon sacrifices accuracy but is faster [00:16].")


def test_accuracy_correction_requires_the_matching_step_and_citation() -> None:
    reply = "A smaller step size leads to less accurate results [S2]."
    assert "less accurate" not in _answer(_STEP, reply, _TRADEOFF)
    for other in (
        "A larger epsilon leads to less accurate results [S2].",
        "The slide says a smaller step size leads to less accurate results [S2].",
        "A smaller step size leads to less accurate results [S3].",
        "A smaller step size does not lead to less accurate results [S2].",
        "A smaller step size is slower, but a larger epsilon gives less accurate results [S2].",
        "A smaller step size leads to less accurate results [S2] [S3].",
    ):
        assert "less accurate" in _answer(_STEP, other, _TRADEOFF)
    conflict = _excerpt(30, "A smaller step size gives less accurate results.")
    assert "less accurate" in _answer(_STEP, reply, _TRADEOFF, conflict)
    assert "less accurate" in _answer(_STEP, reply, _excerpt(14, "A different example.", "Slower."))


_BOUNDS = "Why can't repeated halving find the cube root of 0.25 with the original bounds?"
_SETUP = _excerpt(
    20,
    "For the cube root the low boundary is 0 and the high boundary is the cube.",
    slide="low = 0\nhigh = cube\nguess = (high + low)/2.0",
)
_EXAMPLE = _excerpt(
    40,
    "Let's find the cube root of 0 .25.",
    "My low is this one and my high is this one.",
    "We never find it because the root of 0 .25 lies outside the boundary.",
)


def test_bounds_come_from_the_algorithm_and_worked_input() -> None:
    reply = (
        "The initial boundaries are set with `low` at `0` and `high` at `1` [S3]. "
        "The root falls outside that initial `0` and `1` boundary [S4]. "
        "Each step halves the range [S4]."
    )
    result = _answer(_BOUNDS, reply, _SETUP, _EXAMPLE)
    assert "`1`" not in result
    assert result.count("0.25") == 2
    assert "[00:20]" in result
    assert "[00:42]" in result
    assert result.endswith("Each step halves the range [00:42].")
    interval = "The original interval is [0, 1] [S3]."
    fixed = _answer(_BOUNDS, interval, _SETUP, _EXAMPLE)
    assert "[0, 0.25]" in fixed
    assert "[00:20]" in fixed


def test_overview_uses_the_actual_initial_interval_for_the_worked_value() -> None:
    q = "Summarise the entire lecture."
    reply = (
        "For numbers less than 1 (such as finding the cube root of `0.25`), "
        "the actual cube root lies outside the initial `0` to `1` boundaries, "
        "causing the search to fail [S2] [S4]."
    )
    fixed = _answer(q, reply, _SETUP, _EXAMPLE)
    assert "initial interval is `0` to `0.25` [00:20] [00:40] [00:42]" in fixed
    assert "root lies above `0.25`" in fixed
    assert _answer(q, fixed, _SETUP, _EXAMPLE) == fixed
    assert "`1`" in _answer(q, reply, _EXAMPLE)
    assert "`1`" in _answer(q, reply.replace("0.25", "0.5"), _SETUP, _EXAMPLE)
    assert "`1`" in _answer(q, reply, _SETUP, _EXAMPLE, _excerpt(70, "The cube root of 0.75."))
    assert "`1`" in _answer(q, reply.replace("[S2] [S4]", "[S1]"), _SETUP, _EXAMPLE)


def test_explicit_initial_assignment_needs_its_own_citation() -> None:
    reply = (
        "The initial low boundary is set to `0` and the high boundary is set to `cube` "
        "(which is `0.25`) [S3]."
    )
    fixed = _answer(_BOUNDS, reply, _SETUP, _EXAMPLE)
    assert fixed.endswith("(which is `0.25`) [00:20].")
    assert _answer(_BOUNDS, fixed, _SETUP, _EXAMPLE) == fixed
    assert "00:20" not in _answer(_BOUNDS, reply.replace("0.25", "0.5"), _SETUP, _EXAMPLE)


def test_cube_root_explanation_is_limited_to_the_worked_input() -> None:
    claim = (
        "Because the actual cube root of numbers less than $1$ is outside that boundary, "
        "halving the interval will never reach it [S4]."
    )
    result = _answer(_BOUNDS, claim, _SETUP, _EXAMPLE)
    assert "cube root of 0.25 is greater than the upper bound of 0.25" in result
    assert "numbers less than" in _answer(_BOUNDS, claim, _EXAMPLE)
    assert "numbers less than" in _answer(_BOUNDS, claim.replace("S4", "S1"), _SETUP, _EXAMPLE)
    initial = claim.replace("that boundary", "the initial boundary")
    assert _answer(_BOUNDS, initial, _SETUP, _EXAMPLE) == result


def test_initial_bounds_can_be_confirmed_by_the_adjacent_spoken_explanation() -> None:
    rule = (
        "For the cube root the low boundary is going to be 0 and the high boundary "
        "is going to be just my cube."
    )
    reason = "Because a guess to the power of 3 cannot be any greater than cube."
    setup = _excerpt(20, rule, reason)
    claim = (
        "The initial boundaries are set such that low is $0$ and high is $1$ [S3] [S4]. "
        "Because the actual cube root of numbers less than $1$ is outside the initial boundary, "
        "halving the interval will never reach it [S5]."
    )
    fixed = _answer(_BOUNDS, claim, setup, _EXAMPLE)
    assert "high is $0.25$ [00:20]" in fixed
    assert "greater than the upper bound of 0.25" in fixed
    assert "$1$" not in fixed
    for other in (
        _excerpt(20, rule),
        _excerpt(20, rule.replace("my cube", "twice the cube"), reason),
    ):
        assert "$1$" in _answer(_BOUNDS, claim, other, _EXAMPLE)
    assert "$1$" in _answer(_BOUNDS, claim, setup, _EXAMPLE.model_copy(update={"sentences": []}))


def test_correct_bounds_still_need_the_setup_and_an_input_specific_explanation() -> None:
    reply = (
        "The initial low boundary is 0 and the high boundary is the cube (0.25), "
        "but the cube root of a number less than 1 is greater than the number itself, "
        "placing the root outside those bounds [S3] [S4]."
    )
    fixed = _answer(_BOUNDS, reply, _SETUP, _EXAMPLE)
    assert "(0.25) [00:20]" in fixed
    assert "cube root of 0.25 is greater than 0.25" in fixed
    assert "[00:41] [00:42]" in fixed
    assert _answer(_BOUNDS, fixed, _SETUP, _EXAMPLE) == fixed
    assert "less than 1" in _answer(
        _BOUNDS, reply, _SETUP.model_copy(update={"slide": None}), _EXAMPLE
    )
    assert "less than 1" in _answer(_BOUNDS, reply.replace("0.25", "0.5"), _SETUP, _EXAMPLE)


def test_diagram_scale_and_repeated_halving_use_the_original_assignment() -> None:
    question = _BOUNDS.replace("0.25", "0.5")
    example = _excerpt(
        40,
        "So I have this 0 and 1.",
        "Let's find the cube root of 0.5.",
        "My low is this one and my high is this one.",
        "I'm going to be halving my interval.",
        "The root of 0.5 is outside that boundary.",
        "A different example follows.",
    )
    initial = "The initial boundaries are set with `low` at `0` and `high` at `1` [S2] [S4]."
    repeat = (
        "Repeatedly halving the interval keeps the search restricted between `0` and `1`, "
        "so the program will never reach the answer [S5] [S6]."
    )
    fixed = _answer(question, initial + " " + repeat, _SETUP, example)
    assert "`high` at `0.5` [00:20]" in fixed
    assert "between `0` and `0.5`, so" in fixed
    assert "[00:43] [00:44]" in fixed
    assert _answer(question, fixed, _SETUP, example) == fixed
    for other in (
        initial.replace(" [S4]", ""),
        initial.replace("S2", "S7"),
        repeat.replace("S5", "S7"),
    ):
        assert "`1`" in _answer(question, other, _SETUP, example)
    decimal = initial.replace("`1`", "1.5")
    assert "1.5" in _answer(question, decimal, _SETUP, example)


def test_inline_math_bounds_and_repeated_interval_use_the_same_input() -> None:
    reply = (
        "The initial boundaries are set with `low` at $0$ and `high` at $1$ [S3]. "
        "The cube root of `0.25` lies outside those boundaries [S4]. "
        "Because the actual cube root for numbers less than $1$ is outside that boundary, "
        "repeatedly halving the interval between $0$ and $1$ will never reach the answer [S4]."
    )
    result = _answer(_BOUNDS, reply, _SETUP, _EXAMPLE)
    assert "`high` at $0.25$ [00:20]" in result
    assert "between $0$ and $0.25$" in result
    assert "$1$" not in result
    assert "numbers less than" not in result
    assert "cube root of 0.25 is greater than the upper bound of 0.25" in result
    assert "never reach the answer [00:42]" in result
    assert _answer(_BOUNDS, result, _SETUP, _EXAMPLE) == result
    assert "$1$" in _answer(_BOUNDS, reply, _EXAMPLE)
    assert "$1$" in _answer(_BOUNDS, reply, _SETUP, _EXAMPLE.model_copy(update={"sentences": []}))


def test_math_interval_keeps_its_delimiters_and_the_setup_citation() -> None:
    reply = "The original interval is $[0, 1]$ [S3]."
    assert _answer(_BOUNDS, reply, _SETUP, _EXAMPLE) == (
        "The original interval is $[0, 0.25]$ [00:20]."
    )


@pytest.mark.parametrize(
    "claim",
    [
        "The diagram shows an interval between $0$ and $1$ [S3].",
        "For a cube root of $0.75$, the high boundary is $1$ [S3].",
        "If the initial high boundary were $1$ [S3], the root would be inside.",
        "Halving the interval between $0$ and $1$ will never reach the answer [S5].",
        "Halving the interval between $0$ and $1$ will never reach the answer [S4] [S5].",
        "An alternative interval between $0$ and $1$ is being considered [S4].",
    ],
)
def test_do_not_rewrite_other_ranges_or_unsupported_intervals(claim: str) -> None:
    result = _answer(_BOUNDS, claim, _SETUP, _EXAMPLE, _excerpt(50, "A separate demonstration."))
    assert "$1$" in result


@pytest.mark.parametrize("ranked", [True, False])
def test_fitting_preserves_the_setup_for_a_later_counterexample(ranked: bool) -> None:
    passages = [_EXAMPLE, *(_excerpt(i, "A different computation.") for i in range(50, 110, 10))]
    hits = [
        Hit(
            lecture_id=p.lecture_id,
            segment_id=p.segment_id,
            start_s=p.start_s,
            end_s=p.end_s,
            slide_id=None,
            slide_title=None,
            chapter=None,
            transcript=" ".join(s.text for s in p.sentences),
            text="",
            score=1.0,
        )
        for p in [*passages, _SETUP]
    ]
    hits[-1].score = float(ranked)
    chosen = _prioritise_setup(_BOUNDS, hits)
    assert chosen[:3] == [*hits[:2], hits[-1]]
    assert chosen[3:] == hits[2:-1]
    assert _prioritise_setup("Why does the computation fail?", hits) == hits
    alternative = hits[-1].model_copy(update={"segment_id": "other"})
    assert _prioritise_setup(_BOUNDS, [*hits, alternative]) == [*hits, alternative]


def test_explicit_example_can_confirm_bounds_without_a_code_listing() -> None:
    setup = _excerpt(
        20, "For the cube root of 0.25 the lower boundary is zero and the upper is the cube."
    )
    reply = "The initial bounds were low at 0 and high at 1 [S3]."
    corrected = _answer(_BOUNDS, reply, setup, _EXAMPLE)
    assert corrected == "The initial bounds were low at 0 and high at 0.25 [00:20]."
    other = _excerpt(20, setup.sentences[0].text.replace("0.25", "0.75"))
    assert "high at 1" in _answer(_BOUNDS, reply, other, _EXAMPLE)
    scaled = _excerpt(20, setup.sentences[0].text.replace("the cube.", "twice the cube."))
    assert "high at 1" in _answer(_BOUNDS, reply, scaled, _EXAMPLE)


def test_bounds_correction_needs_verified_evidence_and_preserves_other_ranges() -> None:
    claim = "The original interval is [0, 1] [S3]."
    changed = _SETUP.model_copy(update={"slide": None})
    assert "[0, 1]" in _answer(_BOUNDS, claim, changed, _EXAMPLE)
    assert "[0, 1]" in _answer(_BOUNDS.replace("0.25", "0.75"), claim, _SETUP, _EXAMPLE)
    assert "[0, 1]" in _answer(_BOUNDS, claim, _SETUP, _excerpt(40, "Another case.", "Look."))
    contradictory = _excerpt(60, "The cube root starts with low at 0 and high at 1.")
    assert "[0, 1]" in _answer(_BOUNDS, claim, _SETUP, _EXAMPLE, contradictory)
    different = _excerpt(
        40, "Find the cube root of 0.25.", "The root of 0.9 is outside the bounds."
    )
    assert "[0, 1]" in _answer(_BOUNDS, claim, _SETUP, different)
    for other in (
        "The graph shows an axis from [0, 1] [S3].",
        "The original interval is not [0, 1] [S3].",
        "If the original interval were [0, 1] [S3], the root would be inside.",
        "The original interval is [0, 1] [S5].",
        "The original interval is [0, 1] [S3] [S5].",
        "The original interval for 2 is [0, 1] [S3].",
    ):
        assert "[0, 1]" in _answer(_BOUNDS, other, _SETUP, _EXAMPLE, _excerpt(51, "A graph."))
