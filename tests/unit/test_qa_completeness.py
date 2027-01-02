"""Complete a cited explanation only when the fitted lecture supplies the missing step."""

from tests.unit.test_qa import _excerpt
from tests.unit.test_qa_validation import _answer

_LOOP = "def accumulate(a, b):\ntotal = 0\nwhile b > 0:\ntotal += a\nb -= 1\nreturn total"
_STEPS = _excerpt(
    10,
    "I might call it total, which starts at 0.",
    "As long as b is greater than 0, what do I do?",
    "Add a to total, reduce b by 1, and then return the total.",
    slide=_LOOP,
)
_QUESTION = "How does accumulate compute the product by addition?"
_REPLY = (
    "`accumulate` uses a `while` loop that runs as long as `b` is greater than 0 [S2]. "
    "In each iteration, it adds `a` to `total` and decreases `b` by 1 [S3]."
)


def test_missing_initialization_and_return_need_the_same_named_loop() -> None:
    answer = _answer(_QUESTION, _REPLY, _STEPS)
    assert "`total` at `0` [00:10]" in answer
    assert "returns" in answer
    assert "[00:12]" in answer
    assert "adds `a`" in answer
    assert "decreases `b`" in answer
    for code in (_LOOP.replace("total = 0", "total = 2"), _LOOP.replace("return total", "")):
        assert "returns" not in _answer(
            _QUESTION, _REPLY, _excerpt(10, *(s.text for s in _STEPS.sentences), slide=code)
        )
    assert "returns" not in _answer(_QUESTION, _REPLY.replace("S3", "S1"), _STEPS)
    assert "returns" not in _answer("How does division work?", _REPLY, _STEPS)
    assert "returns" not in _answer(_QUESTION, _REPLY.replace("adds", "subtracts"), _STEPS)


def test_complete_or_conflicting_trace_keeps_original_steps() -> None:
    complete = "`accumulate` starts `total` at 0 [S1]. " + _REPLY + " It returns `total` [S3]."
    assert _answer(_QUESTION, complete, _STEPS).count("returns") == 1
    other = _excerpt(40, "The number starts at 1.", slide=_LOOP.replace("total = 0", "total = 1"))
    assert "returns" not in _answer(_QUESTION, _REPLY, _STEPS, other)


def test_initialized_loop_with_two_update_links_also_returns_the_total() -> None:
    reply = (
        "`accumulate` starts `total` at 0 [S1] and loops while b is positive [S2]. "
        "On each iteration, it adds `a` to `total` [S3] and reduces `b` by 1 [S3]."
    )
    fixed = _answer(_QUESTION, reply, _STEPS)
    assert fixed.count("starts") == 1
    assert fixed.endswith("It returns `total` when the loop ends [00:12].")
    assert "adds `a` to `total` and reduces `b` by 1 [00:12]" in fixed
    with_return = reply + " It returns `total` [S3]."
    assert _answer(_QUESTION, with_return, _STEPS).count("returns") == 1
    assert "returns" not in _answer(_QUESTION, reply.replace("total` [S3]", "total` [S2]"), _STEPS)
    assert "returns" not in _answer(_QUESTION, reply, _STEPS.model_copy(update={"slide": None}))


def test_initialization_uses_the_assignment_not_a_preview_of_iteration() -> None:
    preview = _excerpt(5, "Loops lead to iterative algorithms.")
    reply = "`accumulate` initializes `total` to `0` [S2] [S1] `total = 0`."
    assert _answer(_QUESTION, reply, preview, _STEPS) == (
        "`accumulate` initializes `total` to `0` [00:10] `total = 0`."
    )
    assert "[00:05]" in _answer(_QUESTION, reply, _excerpt(5, "Another example."), _STEPS)
    assert "[00:05]" in _answer(_QUESTION, reply.replace("`0`", "`1`"), preview, _STEPS)
    assert "[00:05]" in _answer(_QUESTION, reply.replace("S2", "S3"), preview, _STEPS)
    assert "[00:05]" in _answer(
        _QUESTION, reply, preview, _STEPS.model_copy(update={"slide": None})
    )


def test_student_record_search_needs_the_collection_and_the_spoken_purpose() -> None:
    q = "What example illustrates searching an explicit collection?"
    collection = "The collection is explicit."
    records = "For example, we have the data records of students."
    purpose = "Find a particular student so I can record their exam grade."
    p = _excerpt(20, collection, records, purpose)
    reply = "Data records of students [S2]."
    fixed = _answer(q, reply, p)
    assert "student records [00:21]" in fixed
    assert "particular student to enter their exam grade [00:22]" in fixed
    assert _answer(q, fixed, p) == fixed
    assert "exam grade" not in _answer(q, reply, _excerpt(20, collection, records))
    assert "exam grade" not in _answer(
        q, reply, _excerpt(20, "An implicit example.", records, purpose)
    )
    assert "exam grade" not in _answer(
        q, reply, _excerpt(20, collection, records, "I cannot " + purpose)
    )
    assert "exam grade" not in _answer(q, reply.replace("S2", "S1"), p)
    assert "exam grade" not in _answer("Which records are shown?", reply, p)


def test_parallel_list_alignment_needs_the_insertion_and_index_evidence() -> None:
    p = _excerpt(
        30,
        "Each field has its own list.",
        "Store the information at the same index in each list.",
        "If I add to a list, I must use the same spot in the others.",
        slide="Store values at the same index. Each index refers to one person.",
    )
    other = _excerpt(10, "This factorial is the product of the positive integers.")
    question = "Why would inserting a record in just one list cause trouble?"
    reply = (
        "Use the same spot in all lists [S4]. Data is stored across separate lists at the "
        "same index [S1]. The indices no longer correspond to the same person [S1]."
    )
    answer = _answer(question, reply, other, p)
    assert "same spot in all lists [00:32]" in answer
    assert "same index [00:31]" in answer
    assert "same person [00:31]" in answer
    assert "[00:10]" not in answer
    assert "[00:10]" in _answer(question, reply, other, p.model_copy(update={"slide": None}))
    assert "[00:10]" in _answer(question, reply.replace("spot", "time"), other, p)
    assert "[00:30]" in _answer(question, reply.replace("[S1]", "[S2]"), other, p)


def test_cache_initialization_is_separate_from_the_first_lookup() -> None:
    start = _excerpt(
        10,
        "I initialize the dictionary to the base cases.",
        "If I've already computed this,",
    )
    code = "if k in memo:\nreturn memo[k]\nmemo = {0: 1, 1: 1}"
    lookup = _excerpt(13, "Return it from the dictionary.", slide=code)
    question = "How does a cache avoid repeated calls?"
    reply = "- It checks if the value is in the dictionary [S1] [S2]."
    fixed = _answer(question, reply, start, lookup)
    assert fixed == (
        "- The dictionary starts with the base cases [00:10]. "
        "It checks if the value is in the dictionary [00:11]."
    )
    assert "base cases" not in _answer(question, reply, start)
    assert "base cases" not in _answer(question, reply, start, _excerpt(13, "Return it.", slide=""))
    assert "base cases" not in _answer(question, reply.replace("[S1] ", ""), start, lookup)
    assert "base cases" not in _answer(
        question, reply, start, _excerpt(50, "Return it.", slide=code)
    )
    full = "The cache starts with the base cases [S1].\n" + reply
    assert _answer(question, full, start, lookup).count("base cases") == 1


def test_stack_size_counts_items_and_does_not_measure_the_disk() -> None:
    question = "How does moving a tower of disks work?"
    reply = "Move the bottom single disk of size 1 to the other peg [S1]."
    code = "move(n-1, x, y, z)\nmove(1, x, z, y)\nmove(n-1, y, z, x)"
    passage = _excerpt(90, "What's left is a tower size 1.", slide=code)
    assert "single remaining bottom disk" in _answer(question, reply, passage)
    assert "of size 1" in _answer(question, reply, _excerpt(90, "The disk measures one."))
    assert "of size 1" in _answer(question, "It is wrong to say " + reply, passage)
    assert "size 1" in _answer(question, "Move a stack of size 1 [S1].", passage)


_NESTED = _excerpt(
    70,
    "This rule applies to nested statements or nested loops.",
    "The outer loop runs n times.",
    "For each iteration, the inner loop does order n work.",
    "The result is order n times n or n squared.",
    slide="Law of multiplication\nfor i in range(n):\nfor j in range(n):",
)
_QUADRATIC = "Why is a loop inside another loop usually quadratic?"
_EXAMPLE = (
    "For example, if the outer loop goes $n$ times and the inner loop goes $n$ times "
    "for every iteration of the outer loop, the complexity is $O(n) * O(n) = O(n^2)$ [S1]."
)


def test_nested_loop_example_uses_the_actual_counts_and_product() -> None:
    answer = _answer(_QUADRATIC, _EXAMPLE, _NESTED)
    assert "[01:11] [01:12] [01:13]" in answer
    assert "[01:10]" not in answer
    assert "$O(n) * O(n) = O(n^2)$" in answer
    assert "[01:10]" in _answer(_QUADRATIC, _EXAMPLE, _NESTED.model_copy(update={"slide": None}))
    assert "[01:10]" in _answer(_QUADRATIC, _EXAMPLE.replace("n^2", "n^3"), _NESTED)
    assert "[01:10]" in _answer("How does a single loop work?", _EXAMPLE, _NESTED)
    other = _excerpt(40, "An alternative demonstration uses a rectangular grid.")
    assert "[00:40]" in _answer(_QUADRATIC, _EXAMPLE, other, _NESTED)


def test_worked_example_citations_preserve_the_formula_and_drop_stray_slide_labels() -> None:
    reply = (
        "- Comparison: The outer loop goes $n$ times [S2] and the inner loop goes "
        "$n$ times for every outer loop iteration [30:00] (or slide 4), resulting in "
        "$O(n) * O(n) = O(n*n) = O(n^2)$ [30:00] (or slide 4)."
    )
    answer = _answer("What is the law of multiplication?", reply, _NESTED)
    assert "[01:11]" in answer
    assert "[01:12]" in answer
    assert "[01:13]" in answer
    assert "[30:00]" not in answer
    assert "or slide" not in answer
    assert "$O(n) * O(n) = O(n*n) = O(n^2)$" in answer
    assert "[30:00]" in _answer("What is the law of addition?", reply, _NESTED)


def test_multiplication_formulas_point_to_the_rule_and_product_not_addition() -> None:
    earlier = _excerpt(10, "The law of addition applies to sequential pieces.")
    p = _excerpt(
        60,
        "This is the law of multiplication.",
        *(s.text for s in _NESTED.sentences),
        slide="Law of multiplication\n- O(f(n)) * O(g(n)) is O(f(n) * g(n))\n"
        "for i in range(n):\nfor j in range(n):",
    )
    q = "What is the law of multiplication for orders of growth?"
    reply = (
        r"Formally, $O(f(n)) \times O(g(n))$ is $O(f(n) \times g(n))$ [S1]."
        "\nFor example, the outer loop and inner loop give "
        r"$O(n) \times O(n) = O(n \times n) = O(n^2)$ [S1]."
    )
    fixed = _answer(q, reply, earlier, p)
    assert " [00:10]" not in fixed
    assert " [01:00]" in fixed
    assert " [01:02] [01:03] [01:04]" in fixed
    assert "[00:10]" in _answer(q, reply.replace("n^2", "n^3"), earlier, p)
    assert "[00:10]" in _answer(q, reply.replace("f(n)", "f(m)"), earlier, p)
    assert "[00:10]" in _answer(q, reply, earlier, p.model_copy(update={"slide": None}))
    assert "[00:10]" in _answer(q, reply, _excerpt(10, "An unrelated rule."), p)
    assert "[00:10]" in _answer(q, reply.replace("inner loop", "input"), earlier, p)


def test_slide_labels_resolve_only_to_a_matching_formula_and_demonstration() -> None:
    source = _excerpt(
        60,
        "This is the law of multiplication.",
        "I'm looping for i from 0 up to n.",
        "For every value of i, I'm looping for j from 0 up to n, and printing out a.",
        *[s.text for s in _NESTED.sentences],
        slide="Law of multiplication\n- O(f(n)) * O(g(n)) is O(f(n) * g(n))\n"
        "for i in range(n):\nfor j in range(n):\nprint('a')",
    )
    reply = (
        "- Formula: $O(f(n)) * O(g(n))$ is $O(f(n) * g(n))$ [30:00] (or slide 3)\n"
        "- Worked example: `for i in range(n):` nested with `for j in range(n): print('a')` "
        "[30:00] (or slide 3)"
    )
    question = "What is the law of multiplication?"
    answer = _answer(question, reply, source)
    assert "[01:00]" in answer
    assert "[01:01] [01:02]" in answer
    assert "or slide" not in answer
    changed = reply.replace("print('a')", "print('b')").replace("f(n)", "f(m)")
    assert _answer(question, changed, source) == changed


_SEARCH = _excerpt(
    90,
    "If the element is bigger than the thing I'm looking for, I'm done.",
    "In the worst case, I still have to go through the entire list.",
    slide="for i in range(len(items)):\nif items[i] == k: return True\n"
    "if items[i] > k: return False",
)
_SORTED = "Does a sorted list change the order of growth of linear search?"
_MISSING = (
    "- For both an unsorted and a sorted list, the worst-case behavior requires looking "
    "through the entire list because the element is not there [S2]."
)


def test_early_exit_means_absence_alone_cannot_explain_a_complete_scan() -> None:
    answer = _answer(_SORTED, _MISSING, _SEARCH)
    assert "absent" in answer
    assert "larger than" in answer
    assert "[01:30]" in answer
    assert "[01:31]" in answer
    no_slide = _SEARCH.model_copy(update={"slide": None})
    assert "larger than" not in _answer(_SORTED, _MISSING, no_slide)
    assert "larger than" not in _answer("What about unsorted linear search?", _MISSING, _SEARCH)
    assert "larger than" not in _answer(_SORTED, _MISSING.replace("S2", "S1"), _SEARCH)
    assert "larger than" not in _answer(_SORTED, "It is wrong to say " + _MISSING, _SEARCH)
    qualified = _MISSING.replace("not there", "not there and exceeds all items")
    assert "exceeds all items" in _answer(_SORTED, qualified, _SEARCH)


def test_absence_or_larger_than_all_is_too_broad_for_ordered_search() -> None:
    reply = (
        "On a sorted list the worst-case search checks the whole list if the target is not "
        "present or is greater than all elements [S2]."
    )
    fixed = _answer(_SORTED, reply, _SEARCH)
    assert "absent and larger than every item [01:30] [01:31]" in fixed
    assert "not present" in _answer(_SORTED, reply.replace("[S2]", "[S1]"), _SEARCH)
    assert "not present" in _answer(_SORTED, "It is incorrect that " + reply, _SEARCH)
    assert "not present" in _answer(_SORTED, reply, _SEARCH.model_copy(update={"slide": None}))
    different = reply.replace("greater than all elements", "the last element")
    assert _answer(_SORTED, different, _SEARCH) == different.replace("[S2]", "[01:31]")


def test_ordered_search_can_stop_before_the_end_for_an_absent_item() -> None:
    reply = (
        "For a sorted list, if the element is not present or is greater than elements in the list, "
        "you still have to go through the entire list in the worst case [S1] [S2]."
    )
    fixed = _answer(_SORTED, reply, _SEARCH)
    assert "absent and larger than every item," in fixed
    assert "worst case [01:30] [01:31]" in fixed
    assert "not present" in _answer(_SORTED, reply.replace(" [S2]", ""), _SEARCH)
    assert "not present" in _answer(_SORTED, reply.replace("sorted", "unsorted"), _SEARCH)
    repeated = _excerpt(
        90,
        "If an item is bigger than the target, stop.",
        "We only look until the item is bigger than the target.",
        "In the worst case we need to scan the entire list.",
        "Growth stays linear.",
        slide="if data[i] > x:\nreturn False",
    )
    longer = reply.replace("[S1] [S2].", "[S2] [S3], resulting in linear work [S4].")
    fixed = _answer(_SORTED, longer, repeated)
    assert "absent and larger than every item," in fixed
    assert "worst case [01:31] [01:32], resulting in linear work [01:33]" in fixed


def test_ordered_search_distinguishes_absent_target_from_last_position() -> None:
    reply = (
        "For a sorted list the worst-case search visits the entire list when the element "
        "is not present or is at the end [S1] [S2]."
    )
    fixed = _answer(_SORTED, reply, _SEARCH)
    assert "at the end or is absent and larger than every item [01:30] [01:31]" in fixed
    earlier = "It can stop early when an item is greater than the target [S1], but the"
    conditional = reply.replace("For a sorted list the", earlier)
    assert "at the end or is absent and larger than every item" in _answer(
        _SORTED, conditional, _SEARCH
    )
    assert "not present" in _answer(_SORTED, conditional.replace("stop early", "continue"), _SEARCH)
    assert "not present" in _answer(_SORTED, reply.replace("[S2]", "[S1]"), _SEARCH)
    assert "not present" in _answer(_SORTED, reply, _SEARCH.model_copy(update={"slide": None}))
    assert "not present" in _answer(_SORTED, reply.replace("at the end", "at the start"), _SEARCH)


def test_worst_case_with_an_early_exit_and_a_following_conclusion() -> None:
    reply = (
        "A sorted list lets us stop early when a value is greater than the target [S1], "
        "but the worst-case search checks all elements when the item is not present "
        "or is at the end, meaning growth is unchanged [S2] [S3]."
    )
    p = _excerpt(100, "The order is unchanged.")
    result = _answer(_SORTED, reply, _SEARCH, p)
    assert "at the end or is absent and larger than every item [01:30]" in result
    assert "meaning growth is unchanged [01:31] [01:40]" in result
    assert "not present" in _answer(_SORTED, reply.replace("S2", "S3"), _SEARCH, p)


def test_swap_explains_effect_on_the_larger_item() -> None:
    example = _excerpt(
        10,
        "I'm going to move the larger one over.",
        "I've bubbled the largest to the end.",
        slide="Swap elements in a pair such that smaller is first\nLargest unsorted item at end",
    )
    rule = _excerpt(
        40,
        "If the previous item is bigger, I'm going to flip them.",
        slide="if a[i-1] > a[i]:\n    swap(a, i-1, i)",
    )
    q = "What does bubble sort do with adjacent items in the wrong order?"
    answer = "It swaps them [S3]."
    assert _answer(q, answer, example, rule) == (
        "It swaps them, moving the larger item toward the end [00:10] [00:40]."
    )
    conditional = "When the pair is in the wrong order, it swaps them [S3]."
    assert "moving the larger item" in _answer(q, conditional, example, rule)
    compare = "If the previous item is larger than the next item, bubble sort swaps them [S3]."
    assert "moving the larger item" in _answer(q, compare, example, rule)
    assert "moving the larger item" not in _answer(q, "It is wrong to say " + answer, example, rule)
    assert _answer(q, answer, example.model_copy(update={"slide": None}), rule) == (
        "It swaps them [00:40]."
    )
    assert _answer(q, answer.replace("S3", "S2"), example, rule) == "It swaps them [00:11]."
    assert (
        _answer(q.replace("bubble", "insertion"), answer, example, rule) == "It swaps them [00:40]."
    )


def test_amortized_comparison_replaces_a_repeated_bare_marker_only_with_evidence() -> None:
    passage = _excerpt(
        20,
        "The cost of k searches is k log n.",
        "Is the cost of sorting plus that less than k searches doing linear search?",
        "Yes.",
        "For large k, the sort time becomes irrelevant.",
        slide="Amortized cost\nSORT + K*O(log n) < K*O(n)",
    )
    q = "How do k lookups change the decision to sort first?"
    reply = (
        r"$\text{SORT} + k \times O(\log n) < k \times O(n)$ [4]"
        "\nFor large $k$, the sorting time becomes irrelevant if the cost of sorting "
        "is small enough [4]."
    )
    fixed = _answer(q, reply, passage)
    assert "$ [00:20] [00:21]" in fixed
    assert "enough [00:23]" in fixed
    assert _answer(q, reply, passage.model_copy(update={"slide": None})) == reply
    other = reply.replace("<", ">")
    assert _answer(q, other, passage) == other
    assert _answer(q, reply, _excerpt(20, *(s.text for s in passage.sentences[:-1]))) == reply
    different = reply.replace("[4].", "[5].")
    assert "[5]" in _answer(q, different, passage)


def test_bubble_swap_preserves_the_flag_and_cites_the_pairwise_demonstration() -> None:
    q = "What does bubble sort do when two adjacent items are in the wrong order?"
    demo = _excerpt(
        10,
        "Move the larger one over.",
        "I've bubbled the largest to the end.",
        slide="Swap elements in a\npair so smaller is first\nLargest unsorted element\nat end",
    )
    code = _excerpt(
        40,
        "If the previous element is bigger, I flip them.",
        "Set the flag to false.",
        slide="if a[i-1] > a[i]:\n    swap = False",
    )
    reply = (
        "It flips them right there [S3], swaps elements in the pair such that the smaller "
        "is first, and sets the flag to false [S4]."
    )
    fixed = _answer(q, reply, demo, code)
    assert "larger moves toward the end [00:10] [00:40]" in fixed
    assert "sets the flag to false [00:41]" in fixed
    assert _answer(q, fixed, demo, code) == fixed
    assert "moves toward" not in _answer(q, reply.replace("[S3]", "[S4]"), demo, code)
    assert "moves toward" not in _answer(q, "It never " + reply[3:], demo, code)


def test_shuffle_condition_links_to_the_displayed_loop() -> None:
    passage = _excerpt(
        10,
        "Here is the algorithm.",
        "We spread the items randomly.",
        slide="while not is_sorted(items):\n    random.shuffle(items)",
    )
    q = "How does the random version of card sort work?"
    claim = "It stops when it is sorted, tested by the condition `while not is_sorted(items)`"
    assert _answer(q, claim + " [03:10].", passage) == claim + " [00:10]."
    assert _answer(q, claim + " [S2].", passage) == claim + " [00:11]."
    other = claim.replace("items", "data") + " [03:10]."
    assert _answer(q, other, passage) == other
    assert _answer(q, claim + " [03:10].", passage.model_copy(update={"slide": None})) == (
        claim + " [03:10]."
    )


def test_range_links_follow_the_two_branches_of_the_displayed_helper() -> None:
    q = "What limits the portion of the list examined by the bisection helper?"
    p = _excerpt(
        20,
        "Use the beginning and end indices.",
        "Search the low point to the midpoint.",
        "Otherwise go from the midpoint to high.",
        slide="if L[mid] == e: return True\nif L[mid] > e:\nif low == mid: return False\n"
        "return helper(L, e, low, mid - 1)\nelse: return helper(L, e, mid + 1, high)",
    )
    reply = (
        "If `L[mid]` equals `e`, return `True` [S2].\n"
        "If `L[mid] > e` and `low == mid`, return `False` [S3]. "
        "Otherwise call the helper with `low, mid - 1` [S1].\n"
        "If the element is not greater than the target, call the helper with `mid + 1, high` [S1]."
    )
    fixed = _answer(q, reply, p)
    assert "`True` [00:20]" in fixed
    assert "`False` [00:21]" in fixed
    assert "`low, mid - 1` [00:21]" in fixed
    assert "`mid + 1, high` [00:22]" in fixed
    assert "`True` [00:21]" in _answer(q, reply, p.model_copy(update={"slide": None}))
    assert "`True` [00:21]" in _answer("What does a loop do?", reply, p)


def test_failure_message_uses_the_revised_program_and_its_explanation() -> None:
    q = "How does the new cube root program give feedback?"
    p = _excerpt(
        20,
        "We used to be silent.",
        "We now tell the user if the input is not a perfect cube.",
        slide="if guess**3 != abs(cube):\nprint(cube, 'is not a perfect cube')",
    )
    reply = (
        "It checks if `guess**3 != abs(cube)` and prints that the cube is not a perfect cube [S1]."
    )
    assert _answer(q, reply, p) == reply.replace("[S1]", "[00:21]")
    assert "[00:20]" in _answer(q, reply, p.model_copy(update={"slide": None}))
    assert "[00:20]" in _answer(q, reply.replace("!=", "=="), p)
    assert "[00:20]" in _answer(q, "It is wrong to say " + reply, p)
    variant = reply.replace(" and prints", ", it prints")
    assert _answer(q, variant, p) == variant.replace("[S1]", "[00:21]")


def test_feedback_uses_the_speech_for_each_branch_even_after_malformed_quotes() -> None:
    question = "How does the revised cube root program improve feedback?"
    p = _excerpt(
        20,
        "Now we can deal with negative cubes.",
        "We tell the user the input is not a perfect cube.",
        "We're not going to silently fail.",
        "Here is another example.",
        slide="if guess**3 != abs(cube):\nprint(cube, 'is not a perfect cube')",
    )
    answer = (
        "* Checking if the cube is not a perfect cube and telling the user "
        "``is not a perfect cube'' [S3] instead of silently failing [S4].\n"
        "* Being able to deal with negative cubes [S2]."
    )
    result = _answer(question, answer, p)
    assert "“is not a perfect cube” [00:21] instead of silently failing [00:22]" in result
    assert "negative cubes [00:20]" in result
    assert _answer(question, result, p) == result
    orphaned = answer.replace("[S3]", "[S99]").replace("[S4]", "[S100]").replace("[S2]", "[S98]")
    assert _answer(question, orphaned, p) == result
    assert "negative cubes [00:21]" in _answer(
        question, answer, p.model_copy(update={"slide": None})
    )


def test_negative_cube_uses_separate_magnitude_and_sign_evidence() -> None:
    q = "How does the cube root algorithm handle a negative input?"
    p = _excerpt(
        20,
        "This is the introduction.",
        "Use the absolute value because we might want to find the cube root of a negative number.",
        "If the cube was less than zero, the cube root is negative.",
        slide="for guess in range(abs(cube)+1):\nif cube < 0:\n    guess = -guess",
    )
    answer = (
        "Use `for guess in range(abs(cube)+1):` [S2] [S1].\n"
        "`if cube < 0:` [S1]\n`    guess = -guess` [S1]"
    )
    fixed = _answer(q, answer, p)
    assert "[00:20]" not in fixed
    assert fixed.count("[00:21]") == 1
    assert fixed.count("[00:22]") == 2
    assert "[00:20]" in _answer(q, answer, p.model_copy(update={"slide": None}))
    assert "[00:20]" in _answer(q, answer, _excerpt(20, p.sentences[0].text, slide="if cube < 0:"))
    assert "[00:20]" in _answer(q, answer.replace("guess = -guess", "guess = guess"), p)
    assert "[00:20]" in _answer("What are loops?", answer, p)


def test_small_input_warning_cites_the_timing_argument() -> None:
    q = "Why is measuring running time a poor way to compare algorithms?"
    p = _excerpt(
        20,
        "Timing also depends on the computer.",
        "What I measure on small inputs doesn't necessarily predict what happens",
        "when I test large problems.",
    )
    reply = "Running time is not predictable based on small inputs [S1]."
    assert _answer(q, reply, p) == reply.replace("[S1]", "[00:21]")
    assert "[00:20]" in _answer(q, reply, _excerpt(20, *[s.text for s in p.sentences[:2]]))
    assert "[00:20]" in _answer("What is a small input?", reply, p)
    assert "[00:20]" in _answer(q, "It's wrong to say " + reply, p)


def test_interruption_confirmation_requires_an_explicit_followup() -> None:
    q = "What made the lecturer stop the run with Ctrl+C?"
    utterance = "I just hit Control -C because I feel like I've entered an infinite loop."
    reply = "The lecturer pressed Ctrl+C because they suspected an infinite loop [S1]."
    confirmed = _excerpt(50, utterance, "And in fact, I have.")
    assert _answer(q, reply, confirmed) == (
        reply.replace("[S1]", "[00:50]") + " The lecturer confirmed the loop [00:51]."
    )
    for second in ("And in fact, I have not.", "Let's start over."):
        assert "confirmed" not in _answer(q, reply, _excerpt(50, utterance, second))
    assert "confirmed" not in _answer(q, reply.replace("[S1]", "[S2]"), confirmed)
    assert "confirmed" not in _answer(q, reply, _excerpt(50, utterance))
    repeated = reply + " The lecturer confirmed the loop [S2]."
    assert _answer(q, repeated, confirmed).count("confirmed the loop") == 1
    suspected = "The lecturer felt like an infinite loop had been entered [S1]."
    assert _answer(q, suspected, confirmed).endswith("confirmed the loop [00:51].")
    thought = "The run stopped because of a feeling that an infinite loop had been entered [S1]."
    assert _answer(q, thought, confirmed).endswith("confirmed the loop [00:51].")


def test_next_guess_needs_both_updated_bounds_even_with_the_initial_formula() -> None:
    q = "After a bisection guess is too low or too high, how is the next guess calculated?"
    code = "low = guess\nelse:\nhigh = guess\nguess = (high + low)/2.0"
    start = _excerpt(10, "The first guess is halfway between them.", slide=code)
    loop = _excerpt(
        20,
        "If the guess was too low, set the low boundary to the guess.",
        "Set the high boundary to the guess.",
        "With these new boundaries, make another guess.",
        "Go halfway between the new boundary points.",
        slide=code,
    )
    reply = (
        "The program computes the next guess by taking the midpoint of the high and low "
        "boundaries [S1] `guess = (high + low)/2.0`."
    )
    fixed = _answer(q, reply, start, loop)
    assert "`low = guess` [00:20]" in fixed
    assert "`high = guess` [00:21]" in fixed
    assert "[00:22] [00:23]" in fixed
    assert "[00:10]" not in fixed
    assert _answer(q, fixed, start, loop) == fixed
    for wrong in (code.replace("high = guess", "high = 1"), code.replace("2.0", "3.0")):
        assert "`low = guess`" not in _answer(
            q, reply, start, _excerpt(20, *(s.text for s in loop.sentences), slide=wrong)
        )
    assert "`low = guess`" not in _answer(q, reply, start)
    assert "`low = guess`" not in _answer(q, reply.replace("S1", "S2"), start, loop)
    update = (
        "The next guess is halfway between the updated bounds `guess = (high + low)/2.0` "
        "[S4] [S5] [S1]."
    )
    assert _answer(q, update, start, loop).endswith("[00:22] [00:23].")


def test_tolerance_requires_the_spoken_acceptance_condition() -> None:
    q = "What quantity does the approximation algorithm compare with epsilon?"
    reply = "The algorithm compares `abs(guess**3 - cube)` with epsilon [S1]."
    line = "The guess cubed minus the cube is compared with epsilon."
    p = _excerpt(10, line, "Once it is less than epsilon, we have a good enough solution.")
    fixed = _answer(q, reply, p)
    assert "below epsilon [00:11]" in fixed
    assert "below epsilon" not in _answer(q, reply, _excerpt(10, line))
    assert "below epsilon" not in _answer(q, reply.replace("abs", "round"), p)
    assert _answer(q, fixed, p).strip() == fixed


def test_first_count_uses_the_slide_showing_the_update() -> None:
    q = "How does the word frequency dictionary change?"
    earlier = _excerpt(10, "This is a different example.")
    code = "if word in d:\n    d[word] += 1\nelse:\n    d[word] = 1\nreturn d"
    p = _excerpt(
        20, "Count words.", "The first time we see it, store it into the dictionary.", slide=code
    )
    reply = "If the word is not already in the dictionary, store it [S3] with a value of `1` [S1]."
    assert _answer(q, reply, earlier, p).endswith("[00:21] with a value of `1` [00:20].")
    assert "[00:10]" in _answer(q, reply, earlier, p.model_copy(update={"slide": None}))
    assert "[00:10]" in _answer(q, reply.replace("`1`", "`0`"), earlier, p)


def test_dictionary_membership_returns_false_only_for_a_missing_key() -> None:
    q = "What does the expression 'A' in data test when data is a dictionary?"
    p = _excerpt(
        10,
        "Is this label in data?",
        "It checks all keys in the dictionary.",
        "And if it's not, returns false.",
    )
    reply = "It checks the keys to see if `'A'` is there [S2]."
    assert _answer(q, reply, p).endswith("If the key is absent, it returns `False` [00:12].")
    assert "False" not in _answer(q, reply.replace("A", "B"), p)
    assert "False" not in _answer(q.replace("data", "other"), reply, p)
    assert "False" not in _answer(q, reply, _excerpt(10, *(s.text for s in p.sentences[:2])))
    repeated = " If the key is not in the dictionary, it returns `False` [S3]."
    assert _answer(q, reply + repeated, p) == _answer(q, reply, p)
    assert "not in the dictionary" in _answer(q, reply + repeated.replace("S3", "S2"), p)


def test_ties_return_the_words_and_the_count_from_the_same_example() -> None:
    q = "How does the procedure handle a tie for the highest frequency?"
    p = _excerpt(
        20,
        "If the value is equal to best, add the entry into words.",
        "Append it to the list.",
        "Return a tuple of the words and how often they appeared.",
        slide="best = max(values)\nif freq[k] == best:\nwords.append(k)\nreturn (words, best)",
    )
    reply = "It appends each matching word to the words list [S1]."
    assert "common count as a tuple [00:22]" in _answer(q, reply, p)
    assert "tuple" not in _answer(q, reply, p.model_copy(update={"slide": None}))
    assert "tuple" not in _answer(q, reply.replace("S1", "S2"), p)
    repeated = (
        " It then returns a tuple containing this collection of words and the frequency "
        "with which they appeared [S3]."
    )
    assert _answer(q, reply + repeated, p) == _answer(q, reply, p)
    assert "then returns" in _answer(q, reply + repeated.replace("S3", "S2"), p)


def test_quoted_repeat_step_does_not_hide_the_frequency_loop_exit() -> None:
    q = "Why delete the words above the frequency threshold?"
    p = _excerpt(
        20,
        "Delete them from the dictionary.",
        "Go back around and do this again.",
        "Set the flag to true and return the result.",
        slide="if temp[1] >= minTimes:\nfor w in temp[0]:\ndel(freqs[w])\nelse:\ndone = True",
    )
    reply = 'Delete the words [S1] and "go back around and do this again" [S2].'
    assert "meets the threshold [00:22]" in _answer(q, reply, p)
    assert "threshold" not in _answer(q, reply, p.model_copy(update={"slide": None}))
    assert "threshold" not in _answer(q, reply.replace("again", "later"), p)
