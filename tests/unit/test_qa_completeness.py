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
