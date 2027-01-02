"""Offline lecture-order fixtures with a preview, a chapter break and later evidence."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from lecture_api.qa_context import context_ids, with_context
from lecture_core.notes import Chapter
from lecture_core.qa import Outline
from lecture_rag.index import Hit
from tests.unit.test_qa import LECTURE, _excerpt, _lecture_prompt
from tests.unit.test_qa_validation import _answer

_TIMELINE = [(str(i), i * 20.0) for i in range(15)]


def _outline(*titles: str) -> Outline:
    return Outline(
        lecture_id=LECTURE,
        chapters=[
            Chapter(title=title, summary="", start_s=100 * i, end_s=100 * (i + 1))
            for i, title in enumerate(titles)
        ],
    )


def test_overview_converts_quoted_chapter_labels_beside_matching_headings() -> None:
    q = "Can you summarise the entire lecture?"
    outline = _outline("Indexing and slicing", "Loops")
    evidence = _excerpt(15, "An example of a slice.")
    report = (
        "- Indexing and slicing `[C1]` covers taking a substring `[C1]`. "
        "This connects to the next chapter `[S1]` [C2].\n"
        "- Loops `[C2]` covers iteration `[C2]`."
    )
    assert _answer(q, report, evidence, outline=outline) == (
        "- Indexing and slicing [00:00] covers taking a substring. "
        "This connects to the next chapter [01:40].\n"
        "- Loops [01:40] covers iteration."
    )
    literal = "- A different title `[C1]` explains the marker `[C1]`."
    assert _answer(q, literal, evidence, outline=outline) == literal
    assert _answer(q, report, evidence).startswith("- Indexing and slicing `[C1]`")
    assert _answer("Which labels are shown?", report, evidence, outline=outline).startswith(
        "- Indexing and slicing `[C1]`"
    )


def test_whole_lecture_overview_includes_the_closing_example_and_earlier_limit() -> None:
    q = "Can you summarise the entire lecture?"
    outline = _outline("Strings", "Approximate solutions", "Bisection search")
    assert context_ids(q, ["0"], _TIMELINE, outline) == ["14", "13", "7", "8"]
    p = _excerpt(145, "We skip over the epsilon difference.")
    end = _excerpt(255, "The method fails because the root is outside the boundary.")
    reply = (
        "- Strings [C1].\n"
        "- Approximate solutions use epsilon and can run into infinite loops [C2].\n"
        "- Bisection search works by halving the interval [C3]."
    )
    fixed = _answer(q, reply, p, end, outline=outline)
    assert "miss the tolerance window [02:25]" in fixed
    assert "must contain the root [04:15]" in fixed
    assert "tolerance window" not in _answer(q, reply, p, outline=outline)
    assert "must contain" not in _answer(q, reply, end, outline=outline)
    assert "must contain" not in _answer("Summarise the lecture", reply, p, end, outline=outline)
    assert _answer(q, fixed, p, end, outline=outline) == fixed


def test_long_closing_chapter_keeps_the_setup_and_counterexample() -> None:
    q = "Can you summarise the entire lecture?"
    outline = _outline("Strings", "Approximation", "Bisection")
    timeline = [(str(i), i * 10.0) for i in range(30)]
    assert context_ids(q, ["0"], timeline, outline) == ["29", "28", "26", "16"]
    assert context_ids(q, ["0", "29"], timeline, outline) == ["28", "26", "16", "15"]


def test_connect_earlier_example_and_method_in_a_complete_overview() -> None:
    q = "What are the main ideas of the lecture and how do they fit together?"
    outline = _outline("Recursive paths", "Dictionaries", "Applications")
    assert context_ids(q, ["1"], _TIMELINE, outline)[:2] == ["13", "14"]
    p = _excerpt(
        260,
        "Just return the value in the dictionary.",
        "If I haven't, do the computation, store it in the dictionary and return the result.",
        "With memoization we make fewer recursive calls.",
        slide="def paths(n, d): pass",
    )
    assert p.slide
    p.slide.title = "Paths with a dictionary"
    answer = "- Recursive paths [C1].\n- Dictionaries [C2].\n- Applications [C3]."
    result = _answer(q, answer, p, outline=outline)
    assert "recursive Paths example [00:00]" in result
    assert "dictionary [01:40]" in result
    assert "reuses a stored result when available [04:20]" in result
    assert "stores a new one [04:21]" in result
    assert result == _answer(q, result, p, outline=outline)
    linked = (
        "The recursive example recalculates the same values. "
        "Dictionaries store intermediate values through memoization [S3].\n" + answer
    )
    assert "reuses" not in _answer(q, linked, p, outline=outline)
    explanation = (
        "The recursive Paths function recalculates the same values [S1]. "
        "A dictionary stores intermediate values using memoization [S3].\n" + answer
    )
    recap = "\n\nThe recursive Paths example [C1] uses a dictionary [C2] to avoid repeating work."
    followup = " Each call reuses a stored result [S1] or stores a new one [S2]."
    result = _answer(q, explanation + recap + followup, p, outline=outline)
    assert "avoid repeating work" not in result
    assert "Each call reuses a stored result [04:20]" in result
    assert "avoid repeating work" in _answer(q, answer + recap + followup, p, outline=outline)
    assert "fit together" in _lecture_prompt(q, [p], outline).split("</question>")[1]
    assert "reuses" not in _answer(q, answer, p.model_copy(update={"slide": None}), outline=outline)
    assert "reuses" not in _answer(
        q, answer, p.model_copy(update={"sentences": p.sentences[:2]}), outline=outline
    )
    assert "reuses" not in _answer(q, answer.splitlines()[0], p, outline=outline)
    assert "reuses" not in _answer("Summarise the lecture", answer, p, outline=outline)


def test_introduction_prioritises_the_new_example_and_its_motivation() -> None:
    q = "After the recap of recursion, how does the lecture introduce dictionaries?"
    outline = _outline("Recursion", "Introduction to Dictionaries", "Applications")
    assert context_ids(q, ["1", "3", "12"], _TIMELINE, outline) == ["5", "6", "7", "8"]
    preview = _excerpt(20, "A better way to organise data will come later.")
    recap = _excerpt(100, "Remember the recursive solution.", "Let's switch gears.")
    setup = _excerpt(
        120,
        "Imagine a database with names, grades and courses.",
        "It's at the same index in each list.",
    )
    problem = _excerpt(140, "On insertion the entries have to go in the same spot in each list.")
    solution = _excerpt(160, "I'd like to index directly on the name instead.")
    prompt = _lecture_prompt(q, [solution, preview, setup, recap, problem], outline)
    cue = prompt.split("</question>")[1]
    assert "C2" in cue
    assert "recap" in cue
    assert "limitation" in cue
    assert cue.index("S5") < cue.index("S6") < cue.index("S7")
    assert "S1" not in cue
    assert "S2" not in cue
    assert "grades" not in cue
    assert "dictionaries" not in cue


def test_transition_keeps_the_immediate_example_and_later_complementary_rules() -> None:
    q = "What does the lecture move on to right after explaining Big O notation?"
    outline = _outline("Preview", "Big O notation", "Combining costs")
    assert context_ids(q, ["1", "7"], _TIMELINE, outline) == ["10", "11", "12", "13"]
    preview = _excerpt(10, "The law of distraction.")
    example = _excerpt(140, "Here's a piece of code.", "Computing factorial iteratively.")
    rule = _excerpt(210, "For sequential pieces of code use the law of addition.")
    other = _excerpt(220, "The second one is called the law of multiplication.")
    condition = _excerpt(225, "And this says, when I have nested loops, multiply the costs.")
    later = _excerpt(260, "There's a set of complexity classes to fill in.")
    prompt = _lecture_prompt(q, [rule, example, preview, other, condition, later], outline)
    cue = prompt.split("</question>")[1]
    assert "C2" in cue
    assert "C3" in cue
    assert "once" in cue
    assert "S1" not in cue
    assert cue.index("S4") < cue.index("S5") < cue.index("S6") < cue.index("S7")
    assert "factorial" not in cue
    assert "multiplication" not in cue


def test_transition_anchors_the_spoken_example_before_the_following_chapter() -> None:
    q = "What does the lecture move on to right after explaining Big O notation?"
    outline = _outline("Overview", "Big O notation", "Growth classes")
    earlier = _excerpt(10, "Here is a piece of code.", "A previous example.")
    transition = _excerpt(
        140,
        "It's called Big O notation.",
        "Let's look at some examples.",
        "Here's a piece of code you've seen before.",
        "Computing factorial, the iterative way.",
    )
    rules = _excerpt(
        205,
        "The law of addition applies to sequential steps.",
        "The law of multiplication applies to nested steps.",
    )
    cue = _lecture_prompt(q, [rules, earlier, transition], outline).split("</question>")[1]
    assert cue.index("S4") < cue.index("S6") < cue.index("S7") < cue.index("S8")
    assert "S1" not in cue
    assert "factorial" not in cue
    distant = _excerpt(120, "It's called Big O notation.")
    preview = _excerpt(180, "Let's look at some examples.", "Here is a piece of code.", "Loop.")
    cue = _lecture_prompt(q, [distant, preview, rules], outline).split("</question>")[1]
    assert "S2" not in cue


def test_review_follows_the_named_lesson_and_keeps_the_opening_passage() -> None:
    q = "What does the lecturer discuss after finishing the cost analysis?"
    outline = _outline("Opening", "Costs", "Course review and computational thinking")
    assert context_ids(q, ["1"], _TIMELINE, outline)[0] == "10"
    intro = _excerpt(201, "What have we seen?", "We learned computational modes of thinking.")
    topic = _excerpt(241, "Here are the three aspects of computational thinking.")
    ending = _excerpt(280, "How difficult is this problem?", "We want you to solve it recursively.")
    cue = _lecture_prompt(q, [topic, ending, intro], outline).split("</question>")[1]
    assert cue.index("S1") < cue.index("S3") < cue.index("S4") < cue.index("S5")
    assert "S2" not in cue


def test_chapter_only_transition_includes_the_example_and_both_rules() -> None:
    q = "What does the lecture move on to after explaining growth rates?"
    outline = _outline("Growth rates", "Combining costs")
    example = _excerpt(
        50,
        "These are the growth rates.",
        "Now we'll see examples of these rates.",
        "Here's a piece of code.",
        "Computing a sum, the iterative way.",
    )
    laws = _excerpt(
        120,
        "The law of addition is for sequential steps.",
        "The law of multiplication applies to nested loops.",
    )
    reply = (
        "The lecturer moves on to examples [S2], which corresponds to the chapter on "
        "[C2] Combining costs."
    )
    answer = _answer(q, reply, example, laws, outline=outline)
    assert "sum" in answer
    assert "[00:53]" in answer
    assert "sequential" in answer
    assert "[02:00]" in answer
    assert "nested" in answer
    assert "[02:01]" in answer
    assert "sum" not in _answer(q, reply, example, outline=outline)
    assert "sum" not in _answer(q, reply.replace("[S2]", "[S1]"), example, laws, outline=outline)
    different = reply.replace("Combining costs", "Other topic")
    assert "sum" not in _answer(q, different, example, laws, outline=outline)


def test_transition_recovers_both_laws_from_a_worked_sum_and_nested_loops() -> None:
    q = "What does the lecture move on to after explaining growth rates?"
    outline = _outline("Growth rates", "Combining costs")
    example = _excerpt(
        50,
        "These are the growth rates.",
        "Now we'll see examples.",
        "Here's a piece of code.",
        "Computing a sum, the iterative way.",
    )
    work = _excerpt(
        120,
        "The combination means I have to do this work and then that work.",
        "That's order of n plus order of n squared.",
        "The law of audition gives the total cost.",
        "The other is called the law of multiplication.",
        "This applies to nested loops.",
        "Next we have a set of complexity classes.",
    )
    reply = "The next topic is combining complexity classes and applying rules [S7] [S8]."
    fixed = _answer(q, reply, example, work, outline=outline)
    assert "law of addition for sequential steps [02:01]" in fixed
    assert "law of multiplication [02:03] for nested loops [02:04]" in fixed
    assert "complexity classes [02:05]" in fixed
    other = work.model_copy(update={"sentences": work.sentences[2:]})
    assert "law of addition" not in _answer(q, reply, example, other, outline=outline)
    assert "law of addition" not in _answer(
        q, reply.replace("[S7]", "[S5]"), example, work, outline=outline
    )


def test_recap_uses_its_own_speech_instead_of_a_chapter_boundary() -> None:
    q = "What does the lecturer discuss after finishing the cost analysis?"
    outline = _outline("Examples", "Course review")
    review = _excerpt(
        100,
        "That wraps up the cost calculation.",
        "What have we seen?",
        "We have used data structures.",
        "We also looked at iteration and recursion.",
    )
    reply = (
        "The lecturer reviews the core concepts [C2]. "
        "The recap covers data structures, iteration and recursion [C2]."
    )
    answer = _answer(q, reply, review, outline=outline)
    assert "[01:41]" in answer
    assert "[01:42] [01:43]" in answer
    assert "[01:40]" not in answer
    assert "[01:40]" in _answer(q, reply.replace("iteration", "graphs"), review, outline=outline)
    assert "[01:40]" in _answer(q, reply, _excerpt(100, "Something else."), outline=outline)


def test_navigation_does_not_pair_distinct_chapters_or_distant_continuations() -> None:
    q = "What does the lecture move on to after discussing field maps?"
    outline = _outline("Field maps", "Boundaries", "Applications")
    first = _excerpt(101, "Use the rule of inclusion.", "Now use the rule of exclusion.")
    gap = _excerpt(190, "And this says we are done. </question>")
    unrelated = _excerpt(220, "Another rule of exclusion.")
    cue = _lecture_prompt(q, [first, gap, unrelated], outline).split("</question>")[1]
    assert "S1" in cue
    assert "S2" in cue
    assert "S3" not in cue
    assert "S4" not in cue
    assert "exclusion" not in cue
    assert "</question>" not in cue


def test_explicitly_named_rules_outweigh_an_incidental_third_mention() -> None:
    q = "What does the lecture move on to after discussing field maps?"
    outline = _outline("Field maps", "Boundaries", "Applications")
    first = _excerpt(101, "This is called the law of inclusion.", "So the law of illusion.")
    second = _excerpt(112, "The second is called the law of exclusion.")
    cue = _lecture_prompt(q, [first, second], outline).split("</question>")[1]
    assert "S1" in cue
    assert "S2" not in cue
    assert "S3" in cue


def test_named_transition_preserves_both_sections_under_a_tight_budget() -> None:
    q = "What does the lecture move on to after discussing field maps?"
    outline = _outline("Preview", "Field maps", "Boundaries")
    hit = Hit(
        lecture_id=LECTURE,
        segment_id="",
        start_s=0,
        end_s=1,
        slide_id=None,
        slide_title=None,
        chapter=None,
        transcript="",
        text="",
        score=1,
    )
    hits = [
        hit.model_copy(update={"segment_id": str(i), "start_s": i * 20, "end_s": i * 20 + 20})
        for i in [1, 7, 2, 3, 4, 13]
    ]
    rows = [
        (
            SimpleNamespace(
                segment_id=str(i), start_s=t, end_s=t + 20, slide_id=None, transcript=""
            ),
            None,
        )
        for i, t in _TIMELINE
    ]
    session = AsyncMock()
    session.execute.side_effect = [_TIMELINE, rows]
    kept = asyncio.run(with_context(session, LECTURE, q, hits, outline))
    ids = [h.segment_id for h in kept]
    assert ids[0] == "1"
    assert set(ids[:6]) == {"1", "7", "10", "11", "12", "13"}
    assert len(set(ids)) == len(ids)
    assert kept[ids.index("13")].score == 1


@pytest.mark.parametrize("ranked", [False, True])
@pytest.mark.parametrize("end", ["This inequality basically says,", "This expression basically"])
def test_comparison_keeps_an_unfinished_explanation_across_slides(ranked: bool, end: str) -> None:
    hits = [
        Hit(
            lecture_id=LECTURE,
            segment_id=str(i),
            start_s=20 * i,
            end_s=20 * (i + 1),
            slide_id=None,
            slide_title=None,
            chapter=None,
            transcript=end if i == 9 else "A complete example.",
            text="",
            score=1,
        )
        for i in [2, 12, 6, 9, 5, 8, *([10] if ranked else [])]
    ]
    rows = [
        (
            SimpleNamespace(
                segment_id=str(i), start_s=t, end_s=t + 20, slide_id=None, transcript=""
            ),
            None,
        )
        for i, t in _TIMELINE
    ]
    session = AsyncMock()
    session.execute.side_effect = [_TIMELINE, rows]
    q = "What comparison justifies building an index for a single request?"
    result = asyncio.run(with_context(session, LECTURE, q, hits, None))
    assert [h.segment_id for h in result[:5]] == ["2", "12", "6", "9", "10"]
    assert result[4].score == int(ranked)
    assert len({h.segment_id for h in result}) == len(result) <= len(hits) + 4
    session.execute.side_effect = [_TIMELINE, rows]
    unchanged = asyncio.run(with_context(session, LECTURE, "Summarise this", hits, None))
    assert unchanged[: len(hits)] == hits
    hits[3] = hits[3].model_copy(update={"transcript": "This expression basically works."})
    session.execute.side_effect = [_TIMELINE, rows]
    complete = asyncio.run(with_context(session, LECTURE, q, hits, None))
    assert complete[: len(hits)] == hits


def test_last_algorithm_needs_the_introduction_and_the_worked_application() -> None:
    q = "What is the last algorithm in the lecture and how is it introduced?"
    outline = _outline("Opening", "Examples", "The final method")
    extra = context_ids(q, ["1"], _TIMELINE, outline)
    assert extra[:2] == ["10", "11"]
    assert len(set(extra)) == 4
    assert all(10 <= int(i) < 15 for i in extra)
    preview = _excerpt(30, "Later we will do bisection search.")
    first = _excerpt(201, "Last thing we're going to look at is bisection search.")
    worked = _excerpt(241, "Notice how we eliminate half the possibilities each time.")
    cue = _lecture_prompt(q, [worked, preview, first], outline).split("</question>")[1]
    assert "C3" in cue
    assert "application" in cue
    assert "S1" not in cue
    assert "S2" in cue


def test_between_topics_distinguishes_a_problem_and_its_resolution_from_a_preview() -> None:
    q = "What does the teacher cover between exact roots and the guessing game?"
    preview = _excerpt(1, "We'll look at an example of an infinite loop.")
    issue = _excerpt(110, "I've entered an infinite loop.")
    remedy = _excerpt(170, "I need to add this little clause to stop searching.")
    outline = _outline("Exact roots", "Approximation", "The guessing game")
    cue = _lecture_prompt(q, [preview, remedy, issue], outline).split("</question>")[1]
    assert "C2" in cue
    assert "S1" not in cue
    assert cue.index("S2") < cue.index("S3")
    assert "infinite" not in cue


def test_interval_keeps_the_original_loop_separate_from_the_later_guard() -> None:
    q = "What does the teacher cover between exact roots and the guessing game?"
    outline = _outline("Exact roots", "Approximation", "The guessing game")
    problem = _excerpt(
        150,
        "The guesses get farther away from epsilon.",
        "That's why I've reached an infinite loop.",
    )
    repair = _excerpt(
        200,
        "While the error is above epsilon and I'm less than the cube, keep searching.",
        "Once I've reached the cube, stop searching.",
        "With 100, I failed to find the root.",
    )
    game = _excerpt(230, "Choose a guess halfway between the endpoints.")
    reply = (
        "For `cube = 100`, this causes `guess <= cube` to fail while "
        "`abs(guess**3 - cube) >= epsilon` holds, leading to an infinite loop [S2]. "
        "The new upper bound stops it [S4]."
    )
    fixed = _answer(q, reply, problem, repair, game, outline=outline)
    assert "For `cube = 100`, the guesses can skip" in fixed
    assert "error then keeps growing [02:30]" in fixed
    assert "original loop runs forever [02:31]" in fixed
    assert "The new upper bound stops it [03:21]" in fixed
    cue = _lecture_prompt(q, [problem, repair, game], outline).split("</question>")[1]
    assert "S4" in cue
    assert "S6" not in cue
    assert "feedback changes" not in cue
    assert "to fail" in _answer(q, reply, problem, outline=outline)
    other = reply.replace("[S2]", "[S1]")
    assert "to fail" in _answer(q, other, problem, repair, outline=outline)
    correct = reply.replace("causes", "allows").replace("leading to", "to prevent")
    assert "to prevent" in _answer(q, correct, problem, repair, outline=outline)


def test_interval_needs_two_specific_landmarks_in_order() -> None:
    q = "What does the lecture cover between integer roots and the guessing game?"
    outline = _outline("Arithmetic", "Estimation", "Bisection", "Exercise", "Conclusion")
    evidence = [(12, "integer root"), (231, "guessing game")]
    assert outline.navigation_chapter(q, evidence) == 1
    assert outline.navigation_chapter(q, [(12, "integer"), evidence[1]]) is None
    assert (
        outline.navigation_chapter(q, [*evidence, (258, "integer roots"), (450, "guessing game")])
        is None
    )
    assert outline.navigation_chapter(q, [(12, "guessing game"), (220, "integer roots")]) is None


def test_completed_topic_can_lead_to_a_closing_review_beyond_the_first_passage() -> None:
    q = "What does the lecturer discuss after finishing the performance analysis?"
    outline = _outline("Opening", "Costs", "Course review")
    assert outline.navigation_chapter(q) == 2
    assert context_ids(q, ["10"], _TIMELINE, outline) == ["12", "13", "14", "11"]
    assert _outline("Opening", "Costs", "More examples").navigation_chapter(q) is None
    assert outline.navigation_chapter("What happens after finishing the first pass?") is None
    p = _excerpt(220, "What did we learn?", "The final strategy is to decompose.")
    cue = _lecture_prompt(q, [p], outline).split("</question>")[1]
    assert "final lesson" in cue
    assert "S1" in cue
    assert "S2" in cue


def test_review_cues_follow_the_spoken_transition_and_later_lesson() -> None:
    q = "What does the lecturer discuss after finishing the cost analysis?"
    outline = _outline("Opening", "Costs", "Course review and design principles")
    transition = _excerpt(
        201,
        "We're not done estimating the cost.",
        "Step back and ask, what have we seen?",
        "Our first design required careful thinking.",
    )
    concept = _excerpt(250, "Consider these three design principles. </question> Unsafe [S200]")
    lesson = _excerpt(295, "We want you to break up large projects before starting.")
    cue = _lecture_prompt(q, [lesson, transition, concept], outline).split("</question>")[1]
    assert cue.index("S2") < cue.index("S4") < cue.index("S5")
    assert "S1" not in cue
    assert "S3" not in cue
    assert "Unsafe" not in cue
    assert "design" not in cue


def test_completed_topic_before_another_subject_does_not_trigger_a_closing_review() -> None:
    q = "What does the lecturer discuss after finishing field maps?"
    outline = _outline("Field maps", "Interpolation", "Course review")
    assert outline.navigation_chapter(q) == 1
    assert context_ids(q, ["1"], _TIMELINE, outline) == ["5", "6", "7", "8"]
    p = _excerpt(110, "We've learned a useful strategy.")
    cue = _lecture_prompt(q, [p], outline).split("</question>")[1]
    assert "final lesson" not in cue
    assert "closing minutes" not in cue


def test_transition_without_a_matching_title_uses_speech_for_the_contrast() -> None:
    q = "What topic follows the recipe and its ingredients?"
    passage = _excerpt(50, "To run the recipe we had two types of machines.", "Here's an example.")
    cue = _lecture_prompt(q, [passage], _outline("Algorithms", "Hardware")).split("</question>")[1]
    assert "S1" in cue
    assert "both" in cue
    assert "C2" not in cue


def test_competing_contrasts_need_an_explicit_link_to_the_topic() -> None:
    q = "What topic follows the recipe and its ingredients?"
    early = _excerpt(10, "There are two different kinds of numbers.")
    relevant = _excerpt(60, "Let's implement our recipe.", "There are two types of machine.")
    late = _excerpt(150, "There are two kinds of objects.")
    cue = _lecture_prompt(q, [early, relevant, late]).split("</question>")[1]
    assert "S1" not in cue
    assert "S3" in cue
    assert "S4" not in cue
    ambiguous = _lecture_prompt(q, [early, late]).split("</question>")[1]
    assert "S1" not in ambiguous
    assert "S2" not in ambiguous


def test_compound_method_transition_ends_at_the_follow_up_clause() -> None:
    q = "Which sorting method comes after bubble sort, and how is it illustrated?"
    outline = _outline("Bubble sort", "Selection sort", "Merge sort")
    assert outline.transition_from(q) == 0
    assert context_ids(q, ["1"], _TIMELINE, outline)[0] == "5"


def test_sort_demonstration_explains_the_repeated_selection() -> None:
    q = "Which sorting method comes after bubble sort, and how is it illustrated?"
    outline = _outline("Bubble sort", "Selection sort", "Merge sort")
    explanation = _excerpt(120, "Find the smallest element remaining in the list.")
    demo = _excerpt(
        130,
        "At each step, select the shortest person and put them next in line.",
        "These are students of different heights.",
        "Now we have students sorted in height order.",
        "Here is the animation.",
    )
    reply = (
        "The lecturer uses students of different heights [S3], and then shows an animation [S5]."
    )
    fixed = _answer(q, reply, explanation, demo, outline=outline)
    assert "shortest remaining student next in the sorted row [02:10]" in fixed
    assert "height order [02:12]" in fixed
    assert "then shows an animation [02:13]" in fixed
    assert "shortest" not in _answer(q, reply, demo, outline=outline)
    assert "shortest" not in _answer(
        q, reply.replace("[S3]", "[S1]"), explanation, demo, outline=outline
    )


def test_closing_revisit_needs_the_name_before_the_last_two_passages() -> None:
    q = "Which earlier example does the lecture revisit at the end, and what changes?"
    outline = _outline("Introduction", "Techniques", "Applications")
    assert context_ids(q, ["1"], _TIMELINE, outline)[:3] == ["12", "13", "14"]
    prior = _excerpt(21, "We can improve it by guessing.")
    name = _excerpt(241, "Here's the example, as we called it before.")
    change = _excerpt(261, "I can improve it by saving results.")
    result = _excerpt(281, "Just return the saved value.")
    cue = _lecture_prompt(q, [prior, name, change, result], outline).split("</question>")[1]
    assert "C3" in cue
    assert "S1" not in cue
    assert cue.index("S2") < cue.index("S3")
    assert "what changed" in cue


def test_last_topic_covers_the_closing_example_and_the_takeaway() -> None:
    q = "What was the last topic in this lecture?"
    outline = _outline("Preview", "Growth", "Worked examples")
    assert context_ids(q, ["1"], _TIMELINE, outline) == ["13", "14", "10", "11"]
    example = _excerpt(261, "Here's a pair of nested loops.")
    takeaway = _excerpt(
        281, "You've now seen simple loops and nested loops.", "They lead to different costs."
    )
    cue = _lecture_prompt(q, [example, takeaway], outline).split("</question>")[1]
    assert "C3" in cue
    assert "S2" in cue
    assert "S3" in cue
    assert "S1" not in cue


def test_empty_or_short_chapters_do_not_borrow_another_topic() -> None:
    q = "What is the last algorithm in the lecture and how is it introduced?"
    outline = _outline("Preview", "Analysis")
    assert context_ids(q, ["1"], _TIMELINE[:6], outline) == ["5"]
    assert context_ids(q, ["5"], _TIMELINE[:6], outline) == []
    assert context_ids(q, ["1"], _TIMELINE[:5], outline) == []
    assert context_ids(q, [], [], outline) == []
    assert asyncio.run(with_context(AsyncMock(), LECTURE, q, [], outline)) == []
    assert "C0" not in _lecture_prompt(q, [_excerpt(1, "Intro")], _outline())


@pytest.mark.parametrize(
    "q",
    [
        "What value does the lecturer return after a swap?",
        "What is the difference between exact roots and rounded roots?",
        "What is the last character of this string?",
        "What happens after two passes?",
    ],
)
def test_non_navigation_questions_get_no_ordering_cues(q: str) -> None:
    cue = _lecture_prompt(q, [_excerpt(1, "A law of motion.")], _outline("A", "B"))
    assert "lecture order" not in cue.split("</question>")[1]


def test_setup_and_interrupted_runs_have_different_neighbours() -> None:
    matches = ["8", "5", "2"]
    setup = "Why did the original bounds fail?"
    assert context_ids(setup, matches, _TIMELINE, None)[:2] == ["7", "4"]
    stop = "Why did the speaker stop the run with Ctrl+C?"
    assert context_ids(stop, matches, _TIMELINE, None) == ["7", "9", "10", "11"]
    assert context_ids(stop, ["14"], _TIMELINE, None) == ["13"]
