"""Validate cited results against simple string operations without running slide code."""

from tests.unit.test_qa import _excerpt
from tests.unit.test_qa_validation import _answer

_SLICE = "How does changing word[::] to word[::-1] affect the result?"
_REVERSE = _excerpt(
    20,
    "It evaluates to the string itself.",
    "It reverses the string automatically.",
    "This is the equivalent form.",
    slide='word = "samples"\nword[::]\nword [::-1] → evaluates to "selmpas"',
)


def test_lookup_result_uses_the_displayed_example_and_its_speech() -> None:
    q = "How do I look up John's grade in the dictionary?"
    p = _excerpt(
        20,
        "Here is how we look it up.",
        "These are the keys.",
        slide="grades['John']\n→ evaluates to 'A+'",
    )
    answer = "`grades['John']` [S2]. This evaluates to `'A+'` [C4: Code on slide 4]."
    assert _answer(q, answer, p) == "`grades['John']` [00:21]. This evaluates to `'A+'` [00:20]."
    assert "[00:20]" not in _answer(q, answer, p.model_copy(update={"slide": None}))
    assert "[00:20]" not in _answer(q.replace("John", "Alex"), answer, p)
    assert "[00:20]" not in _answer(q, answer.replace("A+", "B"), p)


def test_reversal_corrects_a_transposition_and_preserves_the_other_slice() -> None:
    reply = (
        "`word[::]` gives `samples` [S1]. "
        "In contrast, `word[::-1]` reverses the string to evaluate to `selmpas` "
        "and is equivalent to `word[-1:-(len(word)+1):-1]` [S2] [S3]."
    )
    expected = (
        "`word[::]` gives `samples` [00:20]. "
        "In contrast, `word[::-1]` reverses the string to evaluate to `selpmas` "
        "and is equivalent to `word[-1:-(len(word)+1):-1]` [00:21] [00:22]."
    )
    assert _answer(_SLICE, reply, _REVERSE) == expected
    assert _answer(_SLICE, reply.replace("selmpas", "selpmas"), _REVERSE) == expected


def test_reversal_needs_the_unique_input_and_cited_operation() -> None:
    reply = "`word[::-1]` gives `selmpas` [S2]."
    other = _excerpt(50, "It reverses a string.", slide='word = "second"\nword[::-1]')
    assert "`selmpas`" in _answer(_SLICE, reply, _REVERSE, other)
    assert "`selmpas`" in _answer(_SLICE, reply.replace("S2", "S1"), _REVERSE)
    assert "`selmpas`" in _answer(_SLICE, reply.replace("word", "text"), _REVERSE)
    assert "`selmpas`" in _answer(_SLICE, "The slide says " + reply, _REVERSE)
    assert "`selmpas`" in _answer(_SLICE, reply, _REVERSE.model_copy(update={"slide": None}))
    assert "`selmpas`" in _answer("Explain word[::].", reply, _REVERSE)


def test_rebinding_removes_an_alternative_spoken_spelling() -> None:
    question = "What happens when text = 's' + text[1:] starting with 'bail'?"
    slide = 'text = "bail"\ntext = \'s\' + text[1:len(text)]\n"sail"'
    p = _excerpt(
        40,
        "This makes s, a, i, l.",
        "The result is a new object, sails.",
        slide=slide,
    )
    reply = "It binds to the new object (`sail` / sails) [S2]."
    assert _answer(question, reply, p) == "It binds to the new object `sail` [00:40] [00:41]."
    assert "/ sails" in _answer(question, reply.replace("S2", "S1"), p)
    assert "/ sails" in _answer(question, reply, p.model_copy(update={"slide": None}))
    unspelled = _excerpt(40, "No spelling.", "Sails.", slide=slide)
    assert "/ sails" in _answer(question, reply, unspelled)


def test_rebinding_can_use_the_assignment_when_the_slide_omits_the_result() -> None:
    question = "What happens to the binding of s when evaluating s = 'y' + s[1:] from 'hello'?"
    slide = "s = \"hello\"\ns = 'y'+s[1:len(s)]"
    spoken = (
        "Start at position 1, which is e, l, l, o.",
        "So this makes y, e, l, l, o.",
        "Break the bond with the original object.",
        "Bind my string variable s to the new object, yellow.",
        "Strings are immutable.",
    )
    reply = (
        "Python breaks the bond with the original object `hello` and binds "
        "the string variable `s` to the new object `yellow` [S3] [S4]."
    )
    p = _excerpt(40, *spoken, slide=slide)
    fixed = _answer(question, reply, p)
    assert "`yello` [00:41] [00:42] [00:43]" in fixed
    assert "`ello` [00:40]" in fixed
    assert "original `hello` stays unchanged [00:44]" in fixed
    for other in (slide.replace("[1:", "[2:"), slide.replace("s =", "t ="), 's = "hello"'):
        assert "`yellow`" in _answer(question, reply, _excerpt(40, *spoken, slide=other))
    assert "`yellow`" in _answer(question, reply.replace("S4", "S2"), p)
    assert "`yellow`" in _answer(question, reply.replace("binds", "never binds"), p)


def test_spoken_slice_and_binding_can_confirm_the_result_across_slides() -> None:
    q = "What happens to text when text = 's' + text[1:] starting with 'bail'?"
    earlier = _excerpt(30, "Start from position 1, which is a, i, l.", "This makes s, a, i, l.")
    later = _excerpt(
        34, "Bind my string variable text to the new object, sails.", "Strings are immutable."
    )
    reply = "The variable binds to the new object `sails` [S3]."
    fixed = _answer(q, reply, earlier, later)
    assert "`sail` [00:31] [00:34]" in fixed
    assert "`ail` [00:30]" in fixed
    assert "original `bail` stays unchanged [00:35]" in fixed
    assert _answer(q, fixed, earlier, later) == fixed
    assert "`sails`" in _answer(q, reply.replace("S3", "S2"), earlier, later)
    assert "`sails`" in _answer(q.replace("text =", "other ="), reply, earlier, later)
    assert "`sails`" in _answer(q, reply, earlier, _excerpt(80, later.sentences[0].text))
    assert "`sails`" in _answer(
        q, reply, earlier, _excerpt(34, later.sentences[0].text, slide='text = "sails"')
    )
    assert "`sails`" in _answer(
        q, reply, earlier, _excerpt(34, "I might " + later.sentences[0].text)
    )


_QUESTION = "How does the program choose 'a' or 'an' before each letter?"
_ARTICLE = _excerpt(
    12,
    "Use an before the letter.",
    "And otherwise, use just an a.",
    slide=(
        'if ch in letters:\nGive me an R!\nprint("Give me an " + ch)\n'
        'Give me a B!\nelse:\nGive me an S!\nprint("Give me a " + ch)'
    ),
)
_REPLY = 'If ch is in `letters`, it prints "an" [S1], and otherwise it uses "an a" [S2].'


def test_recover_an_article_from_code_even_with_console_output_between_lines() -> None:
    assert _answer(_QUESTION, _REPLY, _ARTICLE) == (
        'If ch is in `letters`, it prints "an" [00:12], and otherwise it uses `a` [00:13].'
    )


def test_printed_articles_follow_the_letter_set_across_inline_exclamation_marks() -> None:
    q = "What does the program print for BARS?"
    slide = (
        'letters = "ARS"\nEnter a word: BARS\nif ch in letters:\n'
        'print("Give me an " + ch + "! " + ch)\nelse:\nprint("Give me a " + ch + "! " + ch)'
    )
    p = _excerpt(12, "Give me a B, B, give me an A, A.", "Other lines.", slide=slide)
    reply = "- `Give me a B! B` [S1]\n- `Give me a S! S` [S1]\n- `Give me an B! B` [S1]"
    assert _answer(q, reply, p) == (
        "- `Give me a B! B` [00:12]\n- `Give me an S! S` [00:12]\n- `Give me a B! B` [00:12]"
    )
    assert "a S!" in _answer(q, reply.replace("S1", "S2"), p)
    assert "a S!" in _answer(q, reply, _excerpt(12, "Give me a B, B."))
    assert "a S!" in _answer(q.replace("BARS", "CARS"), reply, p)
    other = _excerpt(40, "Give me a B, B.", slide=slide.replace("ARS", "AS", 1))
    assert "a S!" in _answer(q, reply, p, other)
    prose = (
        '* Prints the cheer lines (using "an" for vowels like A, '
        'and "a" for consonants like B, R, and S) [S1].'
    )
    assert "using `an` for A, R, S and `a` for B" in _answer(q, prose, p)
    assert "consonants" in _answer(q, prose.replace("S1", "S2"), p)


def test_quoted_console_output_needs_both_the_print_code_and_the_cited_run() -> None:
    q = "What does the cheerleader program print for BARS?"
    code = (
        'letters = "ARS"\nEnter a word: BARS\nif ch in letters:\n'
        'print("Give me an " + ch + "! " + ch)\nelse:\nprint("Give me a " + ch + "! " + ch)\n'
        'print(word, "!!!")'
    )
    lines = ("Give me a B, B, give me an A, A.", "It will print it six times for bars.")
    p = _excerpt(12, *lines, slide=code)
    reply = '- "Give me a S! S" [S1]\n- Printed the word "bars" followed by `"!!!"` six times [S2].'
    fixed = _answer(q, reply, p)
    assert fixed == (
        '- "Give me an S! S" [00:12]\n'
        '- Printed the word "BARS" followed by `"!!!"` six times [00:13].'
    )
    assert _answer(q, fixed, p) == fixed
    assert '"Give me a S! S"' in _answer(q, reply.replace("S1", "S2"), p)
    assert '"bars"' in _answer(q, reply.replace("S2", "S1"), p)
    assert '"bars"' in _answer(q, reply, _excerpt(12, *lines, slide=code.split("print(word")[0]))
    assert '"Give me a S! S"' in _answer(q, "The lecturer says " + reply, p)
    assert '"Give me a S! S"' in _answer(q, reply.replace("- ", "- Never print ", 1), p)
    assert '"Give me a S! S"' in _answer("What did the lecturer say about BARS?", reply, p)


def test_keep_quotations_and_other_code_examples_intact() -> None:
    other = _excerpt(12, "First.", "Otherwise use just an a.", slide='print("Give me an " + ch)')
    assert '"an a"' in _answer(_QUESTION, _REPLY, other)
    assert '"an a"' in _answer(_QUESTION, _REPLY.replace("S2", "S1"), _ARTICLE)
    assert '"an a"' in _answer("What did she say?", _REPLY, _ARTICLE)
    assert '"an a"' in _answer(_QUESTION, "The transcript says " + _REPLY, _ARTICLE)
    assert '"an a"' in _answer(_QUESTION, '"Another example" ' + _REPLY, _ARTICLE)


def test_index_example_keeps_the_actual_link_and_removes_a_stray_quoted_id() -> None:
    q = "How do I access the last two characters?"
    passage = _excerpt(20, "The last character is at negative 1.", slide='word = "abc"')
    raw = '- Use -1 [S1] (`word[-1]` evaluates to `"c"` for `word = "abc"` on `[S2]`).'
    expected = '- Use -1 [00:20] (`word[-1]` evaluates to `"c"` for `word = "abc"`).'
    assert _answer(q, raw, passage) == expected
    assert "`[S2]`" in _answer(q, raw.replace('"c"', '"a"'), passage)
    assert "`[S2]`" in _answer(q, raw, passage.model_copy(update={"slide": None}))
    assert "`[S2]`" in _answer(q, raw.replace("[-1]", "[-2]"), passage)
    assert "`[S2]`" in _answer("What is the label?", raw, passage)
