"""Check string examples against the fitted code and the cited speech."""

import re
from collections.abc import Sequence

from lecture_core.notes import format_timestamp
from lecture_core.qa import Passage
from lecture_llm.qa_claims import TIME, Check, _link, _slide


def _reverse(question: str, passages: Sequence[Passage]) -> Check | None:
    """Reverse only the unique example for the requested variable and full slice."""
    query = re.search(r"\b([a-zA-Z_]\w*)\s*\[\s*:\s*:\s*-\s*1\s*\]", question)
    if not query:
        return None
    name = re.escape(query[1])
    expression = rf"\b{name}\s*\[\s*:\s*:\s*-\s*1\s*\]"
    assignment = rf"""(?m)^\s*{name}\s*=\s*(['"])([a-zA-Z]{{2,64}})\1\s*$"""
    examples: set[str] = set()
    anchors = set()
    for passage in passages:
        if not passage.slide:
            continue
        slide = f"{passage.slide.text}\n{passage.slide.code}"
        if not re.search(expression, slide):
            continue
        words = {word for _, word in re.findall(assignment, slide)}
        if not words:
            continue
        examples.update(words)
        if len(examples) > 1:
            return None
        for line in passage.sentences:
            if re.search(r"\brevers(?:e|es|ing) (?:the|this|a) string\b", line.text, re.I):
                anchors.add(f"[{format_timestamp(line.start_s)}]")
    if not examples or not anchors:
        return None
    word = examples.pop()
    result = word[::-1]
    claim = re.compile(
        rf"{expression}`?[^`\n]*?\b(?:evaluat(?:es?|ing) to|returns?|gives?|yields?) "
        r"`([a-zA-Z]{2,64})`"
    )

    def correct(text: str) -> str:
        if not (match := claim.search(text)) or not anchors.intersection(re.findall(TIME, text)):
            return text
        if sorted(match[1]) != sorted(word) or re.search(
            r"\b(?:if|would|could|slide|suppose|quoted?|transcript)\b|\?", text, re.I
        ):
            return text
        return text[: match.start(1)] + result + text[match.end(1) :]

    return correct


# Console output may appear between successive lines of the two print branches.
_ARTICLE_BRANCHES = re.compile(
    r"""(?m)^\s*if (\w+) in (\w+):\s*\n(?:[^\n]*\n)?"""
    r"""\s*print\(["']([^"'\n]+) an ["']\s*\+\s*\1\b[^\n]*\n"""
    r"""(?:[^\n]*\n)?\s*else:\s*\n(?:[^\n]*\n)?"""
    r"""\s*print\(["']\3 a ["']\s*\+\s*\1\b"""
)


def _article(question: str, passages: Sequence[Passage]) -> Check | None:
    """In a membership test, distinguish the output article from a spoken 'an a'."""
    if not re.search(r"\b(?:letter|character)\b", question, re.I) or not all(
        re.search(rf"""['"`]{word}['"`]""", question) for word in ("a", "an")
    ):
        return None
    anchors = set()
    for passage in passages:
        if not passage.slide:
            continue
        slide = f"{passage.slide.text}\n{passage.slide.code}"
        if not _ARTICLE_BRANCHES.search(slide):
            continue
        for line in passage.sentences:
            if re.search(r"\botherwise,? use (?:just )?an a\b", line.text, re.I):
                anchors.add(f"[{format_timestamp(line.start_s)}]")
    if not anchors:
        return None
    claim = re.compile(
        rf"\botherwise,? (?:it |the program )?(?:uses?|prints?) "
        rf"""(?P<output>(?P<quote>["'`])an a(?P=quote)) (?P<link>{TIME})[.!]?$""",
        re.I,
    )

    def correct(text: str) -> str:
        if not (match := claim.search(text)) or match["link"] not in anchors:
            return text
        if re.search(r"\b(?:quoted?|transcript|slide|says?|said|would|could)\b|\?", text, re.I):
            return text
        return text[: match.start("output")] + "`a`" + text[match.end("output") :]

    return correct


def printed_output_check(question: str, passages: Sequence[Passage]) -> Check | None:
    """Check a printed line against the membership test and the demonstrated input."""
    words = re.findall(r"\b[A-Z]{2,64}\b", question)
    if len(words) != 1 or not re.search(
        r"\b(?:print\w*|program|output|cheer\w*)\b", question, re.I
    ):
        return None
    word: str = words[0]
    examples = set()
    anchors = set()
    repeats = set()
    for p in passages:
        if not p.slide or not (branches := _ARTICLE_BRANCHES.search(_slide(p))):
            continue
        slide = p.slide.title + "\n" + _slide(p)
        if not re.search(rf"\b{word}\b", slide):
            continue
        name, prefix = branches[2], branches[3]
        for letters in re.findall(rf"""\b{name}\s*=\s*['"]([a-zA-Z]+)['"]""", slide):
            examples.add((prefix, letters))
            for line in p.sentences:
                if re.search(rf"\b{re.escape(prefix)} an? [a-z]\b", line.text, re.I):
                    anchors.add(_link(line))
                if re.search(r"""print\(\w+,\s*['"]!!!['"]\)""", slide) and re.search(
                    rf"\bprint\b.*\btimes\b.*\b{word}\b", line.text, re.I
                ):
                    repeats.add(_link(line))
    if len(examples) != 1 or not anchors:
        return None
    prefix, letters = examples.pop()
    output = re.compile(
        rf'(?P<start>\s*(?:[-*+] )?(?P<quote>[`"]){re.escape(prefix)} )an? '
        rf"(?P<letter>[A-Za-z])! (?P=letter)(?P=quote) (?P<at>{TIME})[.]?\s*"
    )
    repeated = re.compile(
        rf'\s*(?:[-*+] )?Printed the word "(?P<word>{word.lower()})" followed by '
        rf'`"!!!"` \w+ times (?P<at>{TIME})(?: {TIME})*\.?\s*'
    )
    description = re.compile(
        r'\(using "an" for [\w/ ]+ like (?P<an>[A-Z](?: and [A-Z])?), '
        r'and "a" for [\w ]+ like (?P<a>[A-Z](?:, [A-Z])*(?:,? and [A-Z])?)\)'
    )

    def correct(text: str) -> str:
        if (
            (group := description.search(text))
            and anchors.intersection(re.findall(TIME, text))
            and re.search(r"\bprints? the cheer lines\b", text, re.I)
            and set(re.findall(r"[A-Z]", group[0])) <= set(word)
            and not re.search(r"\b(?:not|never|would|could|might|said|says|quoted?)\b", text, re.I)
        ):
            unique = list(dict.fromkeys(word))
            with_an = ", ".join(ch for ch in unique if ch in letters)
            with_a = ", ".join(ch for ch in unique if ch not in letters)
            if with_an and with_a:
                return (
                    text[: group.start()]
                    + f"(using `an` for {with_an} and `a` for {with_a})"
                    + text[group.end() :]
                )
        if (repeat := repeated.fullmatch(text)) and repeat["at"] in repeats:
            return text[: repeat.start("word")] + word + text[repeat.end("word") :]
        match = output.fullmatch(text)
        if not match or match["letter"] not in word or match["at"] not in anchors:
            return text
        article = "an" if match["letter"] in letters else "a"
        return match["start"] + article + " " + text[match.start("letter") :]

    return correct


def _index_example(question: str, passages: Sequence[Passage]) -> Check | None:
    """Check a quoted example against its string, index and existing speech link."""
    if not re.search(r"\b(?:last|final)\b.*\bcharacters?\b", question, re.I):
        return None
    anchors = set()
    for passage in passages:
        if not passage.slide:
            continue
        slide = f"{passage.slide.text}\n{passage.slide.code}"
        literals = re.findall(r"""(?m)^\s*(\w+)\s*=\s*['"]([a-zA-Z]{2,64})['"]\s*$""", slide)
        for line in passage.sentences:
            if match := re.search(r"\bnegative (1|2)\b", line.text, re.I):
                for name, value in literals:
                    anchors.add((name, value, match[1], format_timestamp(line.start_s)))
    if not anchors:
        return None
    example = re.compile(
        rf"(?P<at>{TIME}) \(`(?P<name>\w+)\[-(?P<index>[12])\]` evaluates to "
        r"""`['"](?P<letter>[a-zA-Z])['"]` for `(?P=name) = ['"](?P<word>[a-zA-Z]+)['"]`"""
        r"(?P<extra> on `\[S\d+\]`)\)"
    )

    def correct(text: str) -> str:
        if not (claim := example.search(text)):
            return text
        index, word = claim["index"], claim["word"]
        if (claim["name"], word, index, claim["at"][1:-1]) in anchors and word[
            -int(index)
        ] == claim["letter"]:
            return text[: claim.start("extra")] + text[claim.end("extra") :]
        return text

    return correct


def _lookup_result(question: str, passages: Sequence[Passage]) -> Check | None:
    """A slide-only result needs the speech that introduced that slide."""
    if not re.search(r"\b(?:dictionary|lookup|look up)\b", question, re.I):
        return None
    examples = set()
    seen = set()
    for p in passages:
        if not p.slide or not p.sentences or p.slide.slide_id in seen:
            continue
        seen.add(p.slide.slide_id)
        for key, value in re.findall(
            r"""(?m)^\s*\w+\[['"](\w+)['"]\]\s*\n\s*→?\s*evaluates to ['"]([^'"\n]+)['"]""",
            _slide(p),
        ):
            if re.search(rf"\b{re.escape(key)}\b", question):
                # Prefer a line identifying the same key within the displayed lookup.
                line = next(
                    (s for s in p.sentences if re.search(rf"\b{re.escape(key)}\b", s.text)),
                    p.sentences[0],
                )
                examples.add((value, _link(line)))
    if len(examples) != 1:
        return None
    value, at = examples.pop()
    result = re.compile(
        rf"""(This evaluates to `['"]{re.escape(value)}['"]`)"""
        r"(?: \[(?:C\d+: Code on )?[Ss]lide \d+\])?(?=\.?$)"
    )
    return lambda text: result.sub(rf"\1 {at}", text)


def string_checks(question: str, passages: Sequence[Passage]) -> list[Check]:
    checks = (
        _reverse(question, passages),
        _article(question, passages),
        _index_example(question, passages),
        _lookup_result(question, passages),
    )
    return [check for check in checks if check]
