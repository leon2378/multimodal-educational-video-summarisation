"""Small, evidence-backed checks for lecture answers, after reference resolution.

Only change a recognized claim when the question and the supplied evidence agree
on the example. Never execute code from the question, slides or model.
"""

import re
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from itertools import pairwise

from lecture_core.notes import format_timestamp
from lecture_core.qa import Passage, asks_for_setup
from lecture_llm.qa_claims import LINKS as _LINKS
from lecture_llm.qa_claims import TIME as _TIME
from lecture_llm.qa_claims import Check as _Check
from lecture_llm.qa_claims import claim_checks
from lecture_llm.qa_completeness import completeness_checks
from lecture_llm.qa_focus import (
    SHELL,
    ReadingChecks,
    ShortList,
    Spelling,
    asks_for_cases,
    rebinding,
    rebinding_on_slide,
)
from lecture_llm.qa_strings import printed_output_check, string_checks

_MAX_ANSWER = 4096
_BREAK = re.compile(r"(?<=[.!?])[\t ]|\n")
_CAUTION = re.compile(
    r"""\b(?:might|may|perhaps|suppose|possibly|hypothetical|quoted?)\b|["“”\u2018]""", re.I
)
_NEGATED = re.compile(
    r"\b(?:not|never|false|incorrect|wrong|mistake|instead)\b|n['\u2019]t\b", re.I
)
_SLICE = re.compile(r"""(['"])([a-zA-Z]{1,64})\1\[(\d{1,2}):(\d{1,2}):([1-9]\d?)\]""")


def _slide_list(items: ShortList, passages: Sequence[Passage], refs: Mapping[str, str]) -> str:
    """Accept one explicit list on the same slide, matching every unambiguous item."""
    i = items.repeated
    if i is None:
        return ""
    groups = [g.strip(" .").lower() for g in items.groups]
    candidates = set()
    for p in passages:
        if not p.slide or not any(
            s.text == items.line and format_timestamp(s.start_s) == refs[items.ref]
            for s in p.sentences
        ):
            continue
        for line in p.slide.text.splitlines():
            if not re.fullmatch(r"[a-zA-Z, -]{1,280}\.?", line) or _NEGATED.search(line):
                continue
            parts = re.split(r",\s+(?:and\s+)?|\s+and\s+", line.lower().strip(" ."))
            if (
                len(parts) == len(groups) + 1
                and parts[:i] == groups[:i]
                and parts[i + 2 :] == groups[i + 1 :]
                and parts[i] == groups[i].rsplit(" ", 1)[0]
                and re.fullmatch("[a-z]+", parts[i + 1])
            ):
                candidates.add(line)
    return candidates.pop() if len(candidates) == 1 else ""


def _list_answer(
    answer: str, items: ShortList, refs: Mapping[str, str], passages: Sequence[Passage]
) -> str:
    """Replace just the misgrouped enumeration, retaining separate supported claims."""
    groups = [g.strip().rstrip(".") for g in items.groups]
    if items.repeated is None or not re.fullmatch(r"[a-zA-Z, -]{1,280}\.?", items.line):
        return answer
    source = f"[{refs[items.ref]}]"
    bullets = list(re.finditer(r"^[ \t]*(?:[-*+]|\d+[.)])[ \t]+(.+)$", answer, re.M))
    # The model can give the entire enumeration as a quotation and then
    # speculate about the wrong group. Use the same checks as a bulleted list.
    if not bullets and items.line.lower() in answer.lower():
        intro = f"[{refs[items.intro]}]"
        if (
            set(re.findall(_TIME, answer)) == {intro, source}
            and re.search(r"\b(?:groups|phrases)\b", answer, re.I)
            and re.search(r"\b(?:unclear|ambiguous|uncertain)\b", answer, re.I)
            and all(
                re.search(
                    r"\b(?:count|groups|phrases|unclear|ambiguous|uncertain|split)\b", part, re.I
                )
                for part in answer.splitlines()
                if part.strip() and items.line.lower() not in part.lower()
            )
        ):
            quoted = "\n".join(f"- {group} {source}" for group in groups)
            return _list_answer(quoted, items, refs, passages)
    if not bullets or abs(len(bullets) - len(groups)) > 1:
        return answer
    if any(answer[a.end() : b.start()].strip() for a, b in pairwise(bullets)):
        return answer
    index = items.repeated
    unclear = groups[index]
    first, last = unclear.lower().rsplit(" ", 1)
    if unclear.lower() == "read right" and index + 1 < len(groups):
        # The transcript's repeated ending is already explained in the heading.
        # Remove only the redundant count note, keeping any other commentary.
        marker = re.escape(source)
        count_note = re.compile(
            rf'\s*Note: The lecturer says ["“]{unclear}, {re.escape(groups[index + 1])}["”] '
            rf'{marker}, where ["“]{last}["”] could be a separate verb or part of the phrase, '
            rf"making the count in speech {len(groups)} rather than {len(groups) + 1} {marker}\.",
            re.I,
        )
        tail = answer[bullets[-1].end() :]
        if count_note.fullmatch(tail.strip()) and (
            len(bullets) == len(groups) or "split into" in answer[: bullets[0].start()].lower()
        ):
            answer = answer[: bullets[-1].end()]
    # Keep a tentative split offered by the model, but give its caveat once.
    # A count alone does not establish that the second word is a different verb.
    if unclear.lower() == "read right" and len(bullets) == len(groups) + 1:
        pair = bullets[index : index + 2]
        marker = re.escape(source)
        if all(
            re.fullmatch(
                rf"{word} {marker} \([^()]*\buncertain\b[^()]*\) {marker}",
                bullet[1],
                re.I,
            )
            and unclear.lower() in bullet[1].lower()
            for word, bullet in zip((first, "write"), pair, strict=True)
        ):
            separator = answer[pair[0].end() : pair[1].start(1)]
            body = f"Read {source}{separator}Write {source}"
            note = (
                f"\n\nThe transcript says “{unclear}”. "
                f"The split into “read” and “write” is uncertain {source}."
            )
            return (
                answer[: pair[0].start(1)]
                + body
                + answer[pair[1].end() : bullets[-1].end()]
                + note
                + answer[bullets[-1].end() :]
            )
    phrases = []
    for bullet in bullets:
        phrase = bullet[1].replace(source, "").strip(" .")
        if source not in bullet[1] or "\n\n" in answer[bullets[0].start() : bullet.start()]:
            return answer
        phrase = re.sub(r" *\(uncertain[^()]*\)$", "", phrase, flags=re.I)
        phrase = " ".join(phrase.strip(" `*.").lower().split())
        # The model can give the first word as a bullet and quote the entire
        # transcribed phrase in parentheses, with both links to the same line.
        if phrase.replace(" )", ")") == f'{first} ("{unclear.lower()}")':
            phrase = unclear.lower()
        phrases.append(phrase)
    # The model can also split the repeated ending into its own bullet. Fold
    # only that pair back together, preserving any other explanation.
    if len(phrases) == len(groups) + 1 and phrases[index] == first:
        split = re.fullmatch(
            rf"""["“]?{re.escape(last)}["”]?"""
            r"""(?: \((?:(?:the )?possible reading of (?:the spoken )?|uncertain split of )"""
            rf"""["“']{re.escape(unclear.lower())}["”'](?: split)?\))?""",
            phrases[index + 1],
        )
        if split:
            phrases[index : index + 2] = [unclear.lower()]
    # A repeated word can migrate to the beginning of the next item. Recover
    # the original grouping only if all the words and their order still match.
    if (
        len(phrases) == len(groups)
        and index + 1 < len(groups)
        and phrases[index] == first
        and phrases[index + 1] == f"{last} {groups[index + 1].lower()}"
    ):
        phrases[index : index + 2] = [unclear.lower(), groups[index + 1].lower()]
    if (
        unclear.lower() not in phrases
        or " ".join(phrases).replace(" and ", " ") != " ".join(groups).lower()
    ):
        return answer

    before = answer[: bullets[0].start()]
    after = answer[bullets[-1].end() :]
    # The right number of *transcribed groups* can still be introduced as
    # the full requested count. Keep a tentative interpretation, if given.
    if len(phrases) == len(groups):
        # The model can start directly with the bullets and omit a count heading.
        if before.strip() and not re.fullmatch(
            r"(?i)(?:based on the lecture, )?the "
            r"(?:lecturer (?:attributes|lists|names) the following |"
            r"(?:\w+ ){1,4}(?:operations|actions|items|primitives)\b)[^\n\[]*:\s*",
            before,
        ):
            return answer
        if slide := _slide_list(items, passages, refs):
            return f"The list on the slide reads “{slide}” {source}." + after
        body = answer[bullets[0].start() : bullets[-1].end()]
        if len(bullets) != len(phrases) or phrases[index] not in bullets[index][1].lower():
            body = "\n".join(f"- {item} {source}" for item in groups)
        explanation = "It may contain two separate actions."
        if unclear.lower() == "read right" and any(
            any(
                s.text == items.line and format_timestamp(s.start_s) == refs[items.ref]
                for s in p.sentences
            )
            and any(re.search(r"\bwrite\b", s.text, re.I) for s in p.sentences)
            for p in passages
        ):
            # Keep the quote above the tentative list so the sound-alike is visible.
            explanation = "The split into “read” and “write” is uncertain. One possible list is"
            possible = [*groups[:index], "read", "write", *groups[index + 1 :]]
            body = "\n".join(f"- {item} {source}" for item in possible)
        heading = (
            f"The lecturer gives a count of {len(groups) + 1} [{refs[items.intro]}]. "
            f"The transcript groups the words into {len(groups)} phrases. "
            f"“{unclear}” is ambiguous {source}. {explanation}\n\n"
        )
        # Retain separate findings even if they cite the same speech.
        if index + 1 < len(groups) and re.fullmatch(
            rf"\s*Note: The spoken phrasing [`“\"]?{re.escape(unclear)}, "
            rf"{re.escape(groups[index + 1])}[`”\"]? {re.escape(source)} "
            r"groups [^\n]*\b(?:split|grouping) is uncertain\.?\s*",
            after,
            re.I,
        ):
            after = ""
        if re.match(r"\s*Comparing the \w+ listed,", after, re.I):
            parts = re.split(r"(?<=[.!?])\s+", after.strip())
            if all(
                unclear.lower() in part.lower()
                and re.search(
                    r"\b(?:end with|uncertain|unclear|cannot be fully resolved)\b", part, re.I
                )
                and not set(re.findall(_TIME, part)) - {source}
                for part in parts
            ):
                after = ""
        return heading + body + after
    # Discard only a list heading and commentary on this split, never the rest of the answer.
    before = re.sub(
        r"(?im)^(?:here are (?:\w+ )?(?:actions|items|operations|primitives)\b|"
        r"the (?:\w+ )?actions are|the lecturer (?:attributes|lists|names) "
        r"the following )[^\n\[]*[.:]?\n+\Z",
        "",
        before,
    )
    after = (
        re.sub(
            r"(?i)^\s*(?:this list contains |both groups end |comparing the phrasing of |"
            r"if the phrase (?=[^\n]*\bsplit\b))[^\n]*?(?:[.!?](?=\s|$)|$)"
            r"(?: If the phrase [^\n]*?uncertain [^\n.]*\.)?",
            "",
            after,
            count=1,
        )
        if not set(re.findall(_TIME, after)) - {source}
        else after
    )
    count = f"The lecturer gives a count of {len(groups) + 1} [{refs[items.intro]}]. "
    if slide := _slide_list(items, passages, refs):
        correction = f"The list on the slide reads “{slide}” {source}."
    else:
        correction = (
            f"I can distinguish {len(groups)} groups in the transcript {source}.\n\n"
            f"“{items.line}”\n\n"
            f"The phrase “{unclear}” is unclear, so I can't verify the full list."
        )
    return before + count + correction + after


# Only simple numeric inputs with an explicit result on the slide.
_NUMBER = r"\d{1,8}(?:\.\d{1,8})?"
_PROMPT = re.compile(rf">>>\s*(type|int|float)\s*\(({_NUMBER})\)\s+(int|float|{_NUMBER})(?=\s|$)")
_CAST = re.compile(
    rf"^(int|float) *\(({_NUMBER})\) (?:converts|truncates) [^\n]{{1,60}} "
    rf"to (?:float|integer) ({_NUMBER})$",
    re.M,
)
_PAIR = re.compile(
    rf"`(?P<command>(?:type|int|float)\({_NUMBER}\))`(?P<input>{_LINKS})"
    r"(?P<join>,? (?:and the shell |which |it )?(?:outputs?|returns?|gives?|results? in|yields?) )"
    rf"`(?P<value>int|float|{_NUMBER})`(?P<output>{_LINKS})(?=[.,!?\n]|$)"
)
_DIGITS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")


@dataclass(frozen=True)
class _Example:
    value: str
    command_at: str
    value_at: str
    spoken: str
    setup: str

    def input_links(self, cluster: str) -> str:
        setup = f" [{self.setup}]" if self.setup and f"[{self.setup}]" in cluster else ""
        return f"{setup} [{self.command_at}]"


def _examples(question: str, passages: Sequence[Passage]) -> dict[str, _Example]:
    """Match a slide example to speech on that slide, including the next line for its result."""
    examples: dict[str, set[_Example]] = {}
    outputs: dict[str, set[str]] = {}
    for p in passages:
        if not p.slide:
            continue
        slide = f"{p.slide.text}\n{p.slide.code}"
        for name, arg, value in _PROMPT.findall(slide) + _CAST.findall(slide):
            if not re.search(rf"\b{name}\b", question, re.I) or not re.search(
                rf"(?<![\d.]){re.escape(arg)}(?!\d|\.\d)", question
            ):
                continue
            command = f"{name}({arg})"
            outputs.setdefault(command, set()).add(value)
            # Check the slide against the semantics of these three simple numeric forms.
            if name == "type":
                expected = "float" if "." in arg else "int"
            elif name == "int":
                expected = arg.partition(".")[0]
            else:
                expected = str(float(arg))
            if value != expected:
                continue
            operand = re.escape(arg)
            if len(arg) == 1:
                operand = rf"(?:{arg}|{_DIGITS[int(arg)]})"
            spoken = re.compile(rf"\b{name}(?: of)? {operand}(?!\w|\.\d)", re.I)
            result = re.compile(
                rf"\b{re.escape(value)}(?!\w|\.\d)" if value != "int" else r"\b(?:int|integer)\b",
                re.I,
            )
            for i, sentence in enumerate(p.sentences):
                if not (match := spoken.search(sentence.text)):
                    continue
                setup = ""
                if i and re.search(r"\bparentheses\b", p.sentences[i - 1].text, re.I):
                    setup = format_timestamp(p.sentences[i - 1].start_s)
                for line in p.sentences[i : i + 2]:
                    if (
                        line.start_s - sentence.start_s > 12
                        or _NEGATED.search(line.text)
                        or _CAUTION.search(line.text)
                        or re.search(r"\b(?:cannot|could)\b", line.text, re.I)
                    ):
                        break
                    tail = line.text[match.end() :] if line is sentence else line.text
                    if name == "type":
                        possible = {
                            "int" if v == "integer" else v
                            for v in re.findall(r"\b(?:integer|int|float)\b", tail.lower())
                        }
                        outputs[command].update(possible)
                    if result.search(re.sub(r"(\d) \.(\d)", r"\1.\2", tail)):
                        examples.setdefault(command, set()).add(
                            _Example(
                                value,
                                format_timestamp(sentence.start_s),
                                format_timestamp(line.start_s),
                                match[0].lower(),
                                setup,
                            )
                        )
                        break
    return {
        cmd: next(iter(options))
        for cmd, options in examples.items()
        if len(options) == 1 and len(outputs[cmd]) == 1
    }


def _shell_answer(answer: str, examples: dict[str, _Example]) -> str:
    def replace(match: re.Match[str]) -> str:
        example = examples.get(match["command"])
        if example is None:
            return match[0]
        setup = example.input_links(match["input"])
        return f"`{match['command']}`{setup}{match['join']}`{example.value}` [{example.value_at}]"

    for command, example in examples.items():
        prose = re.compile(
            rf"\b(write|type|enter|use|command (?:used )?is) "
            rf"`(?:{re.escape(example.spoken)}|{re.escape(command)})`"
            rf"(?: in the parentheses of the \w+ command)?({_LINKS})(?=\.|$)",
            re.I,
        )
        match = prose.search(answer)
        if not match and f"`{example.value}`" not in answer:
            passive = re.search(rf"`{re.escape(command)}` is used({_LINKS})(?=\.|$)", answer, re.I)
            if passive and f"[{example.command_at}]" in passive[1]:
                answer = (
                    answer[: passive.start()] + f"`{command}` returns `{example.value}` "
                    f"[{example.value_at}]" + answer[passive.end() :]
                )
        if match and f"[{example.command_at}]" in match[2] and f"`{example.value}`" not in answer:
            setup = example.input_links(match[2]) if example.command_at != example.value_at else ""
            correction = (
                f"{match[1]} `{command}`{setup}, "
                f"which returns `{example.value}` [{example.value_at}]"
            )
            answer = answer[: match.start()] + correction + answer[match.end() :]
    return _PAIR.sub(replace, answer)


def _literal_check(
    spelling: Spelling, question: str, passages: Sequence[Passage], refs: Mapping[str, str]
) -> _Check | None:
    """Only replace a spoken variant in a result claim citing that very speech."""
    at = refs[spelling.ref]
    word = spelling.value
    # Confirm the spelling independently for a prefix plus a suffix of the input.
    if not (expression := rebinding(question)):
        return None
    _, prefix, start, original = expression
    suffix = original[int(start) :]
    if prefix + suffix != word:
        return None
    spelled = ", ".join(suffix)
    suffix_times = set()
    assignments = set()
    immutable = set()
    variants: dict[str, set[str]] = {}
    if spelling.binding_ref:
        suffix_times.add(refs[spelling.suffix_ref])
        variants[spelling.variant] = {refs[spelling.binding_ref]}
    if spelling.immutable_ref:
        immutable.add(refs[spelling.immutable_ref])
    for p in passages:
        if not p.slide or spelling.binding_ref:
            continue
        slide = f"{p.slide.text}\n{p.slide.code}"
        literals = re.findall(r"""['"](\w+)['"]""", slide)
        if word not in literals and not rebinding_on_slide(question, slide, word):
            continue
        for s in p.sentences:
            if original in literals:
                if re.search(r"\b(?:set|equal) to\b", s.text, re.I) and ", ".join(word) in s.text:
                    assignments.add(format_timestamp(s.start_s))
                if re.search(rf"\bposition {start}\b.*\b{spelled}\b", s.text):
                    suffix_times.add(format_timestamp(s.start_s))
                if re.fullmatch(r"Strings are immutable[.!]?", s.text, re.I):
                    immutable.add(format_timestamp(s.start_s))
            variant = re.search(r"\b([a-zA-Z]+)[.!]?$", s.text)
            if variant and variant[1] not in literals and variant[1].startswith(word):
                variants.setdefault(variant[1], set()).add(format_timestamp(s.start_s))
    if len(variants) != 1:
        return None
    wrong, times = next(iter(variants.items()))
    if len(times) != 1:
        return None
    spoken_at = times.pop()
    claim = re.compile(
        rf"(new (?:string )?object,?|result is|becomes|bound to) "
        rf"(?:`(?:{wrong}|{word}|\"{word}\"|'{word}')`|"
        rf"\(`{word}`\s*/\s*`?{wrong}`?\))(?P<period>\.?)({_LINKS})"
    )

    def replace(match: re.Match[str]) -> str:
        if f"[{spoken_at}]" not in match[3]:
            return match[0]
        # A direct assignment earlier in the demo may spell the same literal.
        # Anchor this expression to the spelling and the actual rebinding.
        retained = [
            link
            for link in re.findall(_TIME, match[3])
            if link[1:-1] not in assignments or link[1:-1] == spoken_at
        ]
        links = " ".join(dict.fromkeys([f"[{at}]", *retained]))
        fixed = f"{match[1]} `{word}` {links}"
        if (
            len(suffix_times) == len(immutable) == 1
            and suffix
            and suffix != word
            and (match.string[match.end() :].strip() or match["period"]) == "."
            and not re.search(rf"\b{suffix}\b|immutable|unchanged", match.string)
        ):
            fixed += (
                f". The slice supplies `{suffix}` [{next(iter(suffix_times))}]. "
                f"Strings are immutable, so the original `{original}` stays unchanged "
                f"[{next(iter(immutable))}]"
            )
        return fixed + match["period"]

    return lambda answer: claim.sub(replace, answer)


def _slice_check(question: str, passages: Sequence[Passage]) -> _Check | None:
    m = _SLICE.search(question)
    if not m or question.count("[") != 1:
        return None
    start, stop, step = map(int, m.group(3, 4, 5))
    indices = list(range(start, min(stop, len(m[2])), step))
    if not 2 <= len(indices) <= 8:
        return None
    offsets = ", ".join(map(str, indices[:-1])) + f" and {indices[-1]}"
    rule = re.compile(rf"\(stopping before index {stop} (?:minus|-) 1\)({_LINKS})")
    expression = f"[{start}:{stop}:{step}]"
    anchors = set()
    for p in passages:
        if not p.slide:
            continue
        slide = f"{p.slide.text}\n{p.slide.code}"
        if expression not in slide or m[2] not in slide:
            continue
        for s in p.sentences:
            if re.search(rf"\b{start}, {stop}, {step}\b", s.text):
                anchors.add(format_timestamp(s.start_s))
    if len(anchors) != 1:
        return None
    at = anchors.pop()

    def correct(answer: str) -> str:
        match = rule.search(answer)
        if not match or answer[: match.start()].count("`") % 2:
            return answer
        if re.search(r"\[[\d-]*:[\d:-]*:[\d-]*\]", answer.replace(expression, "")):
            return answer
        extra = "" if f"[{at}]" in match[1] else f" [{at}]"
        return rule.sub(rf"(indices {offsets}, excluding {stop}){extra}\1", answer, count=1)

    return correct


def _membership_check(question: str, passages: Sequence[Passage]) -> _Check | None:
    """Keep the quotation intact and use the membership test's own citation."""
    if not re.search(r"\bintersection\b.*\bquadratic\b", question, re.I):
        return None
    examples = set()
    for p in passages:
        if not p.slide:
            continue
        code = p.slide.text + "\n" + p.slide.code
        for expression in re.findall(r"(?m)^\s*if (not\(\w+ in \w+\)):", code):
            for a, b in pairwise(p.sentences):
                if (
                    b.start_s - a.start_s <= 10
                    and re.search(r"\bchecking\b.*\belement in a list\b", a.text, re.I)
                    and re.search(r"\bup to the length of the list\b", b.text, re.I)
                ):
                    examples.add((expression, format_timestamp(a.start_s)))
    if len(examples) != 1:
        return None
    expression, at = examples.pop()
    claim = re.compile(rf"(`{re.escape(expression)}`) {_TIME}, `in` \[{at}\]")
    return lambda text: claim.sub(rf"\1 [{at}]", text)


def _infix_check(question: str, passages: Sequence[Passage]) -> _Check | None:
    """Check a claimed syntax pattern against the worked expressions on its slide."""
    if not re.search(r"\bsyntax\b", question, re.I) or not re.search(
        r"\bstatic semantics\b", question, re.I
    ):
        return None
    sources = set()
    for p in passages:
        if not p.slide:
            continue
        slide = f"{p.slide.text}\n{p.slide.code}"
        if not (
            re.search(r"\d+(?:\.\d+)?\s*[+*/-]\s*\d+.*\bsyntactically valid\b", slide, re.I)
            and re.search(r"""\d+\s*\+\s*['"]\w+['"].*\bstatic semantic error\b""", slide, re.I)
        ):
            continue
        for s in p.sentences:
            if re.search(r"\boperator, operand, operator\b", s.text, re.I):
                sources.add(f"[{format_timestamp(s.start_s)}]")
    if not sources:
        return None

    def correct(text: str) -> str:
        # A quotation can legitimately preserve the words in the transcript.
        match = re.search(
            r"\bfollows (?:the |an? )(?:`?operator(?:, |-)operand(?:, |-)operator`? "
            r"(?:pattern|structure)|"
            r"(?:correct )?syntactic form of operator, operand, operator) "
            r"(?:\(with the lecturer noting `operator, operand, operator` is okay\) )?"
            rf"(?P<links>{_TIME}(?:,? +{_TIME})*)",
            text,
            re.I,
        )
        if not match or set(re.findall(_TIME, match["links"])) - sources:
            return text
        # Quotes inside the arithmetic expression delimit a string literal.
        before = re.sub(r"""`\d+\s*\+\s*['"]\w+['"]`""", "", text[: match.start()])
        if _NEGATED.search(before):
            return text
        if re.search(
            r"""["“”]|\b(?:quot\w*|transcript|says?|said|if|would|could)\b""",
            before,
            re.I,
        ):
            return text
        return (
            text[: match.start()]
            + "places the operator between two operands "
            + text[match.start("links") :]
        )

    return correct


async def validate_answer(
    stream: AsyncIterator[str],
    question: str,
    passages: Sequence[Passage],
    refs: Mapping[str, str],
    checks: ReadingChecks,
) -> AsyncIterator[str]:
    """Stream supported claims as they finish. Only an ambiguous list needs the full reply."""
    validators = claim_checks(question, passages, refs)
    strings = string_checks(question, passages)
    printed = printed_output_check(question, passages)
    validators.extend(strings)
    validators.extend(completeness_checks(question, passages))
    validators.extend(checks.navigation)
    infix = _infix_check(question, passages)
    membership = _membership_check(question, passages)
    check: _Check | None = None
    whole = False
    if (items := checks.short_list) and items.repeated is not None:
        if not re.search(
            r"\band (?:how|what|when|where|which|why|explain|describe)\b", question, re.I
        ):
            whole = True
            check = partial(_list_answer, items=items, refs=refs, passages=passages)
    elif checks.spelling:
        check = _literal_check(checks.spelling, question, passages, refs)
    elif SHELL.search(question) and (examples := _examples(question, passages)):
        check = partial(_shell_answer, examples=examples)
    elif "[" in question:
        check = _slice_check(question, passages)

    if check:
        validators.append(check)
    if not validators and not infix and not membership and not printed:
        async for delta in stream:
            yield delta
        return

    sorted_search = re.search(r"\bsorted list\b", question, re.I) and re.search(
        r"\blinear search\b", question, re.I
    )
    search_cases = asks_for_cases(question) and re.search(r"\blist\b", question, re.I)
    shuffle = re.search(r"\brandom\w*\b.*\bsort\b", question, re.I)
    adjacent = re.search(r"\bbubble sort\b.*\badjacent\b", question, re.I)
    bounds = asks_for_setup(question) and re.search(r"\bcube root\b", question, re.I)
    helper = re.search(r"\bbisection helper\b", question, re.I)
    frequencies = re.search(r"\bword frequenc\w*\b.*\bdictionary\b", question, re.I)
    threshold = re.search(r"\b(?:delete|remove)\w*\b.*\b(?:frequency|threshold)\b", question, re.I)
    key_test = re.search(r"\b(?:test|check)\w*\b.*\bdictionary\b", question, re.I)
    feedback = re.search(r"\bcube root\b.*\bfeedback\b", question, re.I)
    timing = re.search(r"\bmeasur\w*\b.*\bcompare algorithms\b", question, re.I)

    added: list[str] = []

    def validate(part: str) -> str:
        # A streamed completion can precede the model's own identical follow-up.
        if added and part.removesuffix(".") == added[0]:
            added.pop(0)
            return ""
        added.clear()
        if infix and "](" not in part:
            part = infix(part)
        if membership and "](" not in part:
            part = membership(part)
        # Only a complete, verified console output line may contain quotation
        # marks here. Other quoted text still goes through the normal guard.
        if printed and (fixed := printed(part)) != part:
            return fixed
        # A missing target is an input to the search, not a negation of the claim.
        claim = (
            re.sub(
                r"\b(?:element|target|item) is not (?:there|present|in the list)\b",
                "target is absent",
                part,
                flags=re.I,
            )
            if sorted_search or search_cases
            else part
        )
        # A loop guard in inline code is a condition, not a denial of the claim.
        if shuffle:
            claim = re.sub(r"`while not \w+\(\w+\)`", "", claim)
        if adjacent:
            claim = re.sub(r"\bwrong order\b", "out of order", claim, flags=re.I)
            claim = re.sub(r"\bsets? the flag to false\b", "clears the flag", claim, flags=re.I)
        if bounds:
            claim = re.sub(r"\bnever (?:reach|find)\b", "miss", claim, flags=re.I)
        if helper:
            claim = re.sub(r"\b(?:not greater than|nothing left to search|False)\b", "", claim)
        if frequencies:
            claim = re.sub(r"\bnot already in the dictionary\b", "new to the dictionary", claim)
        if whole and items:
            # The model's uncertainty about a transcribed list is expected.
            claim = re.sub(
                r"\bcan['\u2019]t verify the full list\b", "uncertain list", claim, flags=re.I
            )
        if feedback:
            claim = claim.replace("not a perfect cube", "a non-cube")
            claim = claim.replace("instead of silently failing", "with feedback")
            claim = claim.replace("never prints anything", "stays silent")
        if timing:
            claim = re.sub(r"\bnot predictable\b", "unpredictable", claim, flags=re.I)
        guarded = re.sub(r'`"[\w]+"`', "", part)
        if feedback:
            guarded = guarded.replace("“is not a perfect cube”", "a non-cube")
        if threshold:
            # A short quotation describing the next pass can precede the exit.
            guarded = re.sub(r'["“]go back around and do this again["”]', "repeat", guarded)
            claim = re.sub(r"`done` is false\b", "the loop continues", claim, flags=re.I)
        if key_test:
            guarded = re.sub(r"`['\"]\w+['\"]`", "", guarded)
            claim = re.sub(r"\bkey is not in the dictionary\b", "key is absent", claim, flags=re.I)
            claim = re.sub(r"returns `False`", "returns a Boolean", claim)
        if strings:
            guarded = re.sub(r'`\w+\s*=\s*"[a-zA-Z]+"`', "", guarded)
        if strings and '"an a"' in guarded:
            # Treat just the two quoted article outputs as literals in this comparison.
            guarded = re.sub(r'"an(?: a)?"', "", guarded)
        if (
            "](" in part
            or _NEGATED.search(claim)
            or (not whole and _CAUTION.search(guarded))
            or (whole and not re.search(_TIME, part))
        ):
            return part
        for validator in validators:
            before = part
            part = validator(part)
            if part != before and ". " in part:
                added.extend(part.removesuffix(".").split(". ")[1:])
        return part

    pending = ""
    separator = ""
    bypass = False
    async for delta in stream:
        if bypass:
            yield delta
            continue
        start = len(pending)
        pending += delta
        offset = 0
        if not whole:
            for boundary in _BREAK.finditer(pending, start):
                part = pending[offset : boundary.start()]
                if boundary[0] != "\n" and re.fullmatch(r"[ \t]*\d{1,2}\.", part):
                    continue  # Keep a numbered item with its content and citation.
                if boundary[0] != "\n" and part.count("`") % 2 and "``" not in part:
                    continue  # Punctuation inside an inline example is not a sentence break.
                if (
                    printed
                    and boundary[0] != "\n"
                    and re.fullmatch(r'\s*[-*+] "[^"\n]{1,80}!', part)
                ):
                    continue  # The exclamation mark is inside a printed literal.
                if (
                    checks.spelling
                    and boundary[0] != "\n"
                    and part.endswith(f"`{checks.spelling.value}`.")
                ):
                    # A citation can follow the period after the result literal.
                    # Keep the short claim together until the next boundary.
                    continue
                if len(part) > _MAX_ANSWER or _protected(part):
                    bypass = True
                    break
                fixed = validate(part)
                if fixed or not part:
                    # A validator can supply the next sentence before the
                    # model does. Hold its separator until we know whether
                    # the next boundary is a space or a new list item.
                    if added and boundary[0] != "\n":
                        yield separator + fixed
                        separator = boundary[0]
                    else:
                        yield separator + fixed + boundary[0]
                        separator = ""
                elif separator:
                    separator = boundary[0]
                offset = boundary.end()
            pending = pending[offset:]
        if bypass or len(pending) > _MAX_ANSWER:
            # Never resume inside a code block or an overlong claim.
            bypass = True
            yield separator + pending
            separator = ""
            pending = ""
    if pending:
        if _protected(pending):
            yield separator + pending
        elif fixed := validate(pending):
            yield separator + fixed
    elif separator:
        yield separator


def _protected(text: str) -> bool:
    return "``" in text or "~~~" in text or text.count("`") % 2 != 0
