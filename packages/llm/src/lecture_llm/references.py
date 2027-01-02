"""Turn the model's evidence labels into playable timestamps as its answer streams."""

import re
from collections.abc import AsyncIterator, Mapping

_MAX_LABEL = 128
_MAX_RUN = 8
_CONTEXT_CHARS = 32
_LABEL_CHARS = frozenset("SlideCs0123456789,;- \t:on")
_ID = re.compile(r"[SC][0-9]+")
_FOOTNOTE = re.compile(r"\[(?:[Ss]lide )?[0-9]+\]")
_SOURCE_NOTE = re.compile(r"\[(?:(?:C\d+: Code on )?[Ss]lide |[SC])[0-9]+\]")
_REPEATED_TIME = re.compile(r"(\[\d+:\d\d(?::\d\d)?\])(?:[ \t]+\1)+")
# A final prepositional phrase is a stronger cue than a word count alone.
# "In a reasonable time [1]" looks like a footnote, "should equal [1]" does not.
_PROSE_TAIL = re.compile(r"\b(?:in|at|by|for|with) (?:an?|the) (?:[a-z-]+ ){1,3}\Z", re.I)
_LIST_CONTEXT = re.compile(
    r"\b(?:arrays?|contains?|elements?|examples?|index|inputs?|lists?|literals?|outputs?|"
    r"returns?|sets?|stores?|values?|vectors?)\b",
    re.I,
)
_PROSE_END = re.compile(r"[\w$][ \t]+\Z")
_LITERAL_INTRO = re.compile(r"\b(?:is|are|list|array|returns?|yields?|outputs?)[ \t]+\Z", re.I)
_CODE_INTRO = re.compile(
    r"\b(?:called|code|examples?|expressions?|labels?|literals?|named|placeholders?|print|strings?|"
    r"syntax|text|tokens?|type|use|write)[ \t]+\Z",
    re.I,
)
_VALUE_INTRO = re.compile(
    r"\b(?:append|contains?|equals?|inputs?|stores?|values?|with|be|was|were)[ \t]+\Z", re.I
)
_QUOTED_SPEECH = re.compile(r"`\[S[0-9]+\](?:[ \t]+\[S[0-9]+\])+`")
_QUOTED_ID = re.compile(r"`\[(S[0-9]+)\]`")
_SPEECH_WITH_SLIDE = re.compile(r"\[(S[0-9]+),\s*[Ss]lide [0-9]+\]")


def _resolve(label: str, refs: Mapping[str, str]) -> str:
    if not label.endswith("]"):
        return label
    keys = [key.strip() for key in re.split("[,;-]", label[1:-1])]
    # A dash names its two endpoints. Never interpolate IDs or guess a partial group.
    if not all(_ID.fullmatch(key) and key in refs for key in keys):
        return label
    return " ".join(f"[{refs[key]}]" for key in keys)


def _claim_terms(text: str) -> set[str]:
    return {word.removesuffix("s") for word in re.findall(r"[a-z]{4,}", text.lower())}


def _resolve_quoted(
    span: str, refs: Mapping[str, str], before: str, speech: Mapping[str, tuple[str, str]]
) -> str:
    # For a lone label, require actual words from its own line in the claim.
    # A bare identifier, placeholder or a literal in code is still ambiguous.
    if (single := _QUOTED_ID.fullmatch(span)) and single[1] in refs and single[1] in speech:
        words = _claim_terms(before)
        line, previous = speech[single[1]]
        if len(words & _claim_terms(line)) >= 2:
            return f"[{refs[single[1]]}]"
        # A marker can land one line late. Only use the preceding speech in
        # this passage when the claim ends with the same two distinctive words.
        if previous and previous in refs and previous in speech:
            tail = re.search(r"\b([a-z]{4,})\s+(?:of |per )?([a-z]{4,})\s*$", before.lower())
            if tail and len(_claim_terms(tail[0]) & _claim_terms(speech[previous][0])) == 2:
                return f"[{refs[previous]}]"
    if not _QUOTED_SPEECH.fullmatch(span):
        return span
    keys = _ID.findall(span)
    if len(keys) > _MAX_RUN or len(set(keys)) < 2 or not all(key in refs for key in keys):
        return span
    return _REPEATED_TIME.sub(r"\1", " ".join(f"[{refs[key]}]" for key in keys))


class _TildeFence:
    """Track a line-leading Markdown fence without holding its contents or info string."""

    def __init__(self) -> None:
        self.width = 0
        self.indent = self.marks = 0
        self.trailing = False

    def contains(self, char: str, *, in_backticks: bool) -> bool:
        if char in "\r\n":
            if self.width and self.marks >= self.width:
                self.width = 0
            elif not self.width and self.marks >= 3:
                self.width = self.marks
            self.indent = self.marks = 0
            self.trailing = False
        elif self.marks >= 0:
            if char == " " and not self.marks and self.indent < 3:
                self.indent += 1
            elif char == "~" and not in_backticks and not self.trailing:
                self.marks += 1
            elif self.width and self.marks >= self.width and char in " \t":
                # A closing delimiter may have only whitespace after its last tilde.
                self.trailing = True
            else:
                if not self.width and self.marks >= 3:
                    self.width = self.marks
                self.marks = -1  # No further delimiter can start on this line.
        return bool(self.width)


class _CitationRun:
    """Hold a short sequence of space-separated references until its punctuation is known."""

    def __init__(self, speech: Mapping[str, tuple[str, str]]) -> None:
        self.speech = speech
        self.labels: list[tuple[str, str]] = []
        self.gap = ""
        self.before = ""
        self.cited = False
        self.space = ""

    def take_space(self) -> str:
        space, self.space = self.space, ""
        return space

    def after_prose(self) -> bool:
        return bool(_PROSE_END.search(self.before) and not _LITERAL_INTRO.search(self.before))

    def after_claim(self) -> bool:
        return not self.labels and self.after_prose() and not _CODE_INTRO.search(self.before)

    def orphan(self, raw: str, following: str) -> bool:
        if not self.space or self.labels:
            return False
        # A cited inline condition can introduce a list of loop steps. The
        # slide label is redundant, but the list's colon must remain.
        if following == ":":
            return self.before.rstrip().endswith("`") and bool(
                re.fullmatch(r"\[[Ss]lide \d+\]", raw)
            )
        if following and following not in ".,!?;\r\n":
            return False
        if _SOURCE_NOTE.fullmatch(raw):
            return True
        # Only discard an isolated number after a likely complete prose phrase.
        return bool(
            following in ".!?\r\n"
            and _FOOTNOTE.fullmatch(raw)
            and _PROSE_TAIL.search(self.before)
            and not _LIST_CONTEXT.search(self.before)
        )

    def flush(self, *, at_boundary: bool = False) -> str:
        # A bare number before one citation could be a literal list. Require
        # two references unless a comma or explicit slide label marks the run.
        labels = self.labels
        if at_boundary and len(labels) >= 2:
            notes = [i for i, (_, label) in enumerate(labels) if _FOOTNOTE.fullmatch(label)]
            if len(notes) == 1:
                if notes[0] > 0:
                    del labels[notes[0]]
                elif (
                    len(labels) >= 3
                    or labels[1][0].startswith(", ")
                    or labels[0][1].lower().startswith("[slide ")
                ):
                    del labels[0]
                    labels[0] = ("", labels[0][1])
        # Speech and chapter IDs can resolve to the same second. Collapse
        # adjacent links within a claim only, keeping subsequent claims cited.
        rendered = "".join(space + label for space, label in labels).lstrip(" \t")
        text = _REPEATED_TIME.sub(r"\1", rendered) + self.gap
        self.labels.clear()
        self.gap = ""
        self.before = ""
        return self.take_space() + text

    def label(self, raw: str, refs: Mapping[str, str], *, following: str = "") -> str:
        if following == "(":
            return self.flush() + raw
        rendered = _resolve(raw, refs)
        if self.after_claim() and (mixed := _SPEECH_WITH_SLIDE.fullmatch(raw)) and mixed[1] in refs:
            # A slide number is never a timestamp. Discard a stray mixed label
            # if the speech it names is unrelated to the surrounding claim.
            if (
                self.space
                and mixed[1] in self.speech
                and not (_claim_terms(self.before) & _claim_terms(self.speech[mixed[1]][0]))
            ):
                self.space = ""
                return self.flush()
            rendered = f"[{refs[mixed[1]]}]"
        if self.labels and not self.gap and rendered != raw and self.labels[-1][1] == rendered:
            return ""  # Adjacent issued IDs can also share a timestamp without a space.
        prefix = ""
        if self.labels and (not self.gap or len(self.labels) >= _MAX_RUN):
            prefix = self.flush()
        # An already rendered timestamp can also be a reference from this
        # answer's evidence. Only accept times that were actually issued.
        if rendered != raw or raw[1:-1] in refs.values():
            self.cited = True
        elif self.orphan(raw, following):
            # Drop just the marker. Never reuse the preceding claim's timestamp.
            self.space = ""
            return self.flush()
        # Keep subscripts, line-start lists and likely singleton literals.
        if rendered == raw and (
            not _FOOTNOTE.fullmatch(raw)
            or (not self.labels and (not self.after_claim() or _VALUE_INTRO.search(self.before)))
        ):
            return prefix + self.flush() + raw
        self.labels.append((self.gap, rendered))
        self.gap = ""
        return prefix

    def text(self, char: str) -> str:
        if (
            char == ","
            and len(self.labels) == 1
            and not self.gap
            and _FOOTNOTE.fullmatch(self.labels[0][1])
        ):
            self.gap = char
            return ""
        if self.labels and char in " \t" and len(self.gap) < _MAX_LABEL:
            self.gap += char
            return ""
        prefix = self.flush(at_boundary=char in ".,!?;:\r\n") if self.labels else self.take_space()
        self.before = (self.before + char)[-_CONTEXT_CHARS:]
        # Hold one separator until we know whether an orphaned marker follows it.
        if (
            self.cited
            and char in " \t"
            and (
                (self.after_claim() and not _VALUE_INTRO.search(self.before))
                or self.before.endswith(("` ", ") ", "`\t", ")\t"))
            )
        ):
            self.space = char
            return prefix
        return prefix + char


async def resolve_references(
    deltas: AsyncIterator[str],
    refs: Mapping[str, str],
    *,
    speech: Mapping[str, tuple[str, str]] | None = None,
) -> AsyncIterator[str]:
    """Resolve issued identifiers, keeping code, Markdown links and literal brackets intact."""
    speech = speech or {}
    run = _CitationRun(speech)
    fence = _TildeFence()
    label = ""
    quoted = ""
    before_quote = ""
    ticks = code = 0
    escaped = False
    async for delta in deltas:
        out: list[str] = []
        for char in delta:
            if fence.contains(char, in_backticks=bool(code)):
                out.append(char)
                continue
            if label:
                if label.endswith("]"):
                    out.append(run.label(label, refs, following=char))
                elif len(label) < _MAX_LABEL and (char in _LABEL_CHARS or char == "]"):
                    label += char
                    continue
                else:
                    out.append(run.flush() + label)
                label = ""

            # Match runs of backticks, including fenced code and delimiters split over deltas.
            if escaped:
                escaped = False
                out.append(run.text(char))
                continue
            if char == "`":
                ticks += 1
                # The model sometimes puts the citations alone in inline code. Only
                # hold a short, single-tick candidate after prose, never a code fence.
                if ticks == 1 and not code and run.after_claim():
                    out.append(run.take_space())
                    before_quote = run.before
                    quoted = run.text(char)
                elif ticks == 2 and not code and quoted:
                    # A TeX-style prose quote may close with two apostrophes.
                    # Keep this candidate bounded and leave actual code alone.
                    quoted += char
                elif ticks == 1 and quoted:
                    quoted += char
                else:
                    out.append(quoted + run.text(char))
                    quoted = ""
                continue
            if ticks:
                if not code:
                    code = ticks
                elif ticks == code:
                    code = 0
                ticks = 0

            if quoted:
                if code == 2 and quoted.endswith("''"):
                    if char in " \t" and re.fullmatch(r"``[A-Za-z ]+''", quoted):
                        quoted = "“" + quoted[2:-2] + "”"
                        code = 0
                elif (
                    code == 2
                    and len(quoted) < _MAX_LABEL
                    and (char in " '" or (char.isascii() and char.isalpha()))
                ):
                    quoted += char
                    continue
                if code and len(quoted) < _MAX_LABEL and char in "[]S0123456789 \t":
                    quoted += char
                    continue
                # Require a sentence boundary right after the closing tick.
                if not code and (
                    char in ".!?\r\n" or (char in " \t," and _QUOTED_ID.fullmatch(quoted))
                ):
                    resolved = _resolve_quoted(quoted, refs, before_quote, speech)
                    run.cited |= resolved != quoted
                    quoted = resolved
                out.append(quoted)
                quoted = ""

            if not code and char == "[":
                label = char
            else:
                escaped = not code and char == "\\"
                out.append(run.text(char))
        if text := "".join(out):
            yield text
    if quoted:
        yield _resolve_quoted(quoted, refs, before_quote, speech)
    if label and (prefix := run.label(label, refs)):
        yield prefix
    if tail := run.flush(at_boundary=True):
        yield tail
