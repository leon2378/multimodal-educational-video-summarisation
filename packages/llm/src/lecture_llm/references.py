"""Turn the model's evidence labels into playable timestamps as its answer streams."""

import re
from collections.abc import AsyncIterator, Mapping

_MAX_LABEL = 128
_MAX_RUN = 8
_CONTEXT_CHARS = 32
_LABEL_CHARS = frozenset("SlideC0123456789,;- \t")
_ID = re.compile(r"[SC][0-9]+")
_FOOTNOTE = re.compile(r"\[(?:Slide )?[0-9]+\]")
_PROSE_END = re.compile(r"[\w$][ \t]+\Z")
_LITERAL_INTRO = re.compile(r"\b(?:is|are|list|array|returns?|yields?|outputs?)[ \t]+\Z", re.I)
_CODE_INTRO = re.compile(
    r"\b(?:code|examples?|expressions?|labels?|literals?|placeholders?|print|strings?|"
    r"syntax|text|tokens?|type|use|write)[ \t]+\Z",
    re.I,
)
_VALUE_INTRO = re.compile(r"\b(?:append|inputs?|values?|with|be|was|were)[ \t]+\Z", re.I)
_QUOTED_SPEECH = re.compile(r"`\[S[0-9]+\](?:[ \t]+\[S[0-9]+\])+`")


def _resolve(label: str, refs: Mapping[str, str]) -> str:
    if not label.endswith("]"):
        return label
    keys = [key.strip() for key in re.split("[,;-]", label[1:-1])]
    # A dash names its two endpoints. Never interpolate IDs or guess a partial group.
    if not all(_ID.fullmatch(key) and key in refs for key in keys):
        return label
    return " ".join(f"[{refs[key]}]" for key in keys)


def _resolve_quoted(span: str, refs: Mapping[str, str]) -> str:
    # A lone label or an unknown member is too ambiguous to reinterpret as evidence.
    if not _QUOTED_SPEECH.fullmatch(span):
        return span
    keys = _ID.findall(span)
    if len(keys) > _MAX_RUN or len(set(keys)) < 2 or not all(key in refs for key in keys):
        return span
    return " ".join(f"[{refs[key]}]" for key in keys)


class _CitationRun:
    """Hold a short sequence of space-separated references until its punctuation is known."""

    def __init__(self) -> None:
        self.labels: list[tuple[str, str]] = []
        self.gap = ""
        self.before = ""

    def after_prose(self) -> bool:
        return bool(_PROSE_END.search(self.before) and not _LITERAL_INTRO.search(self.before))

    def after_claim(self) -> bool:
        return not self.labels and self.after_prose() and not _CODE_INTRO.search(self.before)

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
                    or labels[0][1].startswith("[Slide ")
                ):
                    del labels[0]
                    labels[0] = ("", labels[0][1])
        text = "".join(space + label for space, label in labels).lstrip(" \t") + self.gap
        self.labels.clear()
        self.gap = ""
        self.before = ""
        return text

    def label(self, raw: str, refs: Mapping[str, str], *, link: bool = False) -> str:
        if link:
            return self.flush() + raw
        prefix = ""
        if self.labels and (not self.gap or len(self.labels) >= _MAX_RUN):
            prefix = self.flush()
        rendered = _resolve(raw, refs)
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
        prefix = self.flush(at_boundary=char in ".,!?;:\r\n") if self.labels else ""
        self.before = (self.before + char)[-_CONTEXT_CHARS:]
        return prefix + char


async def resolve_references(
    deltas: AsyncIterator[str], refs: Mapping[str, str]
) -> AsyncIterator[str]:
    """Resolve issued identifiers, keeping code, Markdown links and literal brackets intact."""
    run = _CitationRun()
    label = ""
    quoted = ""
    ticks = code = 0
    escaped = False
    async for delta in deltas:
        out: list[str] = []
        for char in delta:
            if label:
                if label.endswith("]"):
                    out.append(run.label(label, refs, link=char == "("))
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
                    quoted = run.text(char)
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
                if code and len(quoted) < _MAX_LABEL and char in "[]S0123456789 \t":
                    quoted += char
                    continue
                # Require a sentence boundary right after the closing tick.
                if not code and char in ".!?\r\n":
                    quoted = _resolve_quoted(quoted, refs)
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
        yield _resolve_quoted(quoted, refs)
    if label and (prefix := run.label(label, refs)):
        yield prefix
    if tail := run.flush(at_boundary=True):
        yield tail
