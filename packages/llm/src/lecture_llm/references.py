"""Turn the model's evidence labels into playable timestamps as its answer streams."""

import re
from collections.abc import AsyncIterator, Mapping

_MAX_LABEL = 128
_MAX_RUN = 8
_CONTEXT_CHARS = 32
_LABEL_CHARS = frozenset("SC0123456789,;- \t")
_ID = re.compile(r"[SC][0-9]+")
_NUMBER = re.compile(r"\[[0-9]+\]")
_PROSE_END = re.compile(r"[\w$][ \t]+\Z")
_LITERAL_INTRO = re.compile(r"\b(?:is|are|list|array|returns?|yields?|outputs?)[ \t]+\Z", re.I)


def _resolve(label: str, refs: Mapping[str, str]) -> str:
    if not label.endswith("]"):
        return label
    keys = [key.strip() for key in re.split("[,;-]", label[1:-1])]
    # A dash names its two endpoints. Never interpolate IDs or guess a partial group.
    if not all(_ID.fullmatch(key) and key in refs for key in keys):
        return label
    return " ".join(f"[{refs[key]}]" for key in keys)


class _CitationRun:
    """Hold a short sequence of space-separated references until its punctuation is known."""

    def __init__(self) -> None:
        self.labels: list[tuple[str, str]] = []
        self.gap = ""
        self.before = ""

    def flush(self, *, at_boundary: bool = False) -> str:
        # Only issued references and possible footnotes enter the run. A single number
        # before one citation could be a literal list. Require two references there.
        labels = self.labels
        if at_boundary and len(labels) >= 2:
            numbers = [i for i, (_, label) in enumerate(labels) if _NUMBER.fullmatch(label)]
            if len(numbers) == 1 and (numbers[0] > 0 or len(labels) >= 3):
                del labels[numbers[0]]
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
        if rendered == raw:
            # Keep subscripts, line-start lists and likely singleton literals.
            prose = _PROSE_END.search(self.before) and not _LITERAL_INTRO.search(self.before)
            if not _NUMBER.fullmatch(raw) or not (self.labels or prose):
                return prefix + self.flush() + raw
        self.labels.append((self.gap, rendered))
        self.gap = ""
        return prefix

    def text(self, char: str) -> str:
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
                out.append(run.text(char))
                continue
            if ticks:
                if not code:
                    code = ticks
                elif ticks == code:
                    code = 0
                ticks = 0

            if not code and char == "[":
                label = char
            else:
                escaped = not code and char == "\\"
                out.append(run.text(char))
        if text := "".join(out):
            yield text
    if label and (prefix := run.label(label, refs)):
        yield prefix
    if tail := run.flush(at_boundary=True):
        yield tail
