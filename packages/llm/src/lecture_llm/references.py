"""Turn the model's evidence labels into playable timestamps as its answer streams."""

import re
from collections.abc import AsyncIterator, Mapping

_MAX_LABEL = 128
_LABEL_CHARS = frozenset("SC0123456789,;- \t")
_ID = re.compile(r"[SC][0-9]+")


def _resolve(label: str, refs: Mapping[str, str]) -> str:
    if not label.endswith("]"):
        return label
    keys = [key.strip() for key in re.split("[,;-]", label[1:-1])]
    # A dash names its two endpoints. Never interpolate IDs or guess a partial group.
    if not all(_ID.fullmatch(key) and key in refs for key in keys):
        return label
    return " ".join(f"[{refs[key]}]" for key in keys)


async def resolve_references(
    deltas: AsyncIterator[str], refs: Mapping[str, str]
) -> AsyncIterator[str]:
    """Buffer at most one short candidate and look ahead one character for Markdown links."""
    label = ""
    ticks = code = 0
    escaped = False
    async for delta in deltas:
        out: list[str] = []
        for char in delta:
            if label:
                if label.endswith("]"):
                    out.append(label if char == "(" else _resolve(label, refs))
                elif len(label) < _MAX_LABEL and (char in _LABEL_CHARS or char == "]"):
                    label += char
                    continue
                else:
                    out.append(label)
                label = ""

            # Match runs of backticks, including fenced code and delimiters split over deltas.
            if escaped:
                escaped = False
                out.append(char)
                continue
            if char == "`":
                ticks += 1
                out.append(char)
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
                out.append(char)
        if out:
            yield "".join(out)
    if label:
        yield _resolve(label, refs)
