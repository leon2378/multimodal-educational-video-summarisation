"""Object names and cache format shared by workers and the demo exporter (ADRs 0001, 0010)."""

import hashlib
import json
import re
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path, PurePosixPath

from pydantic import BaseModel, JsonValue

_SAFE_EXTENSION = re.compile(r"\.[a-z0-9]{1,8}")


def file_sha256(path: Path) -> str:
    """Hash large lecture files without loading them into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def video_suffix(filename: str) -> str:
    """Keep only a short, plain extension, including for filenames from Windows."""
    suffix = PurePosixPath(filename.replace("\\", "/")).suffix.lower()
    return suffix if _SAFE_EXTENSION.fullmatch(suffix) else ""


def source_key(lecture_id: uuid.UUID, filename: str) -> str:
    return f"raw/{lecture_id}/source{video_suffix(filename)}"


@dataclass(frozen=True)
class StageSpec:
    """Identifies a stage run. Bump `version` whenever a code change can change the output,
    including a change to the output schema."""

    name: str
    version: str
    model: str | None = None
    params: Mapping[str, JsonValue] = field(default_factory=dict)


def cache_key(spec: StageSpec, inputs: Mapping[str, str]) -> str:
    """`inputs` maps each input's role (e.g. "audio") to a content hash or an upstream cache key."""
    payload = {
        "stage": spec.name,
        "version": spec.version,
        "model": spec.model,
        "params": dict(spec.params),
        "inputs": dict(inputs),
    }
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


def artifact_path(stage: str, key: str) -> str:
    return f"artifacts/{stage}/{key}.json"


def files_prefix(stage: str, key: str) -> str:
    """Where a stage keeps the files that belong to one cache entry."""
    return f"artifacts/{stage}/{key}"


class ArtifactEnvelope(BaseModel):
    """What gets stored: the output plus enough provenance to trace how it was produced."""

    key: str
    stage: str
    version: str
    model: str | None
    params: dict[str, JsonValue]
    inputs: dict[str, str]
    created_at: datetime
    output: JsonValue

    def matches(self, stage: str, key: str) -> bool:
        """Check the recorded inputs against the key in storage before exporting an entry."""
        spec = StageSpec(self.stage, self.version, self.model, self.params)
        return self.stage == stage and self.key == key and cache_key(spec, self.inputs) == key
