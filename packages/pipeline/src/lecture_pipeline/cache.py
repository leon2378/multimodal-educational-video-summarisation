"""Content-addressed stage cache (docs/adr/0001-stage-cache.md).

A stage's output is stored under a key derived from everything that determines it: its
inputs, the stage name and version, the model, and the params. Change any of them and the
key changes, so only the affected stages re-run. Changing the summary prompt re-runs
summarisation and indexing, not ASR.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Protocol

from pydantic import BaseModel

from lecture_core.artifacts import (
    ArtifactEnvelope,
    StageSpec,
    artifact_path,
    cache_key,
    files_prefix,
)

__all__ = [
    "ArtifactEnvelope",
    "ArtifactStore",
    "StageCache",
    "StageResult",
    "StageSpec",
    "artifact_path",
    "cache_key",
    "files_prefix",
]


class ArtifactStore(Protocol):
    def get_bytes(self, key: str) -> bytes | None: ...

    def put_bytes(self, key: str, data: bytes, content_type: str) -> None: ...


@dataclass(frozen=True)
class StageResult[T: BaseModel]:
    key: str
    output: T
    cached: bool


class StageCache:
    def __init__(self, store: ArtifactStore, revision: str | None = None) -> None:
        self._store = store
        self._revision = revision

    def _inputs(self, inputs: Mapping[str, str]) -> Mapping[str, str]:
        # Only the selected stage gets a new namespace. Retries keep the same one.
        return {**inputs, "revision": self._revision} if self._revision else inputs

    def key_for(self, spec: StageSpec, inputs: Mapping[str, str]) -> str:
        return cache_key(spec, self._inputs(inputs))

    def get[T: BaseModel](
        self, spec: StageSpec, inputs: Mapping[str, str], output_type: type[T]
    ) -> StageResult[T] | None:
        return self._read(spec.name, self.key_for(spec, inputs), output_type)

    def load[T: BaseModel](self, stage: str, key: str, output_type: type[T]) -> StageResult[T]:
        """A stored result by its key: how Temporal activities hand results to each other."""
        result = self._read(stage, key, output_type)
        if result is None:
            raise KeyError(f"no cached {stage} result under {key}")
        return result

    def run[T: BaseModel](
        self,
        spec: StageSpec,
        inputs: Mapping[str, str],
        output_type: type[T],
        compute: Callable[[str], T],
    ) -> StageResult[T]:
        """Return the cached output, or compute and store it.

        `compute` gets the cache key, so a stage that writes files (audio, slide images) can
        put them under `files_prefix(stage, key)`. The JSON envelope is written last and marks
        the entry complete: after a crash mid-stage the files are simply overwritten next time.

        Two workers racing on the same key both compute and write the same artifact.
        That wastes work but is safe, since the output depends only on the key.
        """
        inputs = self._inputs(inputs)
        key = cache_key(spec, inputs)
        if (hit := self._read(spec.name, key, output_type)) is not None:
            return hit
        output = compute(key)
        envelope = ArtifactEnvelope(
            key=key,
            stage=spec.name,
            version=spec.version,
            model=spec.model,
            params=dict(spec.params),
            inputs=dict(inputs),
            created_at=datetime.now(UTC),
            output=output.model_dump(mode="json"),
        )
        self._store.put_bytes(
            artifact_path(spec.name, key), envelope.model_dump_json().encode(), "application/json"
        )
        return StageResult(key=key, output=output, cached=False)

    def _read[T: BaseModel](
        self, stage: str, key: str, output_type: type[T]
    ) -> StageResult[T] | None:
        raw = self._store.get_bytes(artifact_path(stage, key))
        if raw is None:
            return None
        envelope = ArtifactEnvelope.model_validate_json(raw)
        # A validation error here usually means the output schema changed without a version bump.
        return StageResult(key=key, output=output_type.model_validate(envelope.output), cached=True)
