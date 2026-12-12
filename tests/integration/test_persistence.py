import hashlib
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from pydantic import BaseModel
from temporalio.exceptions import ApplicationError

from lecture_core.settings import Settings
from lecture_core.storage import ObjectStorage
from lecture_pipeline.cache import StageCache, StageSpec
from lecture_pipeline.temporal.activities import PipelineActivities, Resources

pytestmark = pytest.mark.integration

ALEMBIC_INI = Path(__file__).resolve().parents[2] / "packages" / "core" / "alembic.ini"


def test_migrations_match_models(settings: Settings) -> None:
    """Fails when a model changed without a migration. Fix with `make revision m="..."`."""
    config = Config(str(ALEMBIC_INI))
    config.set_main_option("sqlalchemy.url", settings.database_url)
    command.check(config)


class Chapters(BaseModel):
    titles: list[str]


def test_worker_streams_and_checks_the_video_before_publishing(
    settings: Settings, tmp_path: Path
) -> None:
    store = ObjectStorage(settings)
    data = b"lecture" * 190000
    key = "raw/test/stream.mp4"
    store.put_bytes(key, data, "video/mp4")
    worker = PipelineActivities(Resources(storage=store, media_dir=tmp_path))
    with pytest.raises(ApplicationError, match="changed during processing"):
        worker._video(key, "0" * 64)
    assert not list(tmp_path.iterdir())
    path, sha = worker._video(key, None)
    assert sha == hashlib.sha256(data).hexdigest()
    assert path.read_bytes() == data
    assert worker._video(key, sha) == (path, sha)


def test_stage_cache_round_trips_through_object_storage(settings: Settings) -> None:
    cache = StageCache(ObjectStorage(settings))
    spec = StageSpec(name="chapters", version="1", model="gemini-flash-lite", params={"max": 12})
    inputs = {"timeline": "sha256:9a7e"}

    first = cache.run(
        spec, inputs, Chapters, lambda _key: Chapters(titles=["Intro", "Memoisation"])
    )
    second = cache.get(spec, inputs, Chapters)

    assert not first.cached
    assert second is not None
    assert second.cached
    assert second.output == first.output
