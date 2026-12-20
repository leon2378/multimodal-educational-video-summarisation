"""The worker should only keep the current slide's pixels while sampling a lecture."""

import gc
import io
import weakref
from asyncio import CancelledError
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from PIL import Image

from lecture_core.storage import LocalStorage
from lecture_perception import media
from lecture_perception.slides import DetectorConfig
from lecture_pipeline import stages
from lecture_pipeline.cache import StageCache
from tests.unit import synthetic


def info(seconds: int) -> media.MediaInfo:
    return media.MediaInfo(
        duration_s=seconds,
        width=synthetic.WIDTH,
        height=synthetic.HEIGHT,
        fps=1,
        video_codec="h264",
        audio_codec=None,
        audio_sample_rate=None,
    )


def jpeg(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=90)
    return buffer.getvalue()


def test_only_the_final_representatives_reach_storage(tmp_path: Path) -> None:
    store = LocalStorage(tmp_path)
    ctx = stages.Context(StageCache(store), store)
    a, b = synthetic.slide("a"), synthetic.slide("b")
    built, camera = synthetic.slide("a", build=True), synthetic.camera()
    # A camera cut interrupts the first candidate. A late reveal replaces the first A.
    # One sample of B at EOF is too short to change the last span.
    frames = [a, camera, a, a, b, b, a, a, built, camera, b]
    video = Mock(return_value=Path("lecture.mp4"))
    with (
        patch.object(media, "sample_frames", return_value=enumerate(frames)),
        patch.object(store, "put_bytes", wraps=store.put_bytes) as put,
    ):
        result = stages.slides(ctx, video, "sha", info(len(frames)), DetectorConfig())
        again = stages.slides(ctx, video, "sha", info(len(frames)), DetectorConfig())

    assert again.cached
    assert again.output == result.output
    video.assert_called_once_with()
    deck = result.output
    assert [(s.id, s.first_seen_s) for s in deck.slides] == [(0, 0), (1, 4)]
    assert [(s.slide_id, s.start_s, s.end_s) for s in deck.spans] == [
        (0, 0, 4),
        (1, 4, 6),
        (0, 6, 11),
    ]
    assert deck.slide_share == pytest.approx(9 / 11)
    prefix = f"artifacts/slides/{result.key}"
    assert [call.args[0] for call in put.call_args_list] == [
        f"{prefix}/000.jpg",
        f"{prefix}/001.jpg",
        f"{prefix}.json",
    ]
    assert [store.get_bytes(s.image_key) for s in deck.slides] == [jpeg(built), jpeg(b)]


def test_revisit_matches_the_original_title_mask(tmp_path: Path) -> None:
    store = LocalStorage(tmp_path)
    ctx = stages.Context(StageCache(store), store)
    # These titles straddle the ink threshold. Recomputing a mask from JPEG loses the match.
    a, b = (Image.new("L", (200, 120), 255) for _ in range(2))
    for image, x in ((a, 30), (b, 100)):
        image.paste(155, (20, 6, 180, 30))
        image.paste(154, (x, 6, x + 30, 30))

    with patch.object(media, "sample_frames", return_value=enumerate([a, a, b, b, a, a])):
        result = stages.slides(ctx, Path("v"), "sha", info(6), DetectorConfig(title_changes=True))
    assert [span.slide_id for span in result.output.spans] == [0, 1, 0]


def test_completed_slides_release_their_pixels_before_eof(tmp_path: Path) -> None:
    store = LocalStorage(tmp_path)
    ctx = stages.Context(StageCache(store), store)
    # Force distinct IDs without a platform-specific RSS assertion.
    config = DetectorConfig(change_share=0, revisit_share=0, min_stable_samples=1)

    def frames() -> Iterator[tuple[float, Image.Image]]:
        refs = []
        for i in range(24):
            image = synthetic.slide("a")
            refs.append(weakref.ref(image))
            yield i, image
        gc.collect()
        assert all(ref() is None for ref in refs[:-1])

    with patch.object(media, "sample_frames", return_value=frames()):
        result = stages.slides(ctx, Path("v"), "sha", info(24), config)
    assert len(result.output.slides) == 24


def test_cancelled_detection_closes_the_spool_without_publishing(tmp_path: Path) -> None:
    store = LocalStorage(tmp_path)
    ctx = stages.Context(StageCache(store), store)
    spool = io.BytesIO()

    def interrupted() -> Iterator[tuple[float, Image.Image]]:
        for i, kind in enumerate(["a", "a", "a", "b", "b"]):
            yield i, synthetic.slide(kind)
        assert spool.tell() == len(jpeg(synthetic.slide("a")))
        raise CancelledError

    with (
        patch.object(stages, "TemporaryFile", return_value=spool),
        patch.object(media, "sample_frames", return_value=interrupted()),
        pytest.raises(CancelledError),
    ):
        stages.slides(ctx, Path("v"), "sha", info(6), DetectorConfig())
    assert spool.closed
    assert not list(tmp_path.iterdir())
