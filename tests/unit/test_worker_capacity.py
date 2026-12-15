import os
from pathlib import Path

from lecture_pipeline.media_cache import main
from lecture_pipeline.temporal.worker import WorkerSettings, cpu_tuner


def test_autoscaling_is_optional() -> None:
    assert cpu_tuner(WorkerSettings(worker_autoscale=False)) is None
    assert cpu_tuner(WorkerSettings(worker_autoscale=True)) is not None


def test_media_cleanup_is_opt_in_and_limited_to_old_hashes(tmp_path: Path) -> None:
    old = tmp_path / ("a" * 64 + ".mp4")
    new = tmp_path / ("b" * 64)
    other = tmp_path / "download-part.mp4"
    for item in (old, new, other):
        item.touch()
    for item in (old, other):
        os.utime(item, (1, 1))
    link = tmp_path / ("c" * 64)
    link.symlink_to(other)
    assert main([str(tmp_path)]) == 0
    assert old.exists()
    assert main([str(tmp_path), "--delete"]) == 0
    assert not old.exists()
    assert new.exists()
    assert other.exists()
    assert link.is_symlink()
