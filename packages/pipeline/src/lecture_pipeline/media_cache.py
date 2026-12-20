"""Worker-local source videos. Inspect or prune the copies with the worker stopped."""

import argparse
import logging
import re
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from lecture_core.artifacts import file_sha256

if TYPE_CHECKING:
    from lecture_core.storage import ObjectInfo, ObjectStorage

_VIDEO = re.compile(r"[a-f0-9]{64}(?:\.[a-z0-9]{1,8})?")


class VideoCache:
    """Only this worker's verified downloads can seed the source-to-SHA lookup."""

    def __init__(self, directory: Path, storage: "ObjectStorage") -> None:
        self.directory = directory
        self.storage = storage
        self._sources: OrderedDict[str, tuple[ObjectInfo, str]] = OrderedDict()
        self._lock = threading.Lock()

    def _head(self, key: str) -> "ObjectInfo | None":
        try:
            return self.storage.head(key)
        except Exception:
            # This HEAD is optional. A normal GET will surface any actual read failure.
            logging.getLogger(__name__).warning("Could not validate cached source", exc_info=True)
            return None

    def lookup(self, key: str, expected_sha256: str | None) -> tuple[Path, str] | None:
        """Ingest needs the current source. Later stages need the exact bytes ingest read."""
        size = None
        sha = expected_sha256
        if sha is None:
            with self._lock:
                entry = self._sources.get(key)
                if entry is None:
                    return None
                self._sources.move_to_end(key)
            info, sha = entry
            if self._head(key) != info:
                return None
            size = info.size
        elif not re.fullmatch("[a-f0-9]{64}", sha):
            return None
        path = self.directory / f"{sha}{Path(key).suffix}"
        try:
            if path.is_symlink() or not path.is_file():
                return None
            if size is not None and path.stat().st_size != size:
                return None
            return (path, sha) if file_sha256(path) == sha else None
        except OSError:
            return None

    def publish(self, key: str, path: Path, sha: str, info: "ObjectInfo") -> Path:
        target = self.directory / f"{sha}{Path(key).suffix}"
        path.replace(target)
        with self._lock:
            self._sources.pop(key, None)
            if info.identifiable:
                self._sources[key] = info, sha
                if len(self._sources) > 256:
                    self._sources.popitem(last=False)
        return target

    def upload(self, path: Path, key: str, content_type: str) -> None:
        """Keep a validated link download only if HEAD still describes our upload."""
        marker = uuid.uuid4().hex
        self.storage.upload_file(path, key, content_type, upload_marker=marker)
        info = self._head(key)
        if info is None or not info.identifiable or info.upload_marker != marker:
            return
        try:
            if info.size != path.stat().st_size:
                return
            # The downloader may have preserved an old modification time from the site.
            path.touch()
            self.publish(key, path, file_sha256(path), info)
        except OSError:
            # The upload succeeded. Ingest can still download it normally.
            logging.getLogger(__name__).warning("Could not cache uploaded source", exc_info=True)


def stale(directory: Path, before: float) -> Iterator[Path]:
    """Never follow symlinks, recurse, or include in-progress downloads."""
    if directory.is_symlink():
        raise ValueError("Expected the worker's media directory, not a symlink")
    for item in directory.iterdir():
        if (
            _VIDEO.fullmatch(item.name)
            and not item.is_symlink()
            and item.is_file()
            and item.stat().st_mtime < before
        ):
            yield item


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--days", type=int, default=14)
    parser.add_argument("--delete", action="store_true", help="Only with the worker stopped")
    args = parser.parse_args(argv)
    if args.days < 1:
        parser.error("Keep at least one day")
    size = 0
    for item in stale(args.directory, time.time() - args.days * 86400):
        size += item.stat().st_size
        print(item.name)
        if args.delete:
            item.unlink()
    print(f"{size} bytes {'removed' if args.delete else 'eligible (dry run)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
