"""Inspect or prune a stopped worker's disposable source-video copies."""

import argparse
import re
import time
from collections.abc import Iterator, Sequence
from pathlib import Path

_VIDEO = re.compile(r"[a-f0-9]{64}(?:\.[a-z0-9]{1,8})?")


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
