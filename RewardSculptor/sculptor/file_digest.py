"""SHA-256 of a file, optionally without re-reading one that did not change.

The default is a full read, always. Only code inside
:func:`reuse_unchanged_digests` may reuse an earlier digest, and only for pages
that show results. Anything that decides, launches, exports, or writes a
receipt must keep the default, so it never trusts a digest from an earlier
request. Building a report uses a fresh block for the length of one build.
"""

from __future__ import annotations

import hashlib
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import BinaryIO

_Known = dict[str, tuple[tuple[int, ...], str]]

# Smaller files (receipts, manifests, rewards) cost nothing to read again.
_MIN_BYTES = 64 * 1024
# A second write in the same clock tick would leave the times unchanged.
_SETTLED_NS = 2_000_000_000
_MAX_FILES = 20_000

_shown: _Known = {}
_active: ContextVar[_Known | None] = ContextVar("unchanged_digests", default=None)


@contextmanager
def reuse_unchanged_digests(*, fresh: bool = False) -> Iterator[None]:
    """Reuse digests of provably unchanged files within this block.

    Digests are shared by all blocks in this process. A ``fresh`` block starts
    from nothing and shares nothing: it reads every file in full once.
    """
    token = _active.set({} if fresh else _shown)
    try:
        yield
    finally:
        _active.reset(token)


def _state(handle: BinaryIO) -> tuple[int, ...]:
    stat = os.fstat(handle.fileno())
    return (
        stat.st_dev, stat.st_ino, stat.st_size,
        stat.st_mtime_ns, stat.st_ctime_ns,
    )


def file_digest(path: Path) -> tuple[str, int]:
    """Return ``(sha256, bytes)`` of one file."""
    known = _active.get()
    with path.open("rb") as handle:
        before = _state(handle)
        started = time.time_ns()
        remembered = known.get(str(path)) if known is not None else None
        if remembered is not None and remembered[0] == before:
            return remembered[1], before[2]
        digest = hashlib.sha256()
        size = 0
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
            size += len(chunk)
        if (
            known is not None
            and size >= _MIN_BYTES
            and os.name != "nt"  # st_ctime is the creation time there
            and started - max(before[3:]) > _SETTLED_NS
            and _state(handle) == before
        ):
            if len(known) >= _MAX_FILES:
                known.clear()
            known[str(path)] = before, digest.hexdigest()
    return digest.hexdigest(), size
