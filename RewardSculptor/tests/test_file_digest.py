from __future__ import annotations

import hashlib
import os
import threading
import time
from pathlib import Path

import pytest

from sculptor import file_digest as module
from sculptor.file_digest import file_digest, reuse_unchanged_digests

SIZE = 200_000


@pytest.fixture(autouse=True)
def _own_memory(monkeypatch):
    monkeypatch.setattr(module, "_shown", {})


@pytest.fixture
def later(monkeypatch):
    """Let files written by the test count as settled."""
    now = time.time_ns
    monkeypatch.setattr(module.time, "time_ns", lambda: now() + 10**10)


@pytest.fixture
def hashed(monkeypatch) -> list[int]:
    """Sizes of the chunks that were really read and hashed."""
    chunks: list[int] = []

    class Counted:
        def __init__(self):
            self._digest = hashlib.new("sha256")

        def update(self, chunk):
            chunks.append(len(chunk))
            self._digest.update(chunk)

        def hexdigest(self):
            return self._digest.hexdigest()

    monkeypatch.setattr(module.hashlib, "sha256", Counted)
    return chunks


def _file(tmp_path: Path, content: bytes = b"a" * SIZE) -> Path:
    path = tmp_path / "checkpoint.pt"
    path.write_bytes(content)
    return path


def _expected(path: Path) -> tuple[str, int]:
    content = path.read_bytes()
    return hashlib.new("sha256", content).hexdigest(), len(content)


@pytest.mark.skipif(os.name == "nt", reason="no change time on Windows")
def test_unchanged_file_is_read_once_and_only_inside_the_block(
    tmp_path, later, hashed,
):
    path = _file(tmp_path)
    with reuse_unchanged_digests(tmp_path):
        first = file_digest(path)
    with reuse_unchanged_digests(tmp_path):
        assert file_digest(path) == first == _expected(path)
    assert sum(hashed) == SIZE

    # Code outside the block never trusts the remembered digest.
    module._shown[str(path)] = (module._shown[str(path)][0], "0" * 64)
    assert file_digest(path) == first
    assert sum(hashed) == 2 * SIZE
    # A fresh block does not either; it reads the file in full once.
    with reuse_unchanged_digests():
        assert file_digest(path) == file_digest(path) == first
    assert sum(hashed) == 3 * SIZE


def _same_size_edit(path: Path) -> None:
    before = path.stat()
    with path.open("r+b") as handle:
        handle.seek(SIZE // 2)
        handle.write(b"b")
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))


def _replace(path: Path) -> None:
    before = path.stat()
    other = path.with_name("other")
    other.write_bytes(b"b" * SIZE)
    os.utime(other, ns=(before.st_atime_ns, before.st_mtime_ns))
    os.replace(other, path)


def _symlink(path: Path) -> None:
    other = path.with_name("other")
    other.write_bytes(b"b" * SIZE)
    path.unlink()
    path.symlink_to(other)


def _truncate(path: Path) -> None:
    os.truncate(path, SIZE - 1)


@pytest.mark.skipif(os.name == "nt", reason="symlinks and change times")
@pytest.mark.parametrize(
    "change", [_same_size_edit, _replace, _symlink, _truncate],
)
def test_changed_file_is_noticed_on_the_next_read(tmp_path, later, change):
    path = _file(tmp_path)
    with reuse_unchanged_digests(tmp_path):
        first = file_digest(path)
        assert str(path) in module._shown
        change(path)
        assert file_digest(path) == _expected(path) != first


def test_deleted_file_is_noticed_on_the_next_read(tmp_path, later):
    path = _file(tmp_path)
    with reuse_unchanged_digests(tmp_path):
        file_digest(path)
        path.unlink()
        with pytest.raises(FileNotFoundError):
            file_digest(path)


def test_file_changed_moments_ago_is_not_remembered(tmp_path):
    path = _file(tmp_path)
    with reuse_unchanged_digests(tmp_path):
        file_digest(path)
    assert module._shown == {}


def test_file_changed_while_it_is_read_is_not_remembered(
    tmp_path, later, monkeypatch,
):
    path = _file(tmp_path, b"a" * (3 << 20))
    sha256 = hashlib.sha256

    class Interrupted:
        def __init__(self):
            self._digest = sha256()

        def update(self, chunk):
            self._digest.update(chunk)
            with path.open("r+b") as handle:
                handle.write(b"b")

        def hexdigest(self):
            return self._digest.hexdigest()

    monkeypatch.setattr(module.hashlib, "sha256", Interrupted)
    with reuse_unchanged_digests(tmp_path):
        file_digest(path)
    assert module._shown == {}


@pytest.mark.skipif(os.name == "nt", reason="no change time on Windows")
def test_memory_is_bounded_and_skips_small_files(tmp_path, later, monkeypatch):
    monkeypatch.setattr(module, "_MAX_FILES", 2)
    with reuse_unchanged_digests(tmp_path):
        for name in ("one", "two", "three"):
            path = tmp_path / name
            path.write_bytes(b"a" * SIZE)
            file_digest(path)
        small = tmp_path / "receipt.json"
        small.write_text("{}")
        file_digest(small)
    assert list(module._shown) == [str(tmp_path / "three")]


def test_pages_of_one_project_take_turns_and_nobody_else_waits(tmp_path):
    def enters(project: Path | None) -> bool:
        def enter() -> None:
            with reuse_unchanged_digests(project):
                entered.set()

        entered = threading.Event()
        threading.Thread(target=enter, daemon=True).start()
        return entered.wait(0.5)

    page = tmp_path / "one"
    with pytest.raises(OSError), reuse_unchanged_digests(page):
        with reuse_unchanged_digests(page):
            assert not enters(page)
            assert enters(tmp_path / "two")
            assert enters(None)
        raise OSError
    assert enters(page)
