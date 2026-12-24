"""Robot-library loader — the authoritative catalog of robots exposed to
the UI and the project-creation flow.

Data file: backend/data/robot_library.yml (committed; schema documented
inline at the top of the file).

Loader lifecycle:
  1. `get_library()` is a FastAPI dependency. First call parses the YAML,
     validates every entry, and caches a `RobotLibrary` singleton. The
     entries hold what the YAML *declares* and are never changed.
  2. At backend startup `mjlab_check` asks a child Python for
     `mjlab.tasks.registry.list_tasks()` in the background. Until it has
     an answer, every declared `mjlab_ready` robot is reported as
     "checking". No library request waits for it.
  3. Once the answer is known, robots whose `preconfigured_tasks` are not
     registered in the running mjlab are reported as `preview_only` with
     a note (the "D-guard"). The same happens at once if
     `find_spec("mjlab")` is None.
  4. A timeout or a crash of the child proves nothing about the robots, so
     they stay "checking" and the check is retried.

Why a child process: importing mjlab here would load torch and
mujoco_warp into the backend (5 s with a warm disk cache, over a minute
right after an install; MJLAB_PIVOT_DESIGN §7).
"""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import re
import subprocess
import sys
import threading
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import ClassVar, Literal, Optional

import yaml


log = logging.getLogger("reward-sculptor-ui.robot_library")


# ── schema ──────────────────────────────────────────────────────────────────
Category = Literal[
    "Quadruped",
    "Humanoid",
    "Arm",
    "Gripper_Hand",
    "Mobile_Manipulator",
    "Drone",
    "Biomechanical",
    "Other",
]

CATEGORIES: list[str] = list(
    Category.__args__  # type: ignore[attr-defined]
)

TrainingSupport = Literal[
    "mjlab_ready", "preview_only", "gymnasium_compatible"
]

# What the API reports for a declared `mjlab_ready` robot while the mjlab
# check has no answer yet. Not a valid value in robot_library.yml.
SUPPORT_CHECKING = "checking"

Source = Literal["menagerie", "mjlab_builtin", "gymnasium_builtin"]


_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_]{1,62}[a-z0-9]$")
_REFERENCE_ROBOT_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,63}$")
_URL_RE = re.compile(r"^https?://[^\s]+$")


@dataclass
class PreconfiguredTask:
    task_id: str
    display_name: str
    recommended_num_envs: int


@dataclass
class Reference:
    kind: Literal["paper", "repo"]
    url: str
    citation: str


@dataclass
class RobotEntry:
    slug: str
    # Namespace used by reference artifacts and portable policy contracts.
    # It is intentionally explicit rather than inferred from ``slug``.
    reference_robot: str
    display_name: str
    category: str
    description: str
    source: str
    menagerie_package: Optional[str]
    training_support: str
    is_smoke_test_target: bool
    preconfigured_tasks: list[PreconfiguredTask]
    references: list[Reference]
    thumbnail_path: str
    # Set by the D-guard: why the robot was demoted, or why the mjlab
    # check has no answer yet.
    demote_note: Optional[str] = None


@dataclass
class RobotLibrary:
    """In-memory catalog of what robot_library.yml declares. Read robots
    through `list_robots` / `get_robot`: they apply what `mjlab_check`
    has proven so far."""

    entries_by_slug: dict[str, RobotEntry] = field(default_factory=dict)
    _path_cache: dict[str, Path] = field(default_factory=dict)

    # ── public API ──────────────────────────────────────────────────────────
    def list_robots(
        self,
        category: Optional[str] = None,
        training_support: Optional[str] = None,
        search: Optional[str] = None,
    ) -> list[RobotEntry]:
        """Apply the D-guard, then filter. Never waits for the check."""
        registry = mjlab_check.registry
        out = [_apply_d_guard(e, registry) for e in self.entries_by_slug.values()]
        if category:
            out = [r for r in out if r.category == category]
        if training_support:
            out = [r for r in out if r.training_support == training_support]
        if search:
            needle = search.lower()
            out = [
                r for r in out
                if needle in r.slug.lower()
                or needle in r.display_name.lower()
                or needle in (r.description or "").lower()
            ]
        out.sort(key=lambda r: (r.category, r.display_name))
        return out

    def get_robot(self, slug: str) -> Optional[RobotEntry]:
        entry = self.entries_by_slug.get(slug)
        return entry and _apply_d_guard(entry, mjlab_check.registry)

    # Slug → (importable_package, filename) for `source: mjlab_builtin`
    # robots. mjlab ships these MJCFs inside its own site-packages tree
    # (e.g. `mjlab.tasks.cartpole/cartpole.xml`), NOT via menagerie /
    # robot_descriptions. Extend this dict when a new mjlab-only robot
    # is added to robot_library.yml with `source: mjlab_builtin`.
    # ClassVar keeps dataclass from treating this as an instance field.
    _MJLAB_BUILTIN_MJCF: ClassVar[dict[str, tuple[str, str]]] = {
        "cartpole_mjlab": ("mjlab.tasks.cartpole", "cartpole.xml"),
    }

    def resolve_mjlab_builtin_path(self, slug: str) -> Optional[Path]:
        """Return the MJCF path for an `mjlab_builtin`-sourced robot,
        read directly from the installed mjlab package via
        `importlib.resources`. None for slugs that aren't mjlab_builtin
        or aren't in the known mapping."""
        cached = self._path_cache.get(slug)
        if cached is not None:
            return cached
        entry = self.entries_by_slug.get(slug)
        if entry is None or entry.source != "mjlab_builtin":
            return None
        mapping = self._MJLAB_BUILTIN_MJCF.get(slug)
        if mapping is None:
            log.warning(
                "resolve_mjlab_builtin_path: no MJCF mapping for %r; "
                "add to RobotLibrary._MJLAB_BUILTIN_MJCF", slug,
            )
            return None
        pkg, filename = mapping
        try:
            from importlib import resources

            p = resources.files(pkg) / filename  # type: ignore[arg-type]
            resolved = Path(str(p))
            if not resolved.is_file():
                log.warning(
                    "resolve_mjlab_builtin_path: %s/%s does not exist "
                    "for robot %r", pkg, filename, slug,
                )
                return None
            self._path_cache[slug] = resolved
            return resolved
        except Exception as e:  # noqa: BLE001
            log.warning(
                "resolve_mjlab_builtin_path: exception for %r: %s: %s",
                slug, type(e).__name__, e,
            )
            return None

    def resolve_menagerie_path(self, slug: str) -> Optional[Path]:
        """Materialize a Menagerie robot's MJCF via robot_descriptions.
        Cached per-process. Returns None if the robot isn't Menagerie-
        sourced or the loader fails (e.g. missing mesh package)."""
        if slug in self._path_cache:
            return self._path_cache[slug]
        entry = self.entries_by_slug.get(slug)
        if entry is None or entry.source != "menagerie" or not entry.menagerie_package:
            return None
        try:
            import importlib
            mod = importlib.import_module(
                f"robot_descriptions.{entry.menagerie_package}"
            )
            mjcf_path = getattr(mod, "MJCF_PATH", None)
            if mjcf_path is None:
                return None
            resolved = Path(mjcf_path)
            if not resolved.is_file():
                log.warning(
                    "resolve_menagerie_path: MJCF_PATH %s does not exist "
                    "for robot %r", resolved, slug,
                )
                return None
            self._path_cache[slug] = resolved
            return resolved
        except Exception as e:  # noqa: BLE001
            log.warning(
                "resolve_menagerie_path: exception for %r: %s: %s",
                slug, type(e).__name__, e,
            )
            return None


# ── D-guard: cross-reference with mjlab registry ────────────────────────────
@dataclass(frozen=True)
class MjlabRegistry:
    """What is known about the running mjlab install."""

    # Registered task ids. None = not known yet; empty = nothing registered.
    tasks: Optional[frozenset[str]] = None
    # Why `tasks` is unknown or empty, when there is something to say.
    note: Optional[str] = None


def _apply_d_guard(entry: RobotEntry, registry: MjlabRegistry) -> RobotEntry:
    """`entry` with the training support that `registry` proves."""
    if entry.training_support != "mjlab_ready":
        return entry
    if registry.tasks is None:
        return replace(
            entry, training_support=SUPPORT_CHECKING,
            preconfigured_tasks=[], demote_note=registry.note,
        )
    valid = [t for t in entry.preconfigured_tasks if t.task_id in registry.tasks]
    if not valid:
        return replace(
            entry, training_support="preview_only", preconfigured_tasks=[],
            demote_note=registry.note or (
                "No preconfigured_tasks for this robot are registered "
                "in the running mjlab install; demoted to preview_only."
            ),
        )
    if len(valid) != len(entry.preconfigured_tasks):
        dropped = [
            t.task_id for t in entry.preconfigured_tasks
            if t.task_id not in registry.tasks
        ]
        return replace(
            entry, preconfigured_tasks=valid,
            demote_note=f"Dropped unregistered tasks: {dropped}",
        )
    return entry


# stdin is a pipe that only the backend holds open, so end-of-file means the
# backend is gone, however it died. The child must not outlive it.
_CHILD_GUARD = """\
import os, threading
threading.Thread(target=lambda: (os.read(0, 1), os._exit(1)), daemon=True).start()
"""
_REGISTRY_QUERY = """\
from mjlab.tasks.registry import list_tasks
import json; print(json.dumps(sorted(list_tasks())))
"""


class MjlabCheck:
    """Asks a child Python which tasks the installed mjlab registers.

    One background thread, so at most one child at a time. It retries until
    it has an answer, and an answer is kept for the life of the process.
    """

    # The first import after an install took up to 103 s, and nothing waits
    # for this, so the limit only has to catch an import that hangs.
    TIMEOUT_S = 300.0
    RETRY_FIRST_S = 5.0
    RETRY_MAX_S = 300.0

    def __init__(self) -> None:
        # Replaced as a whole, never changed in place: requests read it
        # without a lock.
        self.registry = MjlabRegistry()
        self._lock = threading.Lock()  # start, stop and the child launch
        self._stopping = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._child: Optional[subprocess.Popen[str]] = None

    def start(self) -> None:
        """Begin checking in the background. Returns at once."""
        with self._lock:
            if self.registry.tasks is not None or (
                self._thread is not None and self._thread.is_alive()
            ):
                return
            if importlib.util.find_spec("mjlab") is None:
                self.registry = MjlabRegistry(
                    tasks=frozenset(),
                    note="mjlab task registry unavailable; treat as preview-only",
                )
                return
            if os.environ.get("RS_SKIP_MJLAB_CHECK") == "1":
                self.registry = MjlabRegistry(
                    note="The mjlab check is turned off (RS_SKIP_MJLAB_CHECK=1).",
                )
                return
            self._stopping.clear()
            self._thread = threading.Thread(
                target=self._run, name="mjlab-check", daemon=True,
            )
            self._thread.start()

    def stop(self) -> None:
        """Kill a running child and end the retries."""
        with self._lock:
            self._stopping.set()
            child, thread = self._child, self._thread
        if child is not None:
            child.kill()
        if thread is not None:
            thread.join(timeout=5.0)

    def _run(self) -> None:
        delay = self.RETRY_FIRST_S
        while not self._stopping.is_set():
            try:
                tasks = self._ask_child()
            except Exception as e:  # noqa: BLE001 — any failure is retried
                if self._stopping.is_set():
                    return
                log.warning(
                    "mjlab check failed, next try in %.0f s: %s", delay, e,
                )
                self.registry = MjlabRegistry(note=(
                    "The last mjlab check failed and will be retried. "
                    "The backend log has the reason."
                ))
                self._stopping.wait(delay)
                delay = min(delay * 3, self.RETRY_MAX_S)
            else:
                log.info("mjlab check done: %d registered tasks", len(tasks))
                self.registry = MjlabRegistry(tasks=tasks)
                return

    def _ask_child(self) -> frozenset[str]:
        """One attempt. Raises on a timeout, a crash or unusable output."""
        stdin, keep_alive = os.pipe()
        try:
            with self._lock:
                if self._stopping.is_set():
                    raise RuntimeError("the backend is stopping")
                child = self._child = subprocess.Popen(
                    [sys.executable, "-c", _CHILD_GUARD + _REGISTRY_QUERY],
                    stdin=stdin, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    encoding="utf-8", errors="replace",
                )
            with child:  # closes the pipes and reaps the child
                try:
                    out, err = child.communicate(timeout=self.TIMEOUT_S)
                except subprocess.TimeoutExpired:
                    child.kill()
                    raise
        finally:
            os.close(stdin)
            os.close(keep_alive)
        if child.returncode != 0:
            raise RuntimeError(f"child exited {child.returncode}: {err[-400:]}")
        lines = out.strip().splitlines()
        tasks = json.loads(lines[-1]) if lines else None
        if not isinstance(tasks, list) or not all(isinstance(t, str) for t in tasks):
            raise RuntimeError(f"child did not print a task list: {out[-400:]!r}")
        return frozenset(tasks)


# One per backend process. main.py starts it at startup and stops it at
# shutdown.
mjlab_check = MjlabCheck()


# ── validation (eager, at load time) ────────────────────────────────────────
class LibraryValidationError(RuntimeError):
    """Malformed robot_library.yml detected at load time."""


def _validate_entry_dict(raw: dict, idx: int) -> RobotEntry:
    """Parse + validate a single entry from the YAML dict form."""
    def _err(msg: str) -> LibraryValidationError:
        slug = raw.get("slug", "<unknown>")
        return LibraryValidationError(f"robot_library.yml entry[{idx}] ({slug!r}): {msg}")

    slug = raw.get("slug", "")
    if not isinstance(slug, str) or not _SLUG_RE.match(slug):
        raise _err(f"invalid slug {slug!r} (must match {_SLUG_RE.pattern})")

    category = raw.get("category", "")
    if category not in CATEGORIES:
        raise _err(
            f"category={category!r} is not in {CATEGORIES}"
        )

    training_support = raw.get("training_support", "")
    if training_support not in (
        "mjlab_ready", "preview_only", "gymnasium_compatible",
    ):
        raise _err(f"training_support={training_support!r} is invalid")

    source = raw.get("source", "")
    if source not in ("menagerie", "mjlab_builtin", "gymnasium_builtin"):
        raise _err(f"source={source!r} is invalid")

    display_name = raw.get("display_name", "")
    if not isinstance(display_name, str) or not display_name.strip():
        raise _err("display_name is required")

    description = raw.get("description", "") or ""
    reference_robot = raw.get("reference_robot")
    if (
        not isinstance(reference_robot, str)
        or _REFERENCE_ROBOT_RE.fullmatch(reference_robot) is None
    ):
        raise _err(
            "reference_robot is required and must be a lowercase robot namespace"
        )
    menagerie_package = raw.get("menagerie_package")
    if menagerie_package is not None and not isinstance(menagerie_package, str):
        raise _err(f"menagerie_package must be a string or null, got {type(menagerie_package).__name__}")

    tasks: list[PreconfiguredTask] = []
    for t_idx, t_raw in enumerate(raw.get("preconfigured_tasks") or []):
        if not isinstance(t_raw, dict):
            raise _err(f"preconfigured_tasks[{t_idx}] must be a dict")
        tid = t_raw.get("task_id")
        if not isinstance(tid, str) or not tid:
            raise _err(f"preconfigured_tasks[{t_idx}].task_id is required")
        tasks.append(PreconfiguredTask(
            task_id=tid,
            display_name=str(t_raw.get("display_name") or tid),
            recommended_num_envs=int(t_raw.get("recommended_num_envs") or 1024),
        ))

    refs: list[Reference] = []
    for r_idx, r_raw in enumerate(raw.get("references") or []):
        if not isinstance(r_raw, dict):
            raise _err(f"references[{r_idx}] must be a dict")
        kind = r_raw.get("kind")
        if kind not in ("paper", "repo"):
            raise _err(f"references[{r_idx}].kind must be 'paper' or 'repo'")
        url = r_raw.get("url", "")
        if not isinstance(url, str) or not _URL_RE.match(url):
            raise _err(
                f"references[{r_idx}].url must be an http(s) URL; got {url!r}"
            )
        refs.append(Reference(
            kind=kind,  # type: ignore[arg-type]
            url=url,
            citation=str(r_raw.get("citation") or ""),
        ))

    return RobotEntry(
        slug=slug,
        reference_robot=reference_robot,
        display_name=display_name,
        category=category,
        description=description,
        source=source,
        menagerie_package=menagerie_package,
        training_support=training_support,
        is_smoke_test_target=bool(raw.get("is_smoke_test_target", False)),
        preconfigured_tasks=tasks,
        references=refs,
        thumbnail_path=str(raw.get("thumbnail_path") or f"robots/{slug}.webp"),
    )


def load_library(path: Path) -> RobotLibrary:
    """Load + validate robot_library.yml. Raises LibraryValidationError
    on malformed YAML."""
    if not path.is_file():
        raise LibraryValidationError(f"robot_library.yml not found at {path}")
    try:
        raw_doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as e:
        raise LibraryValidationError(f"robot_library.yml is not valid YAML: {e}") from e

    if not isinstance(raw_doc, dict):
        raise LibraryValidationError("robot_library.yml must contain a top-level mapping")
    entries_raw = raw_doc.get("robots") or []
    if not isinstance(entries_raw, list):
        raise LibraryValidationError("robot_library.yml: 'robots' must be a list")

    seen: set[str] = set()
    library = RobotLibrary()
    for idx, raw in enumerate(entries_raw):
        if not isinstance(raw, dict):
            raise LibraryValidationError(
                f"robot_library.yml entry[{idx}] must be a dict"
            )
        entry = _validate_entry_dict(raw, idx)
        if entry.slug in seen:
            raise LibraryValidationError(
                f"robot_library.yml: duplicate slug {entry.slug!r}"
            )
        seen.add(entry.slug)
        library.entries_by_slug[entry.slug] = entry
    log.info(
        "robot_library: loaded %d entries from %s",
        len(library.entries_by_slug), path,
    )
    return library


# ── FastAPI dependency singleton ────────────────────────────────────────────
_DEFAULT_PATH = Path(__file__).resolve().parents[1] / "data" / "robot_library.yml"
_singleton: Optional[RobotLibrary] = None
_singleton_lock = threading.Lock()


def get_library(path: Path = _DEFAULT_PATH) -> RobotLibrary:
    """Return the process-wide library singleton. Thread-safe lazy init."""
    global _singleton
    if _singleton is not None:
        return _singleton
    with _singleton_lock:
        if _singleton is None:
            _singleton = load_library(path)
    return _singleton


def reset_library_singleton() -> None:
    """Test utility — forces the next `get_library()` to re-read YAML."""
    global _singleton
    with _singleton_lock:
        _singleton = None
