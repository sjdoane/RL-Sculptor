"""Robot-library loader — the authoritative catalog of robots exposed to
the UI and the project-creation flow.

Data file: backend/data/robot_library.yml (committed; schema documented
inline at the top of the file).

Loader lifecycle:
  1. `get_library()` is a FastAPI dependency. First call parses the YAML,
     validates every entry, and caches a `RobotLibrary` singleton. The
     entries hold what the YAML *declares* and are never changed.
  2. The first request that needs a declared `mjlab_ready` robot starts a
     child Python in the background, which reads
     `mjlab.tasks.registry.list_tasks()`. No request waits for it here;
     creating a project does (see routes/projects.py).
  3. Robots whose `preconfigured_tasks` are not registered in the running
     mjlab are reported as `preview_only` with a note (the "D-guard"). So
     are all of them if `find_spec("mjlab")` is None.
  4. While the check runs, or after it failed, they are `preview_only` as
     well, but `mjlab_check` says that this is not a finding.

Why lazy instead of eager-at-startup, and why a child: the mjlab import
loads torch and mujoco_warp (5 s with a warm disk cache, over a minute
right after an install). Doing that work at FastAPI startup would blow the
3 s cold-start budget (MJLAB_PIVOT_DESIGN §7).
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import Future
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
    # Populated by the D-guard if demoted at runtime.
    demote_note: Optional[str] = None
    # Why a declared `mjlab_ready` robot is not known to be trainable: the
    # check of the installed mjlab is still "running", or it "failed".
    mjlab_check: Optional[Literal["running", "failed"]] = None


@dataclass
class RobotLibrary:
    """In-memory catalog of what robot_library.yml declares. Read robots
    through `list_robots` / `get_robot`: they apply the D-guard."""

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
        registry = mjlab_registry()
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
        if entry is None or entry.training_support != "mjlab_ready":
            return entry  # nothing to check
        return _apply_d_guard(entry, mjlab_registry())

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
    """What is known about the tasks of the installed mjlab."""

    tasks: frozenset[str] = frozenset()
    # Set while `tasks` proves nothing; see RobotEntry.mjlab_check.
    check: Optional[Literal["running", "failed"]] = None
    # Why there are no tasks, when there is something to say.
    note: Optional[str] = None


def _apply_d_guard(entry: RobotEntry, registry: MjlabRegistry) -> RobotEntry:
    """`entry` with the training support that `registry` proves."""
    if entry.training_support != "mjlab_ready":
        return entry
    valid = [t for t in entry.preconfigured_tasks if t.task_id in registry.tasks]
    if not valid:
        return replace(
            entry,
            training_support="preview_only",
            preconfigured_tasks=[],
            mjlab_check=registry.check,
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
            entry,
            preconfigured_tasks=valid,
            demote_note=f"Dropped unregistered tasks: {dropped}",
        )
    return entry


_RUNNING = MjlabRegistry(
    check="running", note="The installed mjlab is still being checked.",
)
# Pause before each try and its time limit, in seconds. The first import after
# an install has taken 103 s, so a later try gets more time than the first.
# Only a child that was cut short gets another try.
_CHECK_TRIES = ((0.0, 60.0), (5.0, 120.0), (15.0, 240.0))
# How long creating a project waits for a running check.
_CHECK_WAIT_S = 60.0

_check_lock = threading.Lock()
_check: Optional[Future[MjlabRegistry]] = None  # one per backend process


def _mjlab_check(again: bool = False) -> Future[MjlabRegistry]:
    """The check of the installed mjlab. The first call starts it in the
    background; `again` repeats it if it failed."""
    global _check
    with _check_lock:
        if _check is None or (again and _check.done() and _check.result().check):
            check: Future[MjlabRegistry] = Future()
            if importlib.util.find_spec("mjlab") is None:
                check.set_result(MjlabRegistry(
                    note="mjlab task registry unavailable; treat as preview-only",
                ))
            else:
                threading.Thread(
                    target=_run_mjlab_check, args=(check,),
                    name="mjlab-check", daemon=True,
                ).start()
            _check = check
        return _check


def mjlab_registry(again: bool = False) -> MjlabRegistry:
    """What is known right now, without waiting."""
    check = _mjlab_check(again)
    return check.result() if check.done() else _RUNNING


async def wait_for_mjlab_check() -> None:
    """Return when the check is over, or after `_CHECK_WAIT_S`."""
    await asyncio.wait(
        [asyncio.wrap_future(_mjlab_check())], timeout=_CHECK_WAIT_S,
    )


def _run_mjlab_check(check: Future[MjlabRegistry]) -> None:
    reason = ""
    for pause, timeout in _CHECK_TRIES:
        time.sleep(pause)
        try:
            tasks = _fetch_mjlab_tasks(timeout)
        except Exception as e:  # noqa: BLE001 — any failure proves nothing
            reason = str(e)
            log.warning("D-guard: mjlab task fetch failed: %s", reason)
            if not isinstance(e, (TimeoutError, InterruptedError)):
                break  # the import would fail again
        else:
            check.set_result(MjlabRegistry(tasks=tasks))
            return
    check.set_result(MjlabRegistry(
        check="failed",
        note=(
            f"The installed mjlab could not be checked ({reason}). Once that "
            f"is fixed, check again in the robot library."
        ),
    ))


def _fetch_mjlab_tasks(timeout: float) -> frozenset[str]:
    """Subprocess-query `mjlab.tasks.registry.list_tasks()`. Raises with the
    reason if there is no usable answer: TimeoutError or InterruptedError if
    the child was cut short, RuntimeError if it ended by itself.

    Subprocess-isolated to preserve the sculptor_bridge lazy-import rule
    (MJLAB_PIVOT_DESIGN §7).
    """
    script = (
        # Only the backend holds the other end of stdin, so it closes when the
        # backend is gone, however that died. The child must not outlive it.
        "import os, threading; threading.Thread("
        "target=lambda: (os.read(0, 1), os._exit(1)), daemon=True).start(); "
        "from mjlab.tasks.registry import list_tasks; "
        "import json; print(json.dumps(sorted(list_tasks())))"
    )
    stdin, held_open = os.pipe()
    try:
        result = subprocess.run(
            [sys.executable, "-c", script], stdin=stdin,
            capture_output=True, text=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        raise TimeoutError(f"the import took longer than {timeout:.0f} s") from None
    finally:
        os.close(stdin)
        os.close(held_open)
    if result.returncode < 0:
        raise InterruptedError(f"the import was killed by signal {-result.returncode}")
    if result.returncode != 0:
        log.warning("D-guard: stderr of the child: %s", result.stderr[-400:])
        last = result.stderr.strip().rpartition("\n")[2][-200:]
        raise RuntimeError(last or f"exit code {result.returncode}")
    try:
        tasks = json.loads(result.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        tasks = None
    if not isinstance(tasks, list) or not all(isinstance(t, str) for t in tasks):
        raise RuntimeError("the import printed no task list")
    return frozenset(tasks)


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
