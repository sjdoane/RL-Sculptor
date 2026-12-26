"""§Ship 35: per-project storage for auto-generated objective metrics.

Metrics live at `<project>/metrics/<id>/{metric.py, meta.json}`. This
module allocates ids, drives generation/calibration via sculptor_bridge
(the only sculptor entry point), and shapes the summaries the UI shows.
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Optional

from backend.services import sculptor_bridge

#: §round-6: serialize the calibration meta.json read-check-write across threads (the
#: live calibration runs in an asyncio.to_thread worker; run_manager re-stamps on
#: timeout; the explicit calibrate-route may run concurrently) so a token check and the
#: dependent write are ATOMIC — no lost-update can resurrect calibrated=true behind an
#: observe-only verdict. Coarse single lock: every guarded section is fast file I/O.
_META_LOCK = threading.RLock()


def _atomic_write_json(path: Path, rec: dict) -> None:
    """Write `rec` to `path` atomically (tmp + os.replace) so a crash/concurrent reader
    never sees a partial file (the root cause behind the 'corrupt meta clobbers the
    record' class). Best-effort cleanup of the tmp file."""
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(rec, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def _metrics_root(project_dir: Path) -> Path:
    return Path(project_dir) / "metrics"


# ── §Ship 40: live generation-progress sidecar (atomic; polled by the UI) ──
def _progress_path(project_dir: Path) -> Path:
    return _metrics_root(project_dir) / ".gen_progress.json"


def write_progress(project_dir: Path, data: dict[str, Any]) -> None:
    """Atomically write the generation-progress sidecar (tmp + rename) so a
    poll never reads a half-written file. Best-effort — never raises."""
    try:
        p = _progress_path(project_dir)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, default=str), encoding="utf-8")
        tmp.replace(p)
    except Exception:  # noqa: BLE001 — progress is advisory
        pass


def read_progress(project_dir: Path) -> dict[str, Any]:
    """Read the generation-progress sidecar; absent/unreadable → inactive."""
    try:
        d = json.loads(_progress_path(project_dir).read_text(encoding="utf-8"))
        if isinstance(d, dict):
            return d
    except Exception:  # noqa: BLE001
        pass
    return {"active": False}


def clear_progress(project_dir: Path) -> None:
    write_progress(project_dir, {"active": False})


def _next_id(root: Path) -> str:
    """Allocate the next gen_NNN id, claiming its directory ATOMICALLY
    (mkdir exist_ok=False) so two concurrent generates can't collide on
    the same id (Ship 35 review)."""
    root.mkdir(parents=True, exist_ok=True)
    n = 1 + max(
        (int(p.name[4:]) for p in root.iterdir()
         if p.is_dir() and p.name.startswith("gen_") and p.name[4:].isdigit()),
        default=0,
    )
    while True:
        gid = f"gen_{n:03d}"
        try:
            (root / gid).mkdir(exist_ok=False)
            return gid
        except FileExistsError:
            n += 1


def _summary(gid: str, rec: dict) -> dict[str, Any]:
    validation = rec.get("validation") or {}
    return {
        "id": gid,
        "behavior_goal": rec.get("behavior_goal"),
        "accepted": bool(rec.get("accepted")),
        "validation_passed": bool(rec.get("validation_passed")),
        "calibrated": bool(rec.get("calibrated", False)),
        "review": rec.get("review"),
        "gates": validation.get("gates"),
        "reasons": validation.get("reasons"),
        "archetype_scores": validation.get("archetype_scores"),
        "validator_basis": rec.get("validator_basis"),
        "abstract_objective_program": validation.get("abstract_objective_program"),
        "channel_catalog_hash": rec.get("channel_catalog_hash"),
        # §Ship 50: L1 axiom per-layer breakdown (for the UI evidence line +
        # the Ship-52 trust score). None for pre-Ship-50 records.
        "axioms": validation.get("axioms"),
        "calibration": rec.get("calibration"),
        # §best-of-N: how many candidates were sampled + which one won (with its
        # offline discrimination), so the UI can show "selected 2/3 (disc 1.83)".
        # None / 1 for the single-shot path (the byte-identical default).
        "n_candidates": rec.get("n_candidates"),
        "selected_candidate": rec.get("selected_candidate"),
        "candidates": rec.get("candidates"),
        # §Ship 51: "builtin" | "task_derived" so the UI can show the right card.
        "calibration_method": rec.get("calibration_method"),
        # §Ship 52: standardized trust score + per-layer breakdown.
        "trust": rec.get("trust"),
        "source": rec.get("source"),
        "recorded_at": rec.get("recorded_at"),
    }


def generate(
    project_dir: Path, behavior_goal: str, *,
    robot_hint: Optional[str] = None, review: bool = True,
    n_candidates: int = 1, on_event=None,
) -> dict[str, Any]:
    """Generate + validate + review a metric; persist under a fresh id.
    §Ship 40: `on_event` streams pipeline progress to the caller.
    §best-of-N: `n_candidates` >1 samples N candidates and keeps the most
    discriminating valid one (default 1 → single-shot-with-retry)."""
    # A promoted World is part of the objective contract, not merely scene
    # decoration.  Its metric-only task channels are the strongest available
    # validator substrate when the prompt has no stored demonstration.  The
    # loader is fail-closed once a selection exists, so a corrupt/stale catalog
    # can never silently downgrade generation to a generic no-world metric.
    channel_catalog = sculptor_bridge.load_project_channel_catalog(project_dir)
    root = _metrics_root(project_dir)
    gid = _next_id(root)
    rec = sculptor_bridge.generate_objective_metric(
        behavior_goal, root / gid, robot_hint=robot_hint, review=review,
        n_candidates=n_candidates, on_event=on_event,
        channel_catalog=channel_catalog)
    rec["id"] = gid
    # Re-stamp meta.json with the id so list/calibrate can find it. Atomic write so a
    # concurrent reader never sees a partial file (§round-7).
    meta = root / gid / "meta.json"
    try:
        _atomic_write_json(meta, rec)
    except Exception:  # noqa: BLE001 — meta is best-effort; rec already returned
        pass
    return _summary(gid, rec)


def list_metrics(project_dir: Path) -> list[dict[str, Any]]:
    root = _metrics_root(project_dir)
    if not root.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for d in sorted(root.iterdir()):
        meta = d / "meta.json"
        if d.is_dir() and meta.is_file():
            try:
                out.append(_summary(d.name, json.loads(meta.read_text(encoding="utf-8"))))
            except Exception:  # noqa: BLE001 — skip a corrupt record
                continue
    return out


def calibrate(project_dir: Path, gid: str, builtin_name: str) -> dict[str, Any]:
    """Calibrate a stored metric against a built-in ground truth and
    persist `calibrated` + the calibration record into its meta.json."""
    d = _metrics_root(project_dir) / gid
    metric_py = d / "metric.py"
    meta = d / "meta.json"
    if not metric_py.is_file() or not meta.is_file():
        raise FileNotFoundError(f"generated metric {gid!r} not found")
    # A goal to walk backward is calibrated on a ladder that walks backward.
    validation = json.loads(meta.read_text(encoding="utf-8")).get("validation") or {}
    backward = (
        {"walk_axis": "-x"} if validation.get("walk_axis") == "-x" else {})
    cal = sculptor_bridge.calibrate_objective_metric(
        metric_py, builtin_name, **backward)
    # §round-7: read-modify-write under _META_LOCK + atomic, like the task-derived path,
    # so a concurrent supersede / task-derived write on the same gid can't be lost (or
    # leave a torn meta). The slow calibrate_objective_metric call stays outside the lock.
    with _META_LOCK:
        rec = json.loads(meta.read_text(encoding="utf-8"))
        # §Ship 52: unified grant (byte-identical here) + standardized trust score.
        fin = sculptor_bridge.finalize_calibration(cal, rec.get("validation"))
        rec["calibrated"] = fin["calibrated"]
        rec["calibration"] = cal
        rec["calibration_method"] = "builtin"
        rec["trust"] = fin["trust"]
        _atomic_write_json(meta, rec)
    return _summary(gid, rec)


def stamp_cal_token(project_dir: Path, gid: str) -> Optional[str]:
    """§round-5/6: write a fresh calibration token into the metric's meta.json and return
    it. The LIVE launch path stamps a token BEFORE its timeout-bounded, un-cancellable
    (asyncio.to_thread) task-derived calibration and passes it as `expect_token`; on
    TIMEOUT it calls `supersede_calibration` to INVALIDATE the orphaned worker thread.

    Returns the token, or None when it could NOT be persisted (absent metric, corrupt
    meta, or a write failure) — None genuinely DISABLES the guard (the caller passes
    `expect_token=None` → unconditional persist), which is correct: a guard whose token
    isn't on disk would otherwise force a spurious mismatch and drop a genuine grant
    (round-6). A PRESENT-but-unreadable meta is left UNTOUCHED (never clobbered)."""
    meta = _metrics_root(project_dir) / gid / "meta.json"
    if not meta.is_file():
        return None                                   # nothing to stamp → guard disabled
    with _META_LOCK:
        try:
            rec = json.loads(meta.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 — present-but-corrupt: do NOT overwrite the record
            return None
        token = f"{gid}:{time.time_ns()}"
        rec["cal_token"] = token
        try:
            _atomic_write_json(meta, rec)
        except Exception:  # noqa: BLE001 — write failed → guard disabled (return None)
            return None
        return token


def supersede_calibration(project_dir: Path, gid: str) -> None:
    """§round-6: on a live calibration TIMEOUT, atomically (a) force `calibrated=false`
    and (b) re-stamp the token, so a still-running orphan thread that finishes late both
    fails its token re-check AND cannot leave a grant behind the surfaced observe-only
    verdict (even if it wrote calibrated=true in a lost-update race, this overwrites it).
    Never raises (best-effort)."""
    meta = _metrics_root(project_dir) / gid / "meta.json"
    if not meta.is_file():
        return
    with _META_LOCK:
        try:
            rec = json.loads(meta.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 — corrupt: leave untouched
            return
        rec["calibrated"] = False
        rec["cal_token"] = f"{gid}:{time.time_ns()}"
        try:
            _atomic_write_json(meta, rec)
        except Exception:  # noqa: BLE001
            pass


def calibrate_task_derived(
    project_dir: Path, gid: str, behavior_goal: str,
    robot_hint: Optional[str] = None, *, client=None, adversarial: bool = False,
    expect_token: Optional[str] = None, require_token: bool = False,
) -> dict[str, Any]:
    """§Ship 51: calibrate a stored metric against K independently-authored
    competence ladders (the novel-task path) and persist `calibrated` + the
    full per-source provenance into its meta.json. The grant flips at the SAME
    point as the built-in path; `steer_allowed` is untouched.
    §Ship 53: `adversarial` adds the L3 gaming-archetype gate (flag-gated).
    §round-5/6/7: the token guard. `require_token` (set True by the live, orphan-prone
    launch path) makes the grant persist ONLY if `expect_token` is non-None AND still
    matches the on-disk `cal_token` — so a stamp-write failure (token None) FAILS CLOSED
    (skip persist), never resurrecting a grant behind a surfaced observe-only verdict
    (round-7: overloading None as 'disable the guard' was a false-grant hole). The
    synchronous calibrate-route keeps `require_token=False` → unconditional persist (no
    orphan). The token re-check + write are atomic under `_META_LOCK` against a FRESH read
    (round-6 TOCTOU)."""
    d = _metrics_root(project_dir) / gid
    metric_py = d / "metric.py"
    meta = d / "meta.json"
    if not metric_py.is_file() or not meta.is_file():
        raise FileNotFoundError(f"generated metric {gid!r} not found")
    # `validation` is fixed at acceptance — read it before the slow (≈minute) calibration.
    validation = json.loads(meta.read_text(encoding="utf-8")).get("validation")
    cal = sculptor_bridge.calibrate_task_derived_metric(
        metric_py, behavior_goal, robot_hint, client=client, adversarial=adversarial)
    # §Ship 52: unified grant + standardized trust score (same shape as builtin).
    fin = sculptor_bridge.finalize_calibration(cal, validation)
    # ATOMIC token re-check + write: re-read meta UNDER the lock, only persist if the
    # token still matches, then write — so a concurrent supersede/re-stamp cannot be lost.
    with _META_LOCK:
        rec = json.loads(meta.read_text(encoding="utf-8"))
        if require_token and (expect_token is None
                              or rec.get("cal_token") != expect_token):
            # Live path: a missing/superseded token FAILS CLOSED (no grant) — the
            # surfaced observe-only verdict stays authoritative.
            return _summary(gid, rec)
        rec["calibrated"] = fin["calibrated"]
        rec["calibration"] = cal
        rec["calibration_method"] = "task_derived"
        rec["trust"] = fin["trust"]
        _atomic_write_json(meta, rec)
    return _summary(gid, rec)
