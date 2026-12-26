"""Background runner for per-mode reward authoring.

The user picks one mode of a composed reference on the Reference tab, or all
that are left, and asks for the reward; Claude writes each mode's two function
bodies and nothing else.
Mirrors `reward_jobs.py`'s `asyncio.to_thread` shape because the underlying
sculptor call is synchronous.

Everything about HOW a mode is authored — the stub twin, the graft, the
re-probes, the info-key gate — lives in `sculptor.mode_rewards.author_mode`,
which the `sculpt modes author` CLI calls too, and `author_modes`, which runs it
for several modes at the same time. This module is only the job wrapper:
resolve the graph, resolve the file, call it, write the result.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any, Awaitable, Callable

from backend.services.job_manager import Job

def _default_author_timeout_s() -> float:
    """Job budget that actually covers what `author_mode` can spend.

    `apply_prompt_edit` makes up to two attempts, and each attempt's HTTP
    ceiling now scales with the token ceiling (`edit._rewrite_http_timeout_s`)
    rather than being pinned at 240s. Authoring runs at `AUTHOR_MAX_TOKENS`
    (32000), so one attempt is ~480s and two are ~960s — the previous flat 900s
    would have aborted a legitimate second attempt.

    Derived rather than hardcoded so raising either ceiling can't silently
    outgrow this again. The 1.5x is SDK backoff between attempts.
    """
    try:
        from sculptor.edit import _rewrite_http_timeout_s
        from sculptor.mode_rewards import AUTHOR_MAX_TOKENS
    except Exception:  # noqa: BLE001 — sculptor missing/renamed: keep the job runnable
        return 1800.0
    return max(900.0, 2 * _rewrite_http_timeout_s(AUTHOR_MAX_TOKENS) * 1.5)


DEFAULT_MODE_AUTHOR_TIMEOUT_S = float(
    os.environ.get("RS_MODE_AUTHOR_TIMEOUT_S") or _default_author_timeout_s()
)


def run_mode_author_job(
    *,
    project_dir: Path,
    reward_path: Path,
    out_path: Path,
    clip_id: str,
    robot: str,
    mode: str | None,
    behavior_goal: str = "",
    mode_goal: str = "",
    mode_goals: dict[str, str] | None = None,
    mission: str = "",
    timeout_s: float | None = None,
) -> Callable[[Job, asyncio.Event], Awaitable[dict[str, Any]]]:
    """Return a job callable that authors one mode into `reward_path` and
    writes the result to `out_path`. With `mode_goals` (`{mode: mode_goal}`)
    it authors all of those at the same time instead, and writes one file.

    `out_path` is resolved by the route (not here) so the conflict check and
    the job agree on which file is about to be written.

    `mission` is the project's rendered world/goal brief, or "" when there is
    no authored world. Without it the model authoring a mode sees only the
    reference clip and can write nothing that mentions the course.
    """
    budget_s = timeout_s if timeout_s is not None else DEFAULT_MODE_AUTHOR_TIMEOUT_S
    label = f"mode {mode!r}"
    if mode_goals:
        label = f"modes {', '.join(mode_goals)}"
        # The first round runs together. After it, a mode may be written once
        # more, on its own.
        budget_s *= 1 + len(mode_goals)

    async def _runner(job: Job, cancel: asyncio.Event) -> dict[str, Any]:
        job.progress = 0.05
        job.message = f"authoring {label}"
        job.emit({"type": "log_line",
                  "text": f"[mode_author] start — {label} of {clip_id}"})

        loop = asyncio.get_running_loop()

        def _emit_from_worker(ev: dict[str, Any]) -> None:
            # sculptor's `on_event` fires from the to_thread worker; marshal
            # back to the job's loop so `emit` touches its asyncio.Queue on
            # the right thread.
            try:
                loop.call_soon_threadsafe(job.emit, ev)
            except RuntimeError:
                job.emit(ev)

        def _emit_or_stop(ev: dict[str, Any]) -> None:
            # Stop cannot interrupt a call Claude is already answering, but no
            # further call and no file may follow it.
            if cancel.is_set():
                raise RuntimeError("stopped")
            _emit_from_worker(ev)

        def _do_author() -> dict[str, Any]:
            _emit_from_worker({
                "type": "log_line",
                "text": "[mode_author] loading adapter + reward_contract"})
            from sculptor.adapters.base import load_adapter
            from sculptor.kg.store import SculptorKG
            from sculptor.mode_rewards import author_mode, author_modes
            from sculptor.modes import modes_from_composition
            from sculptor.reference import load_clip
            from sculptor.refs.library import clip_dir

            contract = load_adapter(project_dir / "config.toml").reward_contract()
            clip = load_clip(clip_dir(robot, clip_id) / "clip.npz")
            graph = modes_from_composition(clip, clip_id=clip_id)

            from backend.services import kg_store as kg_store_svc
            db_path = kg_store_svc.project_kg_db_path(project_dir)
            db_path.parent.mkdir(parents=True, exist_ok=True)
            _emit_from_worker({
                "type": "log_line",
                "text": (f"[mode_author] {len(graph.modes)} modes; delegating "
                         f"to Claude (KG grounding + validate + re-probe)")})

            with SculptorKG(db_path) as store:
                common = {
                    "source": reward_path.read_text(encoding="utf-8"),
                    "graph": graph, "contract": contract, "clip": clip,
                    "clip_id": clip_id, "behavior_goal": behavior_goal,
                    "kg_store": store, "mission": mission}
                if mode_goals:
                    result = author_modes(
                        goals=mode_goals, on_event=_emit_or_stop, **common)
                    _emit_or_stop({"type": "log_line",
                                   "text": f"[mode_author] saving {out_path.name}"})
                else:
                    result = author_mode(
                        mode=mode, mode_goal=mode_goal,
                        on_event=_emit_from_worker, **common)

            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(result["source"], encoding="utf-8")
            authored = result["authored"]
            pending = result["pending"]
            return {
                "mode": mode,
                "clip_id": clip_id,
                "path": str(out_path),
                "filename": out_path.name,
                "prompt": result.get("prompt"),
                "refused": result.get("refused", {}),
                "modes": [{"name": n, "authored": bool(ok)}
                          for n, ok in authored.items()],
                "pending": pending,
                "authored_count": len(authored) - len(pending),
                "mode_count": len(authored),
            }

        job.progress = 0.2
        out = await asyncio.wait_for(asyncio.to_thread(_do_author), budget_s)
        job.progress = 1.0
        done, total = out["authored_count"], out["mode_count"]
        job.message = f"{done}/{total} modes authored"
        if out["refused"]:
            job.message += f"; refused: {', '.join(out['refused'])}"
        written = ", ".join(m for m in mode_goals or [mode]
                            if m not in out["refused"])
        job.emit({"type": "log_line",
                  "text": f"[mode_author] {written}: authored -> "
                          f"{out['filename']} ({done}/{total} modes)"})
        return out

    return _runner
