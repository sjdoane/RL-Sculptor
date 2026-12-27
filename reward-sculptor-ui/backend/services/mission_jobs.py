"""Background runners for mission jobs (Ship 18a).

Two job kinds, two strategies (per Ship 18a plan-review):

  * `mission_decompose` — IN-PROCESS via `asyncio.to_thread`.
    Decompose is a single Claude call + pydantic validation
    (~30-90s); subprocess fork buys nothing here. The async wrap
    keeps the event loop unblocked.

  * `mission_execute` — SUBPROCESS via `sculpt mission-run ...`.
    Mission execution chains N stages (each a sculpt_run subprocess)
    spanning hours. Subprocess isolation matches the proven
    `sculpt_run` pattern: kill semantics, log durability, GPU
    process isolation.

Both runners' output is tee'd into `job.events`:
  - `mission_decompose`: emits {`mission_decompose_started`, `...
    completed`, `... errored`} from inside this process.
  - `mission_execute`: parses `[SCULPT-EVENT] {...}` markers from
    the subprocess stdout (mirrors run_manager's stream pattern).
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

# Eager sculptor import: same rationale as kg_jobs.py — `.env` must
# load before any Anthropic-key check downstream.
import sculptor  # noqa: F401

from backend.services import mission_store
from backend.services.job_manager import Job, JobManager


# Stdout marker the sculpt CLI uses for structured events.
_EVENT_TAG = "[SCULPT-EVENT]"

# §Ship 21e: guard for stage_name before it's used to build a path.
import re as _re
_SAFE_STAGE_NAME = _re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")

# §Ship 21: stage lifecycle event types. The streamer creates a child
# Job (kind="mission_stage_run") on `stage_started`; tee's iter_*
# events to it; closes it on a stage-terminal event.
_STAGE_OPEN_EVENT = "stage_started"
_STAGE_CLOSE_EVENTS = frozenset({
    "stage_succeeded",
    "stage_failed",
    "stage_skipped",
})
# Events emitted from inside the per-stage sculpt_run subprocess that
# the parent's streamer sees AFTER `stage_started` and BEFORE the
# stage-close event. These get tee'd to the active child Job's event
# stream so the Runs tab's existing iter timeline / metric chart /
# log viewer machinery renders the stage exactly like a top-level
# sculpt_run.
_STAGE_TEE_EVENTS = frozenset({
    "iter_started",
    "iter_completed",
    "iter_progress",
    # §Ship 34: per-iter objective fitness + best-by-fitness selection,
    # so a fitness-guided stage shows its fitness in the Runs tab.
    "iter_fitness",
    "best_reward_selected",
    "iter_rolled_out",
    "iter_diagnosed",
    "rollout_done",
    "stage_warm_start_resolved",
    "warm_start_skipped",
    "stage_warm_start_chosen",
    "stage_scaffolded",
    "stage_v1_materialized",
    "stage_completed_training",
    "stage_criterion_evaluated",
    "stage_extension_skipped",
    "stage_extension_exhausted",
    "stage_extended",
    "stage_skill_published",
    "stage_skill_publish_skipped",
    "skill_warm_start_skipped",
    "feedback_read_degraded",
    "stage_redecomposition_started",
    "stage_redecomposed",
    "redecomposition_skipped",
    "stage_redecomposition_failed",
})


def admit_mission_references_for_target(
    project_dir: Path,
    mission: Any,
) -> tuple[str | None, dict[str, Any], dict[str, Any] | None]:
    """Re-admit every runnable reference against the current target.

    A Tier-D certificate proves one donor execution boundary. It does not
    authorize every project that happens to use the same robot slug. This
    helper is shared by the HTTP enqueue boundary and the worker boundary so
    both rebuild the exact project robot and policy contract from disk before
    comparing each attached reference. A mission with no runnable attached
    references stays independent of the reference subsystem.
    """
    runnable_with_reference = any(
        getattr(stage, "status", "pending") in ("pending", "training")
        and bool(getattr(stage, "reference_clip_id", None))
        for stage in getattr(mission, "stages", ())
    )
    if not runnable_with_reference:
        return None, {}, None

    from backend.services.project_robot import resolve_project_reference_robot
    from sculptor.policy_contract import (
        build_project_policy_contract,
        contract_fingerprint,
    )
    from sculptor.refs.track import (
        TierDAdmissionError,
        require_mission_tierd_admissions,
        require_tierd_target_compatibility,
    )

    try:
        target_robot = resolve_project_reference_robot(project_dir)
        target_policy_contract = build_project_policy_contract(project_dir)
    except Exception as exc:  # noqa: BLE001 - normalize target resolution
        raise TierDAdmissionError(
            "cannot resolve the mission target execution boundary: "
            f"{type(exc).__name__}: {exc}"
        ) from exc

    admitted = require_mission_tierd_admissions(
        mission,
        expected_robot=target_robot,
    )
    for certificate in admitted.values():
        require_tierd_target_compatibility(
            certificate,
            project_dir,
            target_robot=target_robot,
            target_policy_contract=target_policy_contract,
        )
    return target_robot, admitted, {
        "schema": 1,
        "target_robot": target_robot,
        "policy_contract_sha256": contract_fingerprint(
            target_policy_contract,
        ),
    }


def _save_plan(mission: Any, mission_dir: Path) -> None:
    """Write mission.json in one step, so a failed write (full disk) leaves
    the earlier plan, or none, instead of half a file."""
    from sculptor.mission import save_mission

    new = save_mission(mission, mission_dir / ".mission-new.json")
    new.replace(mission_dir / mission_store.MISSION_JSON_NAME)


# ── In-process decompose ─────────────────────────────────────────────
def run_mission_decompose_job(
    *,
    project_dir: Path,
    project_slug: str,
    goal: str,
    mission_slug: str,
    no_kg: bool = False,
    run_defaults: Optional[dict[str, Any]] = None,
    gen_stage_metrics: bool = True,
    stage_metric_candidates: int = 1,
) -> Callable[[Job, asyncio.Event], Awaitable[dict[str, Any]]]:
    """Async runner that calls `sculptor.decompose.decompose_task` and
    persists the resulting mission to `<project_dir>/.missions/
    <mission_slug>/mission.json`. In-process via `asyncio.to_thread`.

    Args
    ----
    project_dir : project root with `config.toml`.
    project_slug : for event payload routing.
    goal : NL behavior goal.
    mission_slug : pre-resolved unique slug (caller derived via
        `mission_store.derive_unique_mission_slug`).
    no_kg : skip KG context to Claude (faster, less grounded).
    gen_stage_metrics : §MISSION_METRIC_GRANULARITY — after decompose,
        generate one trust-gated objective metric per stage from the
        stage's own goal text (default ON). Rejected generations leave
        the stage on the mission-level metric fallback.
    stage_metric_candidates : §MISSION_RUN_PARITY — best-of-N candidates
        sampled per stage metric (1 = single-shot-with-retry). Forwarded
        to `generate_stage_metrics(n_candidates=...)`. Only used when
        `gen_stage_metrics` is True.
    run_defaults : §Ship 21a — optional run-time defaults set up
        front via the NewMissionDialog Advanced tab. Persisted on the
        Mission so RunMissionDialog can pre-fill when the user later
        clicks Run mission. Validated by the route layer against
        RunMissionRequest's pydantic shape before reaching here.
    """

    async def _runner(job: Job, cancel: asyncio.Event) -> dict[str, Any]:
        job.progress = 0.05
        job.message = f"decomposing into stages (mission_slug={mission_slug})"
        job.emit({
            "type": "mission_decompose_started",
            "mission_slug": mission_slug,
            "project_slug": project_slug,
            "goal": goal,
        })

        def _do_decompose() -> dict[str, Any]:
            from sculptor.adapters.base import load_adapter
            from sculptor.decompose import decompose_task
            from sculptor.kg.store import SculptorKG
            from sculptor.llm import set_llm_log_dir

            config_path = project_dir / "config.toml"
            if not config_path.is_file():
                raise FileNotFoundError(
                    f"{config_path} not found — is this a sculpt project?"
                )

            adapter = load_adapter(config_path)
            reward_contract = adapter.reward_contract()

            # §llm provenance: archive decompose calls to the mission dir.
            _md = mission_store.mission_dir(project_dir, mission_slug)
            _md.mkdir(parents=True, exist_ok=True)
            set_llm_log_dir(_md)

            kg_store = None if no_kg else SculptorKG()
            try:
                target_project = None
                target_robot = None
                target_policy_contract = None
                try:
                    from backend.services.project_robot import (
                        resolve_project_reference_robot,
                    )
                    from sculptor.policy_contract import (
                        build_project_policy_contract,
                    )

                    target_robot = resolve_project_reference_robot(project_dir)
                    target_policy_contract = build_project_policy_contract(
                        project_dir,
                    )
                    target_project = project_dir
                except Exception as exc:  # noqa: BLE001 - candidate-only
                    job.emit({
                        "type": "mission_reference_candidates_only",
                        "mission_slug": mission_slug,
                        "reason": (
                            "target execution boundary unavailable: "
                            f"{type(exc).__name__}: {exc}"
                        ),
                    })
                mission = decompose_task(
                    goal,
                    reward_contract,
                    kg_store=kg_store,
                    robot_hint=target_robot,
                    target_project=target_project,
                    target_robot=target_robot,
                    target_policy_contract=target_policy_contract,
                )
            finally:
                if kg_store is not None:
                    kg_store.close()

            if cancel.is_set():
                # Stopped while the model was answering. The name is free
                # again and may already belong to a newer plan.
                return {}

            md = mission_store.mission_dir(project_dir, mission_slug)
            mission.mission_dir = str(md.resolve())
            # §Ship 21a: persist run_defaults on the Mission BEFORE
            # save so the first GET /missions/{slug} after decompose
            # completes already includes them.
            if run_defaults:
                mission.run_defaults = dict(run_defaults)
            _save_plan(mission, md)
            return {
                "mission_slug": mission_slug,
                "n_stages": len(mission.stages),
                "mission_dir": str(md.resolve()),
                "decomposition_rationale": mission.decomposition_rationale,
            }

        def _do_stage_metrics() -> dict[str, Any]:
            # §MISSION_METRIC_GRANULARITY: second phase — one trust-gated
            # metric per stage. Loads the just-saved mission so this phase
            # is independent of the decompose closure's locals.
            from sculptor.adapters.base import load_adapter
            from sculptor.llm import set_llm_log_dir
            from sculptor.mission import load_mission
            from sculptor.mission_metrics import generate_stage_metrics
            from sculptor.world.channels import load_project_channel_catalog

            md = mission_store.mission_dir(project_dir, mission_slug)
            mission = load_mission(md)
            adapter = load_adapter(project_dir / "config.toml")
            set_llm_log_dir(md)  # provenance for the metric-gen calls

            # §MISSION_RUN_PARITY: forward the per-stage metric-gen events
            # (stage_metric_gen_started/accepted/rejected/failed) to the
            # mission WS so the live feed shows each stage's metric being
            # built + trust-gated. ONLY typed events pass — the low-level
            # generate_objective_metric progress dicts carry no `type`
            # (pipeline stage names, not mission stages) and would flood
            # the feed, so they're dropped. Mirrors the thread-safe
            # `job.emit` use in the subprocess streamer below; never raises.
            def _emit_metric_ev(ev: dict[str, Any]) -> None:
                try:
                    if isinstance(ev, dict) and ev.get("type"):
                        job.emit({**ev, "mission_slug": mission_slug})
                except Exception:  # noqa: BLE001 — progress is advisory
                    pass

            report = generate_stage_metrics(
                mission, robot_hint=getattr(adapter, "task_id", None),
                n_candidates=stage_metric_candidates,
                on_event=_emit_metric_ev,
                channel_catalog=load_project_channel_catalog(project_dir))
            _save_plan(mission, md)
            return report

        try:
            result = await asyncio.to_thread(_do_decompose)
        except Exception as e:  # noqa: BLE001
            job.emit({
                "type": "mission_decompose_errored",
                "mission_slug": mission_slug,
                "error_kind": type(e).__name__,
                "error": str(e),
            })
            # Re-raise so the JobManager marks the job errored with
            # this exception's text in `job.error`.
            raise

        if gen_stage_metrics:
            job.progress = 0.6
            job.message = (
                f"generating per-stage metrics "
                f"({result['n_stages']} stages)")
            job.emit({
                "type": "mission_stage_metrics_started",
                "mission_slug": mission_slug,
                "n_stages": result["n_stages"],
            })
            try:
                sm_report = await asyncio.to_thread(_do_stage_metrics)
            except Exception as e:  # noqa: BLE001 — metrics are enhancement;
                # the decomposed mission is already saved and runnable on
                # the mission-level fallback. Report, don't fail the job.
                sm_report = {"generated": [], "rejected": [],
                             "skipped": [], "error": str(e)}
            result["stage_metrics"] = sm_report
            job.emit({
                "type": "mission_stage_metrics_completed",
                "mission_slug": mission_slug,
                **{k: sm_report.get(k) for k in
                   ("generated", "rejected", "skipped", "error")},
            })

        job.progress = 1.0
        job.message = (
            f"decomposed into {result['n_stages']} stages"
        )
        job.emit({
            "type": "mission_decompose_completed",
            **result,
        })
        return result

    return _runner


# ── Subprocess execute ───────────────────────────────────────────────
def _build_mission_run_flags(
    run_kwargs: dict[str, Any], project_dir: Path,
) -> list[str]:
    """Translate the RunMissionRequest body into `sculpt mission-run`
    CLI flags. Skips fields whose value is None (defer to typer's
    Option default) and skips False booleans (typer interprets the
    flag as ON when present). Ship 19d.
    """
    flags: list[str] = []
    int_flags = [
        ("iterations_override", "--iterations-override"),
        ("steps_per_iter", "--steps-per-iter"),
        ("seed", "--seed"),
        ("criterion_stability_window", "--criterion-stability-window"),
        ("max_extensions_per_stage", "--max-extensions-per-stage"),
        # §MISSION_RUN_PARITY: per-launch knobs mirrored from NewRunDialog.
        # Flag names MUST match sculptor/cli.py::mission_run_cli's Options.
        ("edit_candidates", "--edit-candidates"),
        ("rollout_episodes", "--rollout-episodes"),
        ("max_episode_steps", "--max-episode-steps"),
        ("render_width", "--render-width"),
        ("render_height", "--render-height"),
        ("fitness_patience", "--fitness-patience"),
        ("num_envs_override", "--num-envs"),
    ]
    for key, flag in int_flags:
        v = run_kwargs.get(key)
        if v is not None:
            flags += [flag, str(int(v))]
    float_flags = [
        ("extension_factor", "--extension-factor"),
        ("extension_improvement_threshold",
         "--extension-improvement-threshold"),
        ("playback_speed", "--playback-speed"),
    ]
    for key, flag in float_flags:
        v = run_kwargs.get(key)
        if v is not None:
            flags += [flag, str(float(v))]
    # §MISSION_RUN_PARITY: string device override (mjlab). Skip blanks so
    # an empty string doesn't shadow the stage's inherited device.
    device_override = run_kwargs.get("device_override")
    if device_override not in (None, ""):
        flags += ["--device", str(device_override)]
    bool_flags = [
        ("early_stop_on_criterion", "--early-stop-on-criterion"),
        ("extend_on_improvement", "--extend-on-improvement"),
    ]
    for key, flag in bool_flags:
        if run_kwargs.get(key) is True:
            flags.append(flag)
    # §Ship 34/35: fitness-in-the-loop. A generated "gen:<id>" ref must be
    # RESOLVED to the project's metric.py path (the CLI can't load a
    # "gen:" string) — without this, a mission with a generated metric
    # crashes (Ship 35 review CRITICAL). Built-in names pass through.
    fitness_metric = run_kwargs.get("fitness_metric")
    if fitness_metric:
        from backend.services.run_manager import (
            _resolve_fitness_metric, steer_allowed,
        )

        resolved = _resolve_fitness_metric(project_dir, str(fitness_metric))
        if resolved is not None:
            flags += ["--fitness-metric", resolved]
            mode = run_kwargs.get("fitness_mode")
            # Downgrade steer→observe for an uncalibrated generated metric.
            if mode == "steer" and not steer_allowed(project_dir, str(fitness_metric)):
                mode = "observe"
            if mode in ("observe", "steer"):
                flags += ["--fitness-mode", str(mode)]
    return flags


def run_mission_execute_job(
    *,
    project_dir: Path,
    project_slug: str,
    mission_slug: str,
    run_kwargs: Optional[dict[str, Any]] = None,
    job_manager: Optional[JobManager] = None,
    reference_target_receipt: Optional[dict[str, Any]] = None,
) -> Callable[[Job, asyncio.Event], Awaitable[dict[str, Any]]]:
    """Async runner that spawns `sculpt mission-run` as a subprocess
    and streams its `[SCULPT-EVENT]` markers into `job.events`.
    Mirrors run_manager's pattern but doesn't need the heavy
    filesystem watcher / heartbeat — mission events are dense enough
    that stdout is the canonical event stream.

    §Ship-19d `run_kwargs` (optional) — translated into CLI flags
    for `sculpt mission-run` so the UI's RunMissionDialog can knob
    iterations / Goal A / Goal B without touching mission.json.
    """
    extra_flags = _build_mission_run_flags(run_kwargs or {}, project_dir)

    async def _runner(job: Job, cancel: asyncio.Event) -> dict[str, Any]:
        job.progress = 0.0
        job.message = f"running mission {mission_slug}"
        job.emit({
            "type": "mission_execute_started",
            "mission_slug": mission_slug,
            "project_slug": project_slug,
            "run_kwargs": dict(run_kwargs or {}),
        })

        # Worker-boundary recheck: the request handler's successful admission
        # is not transferable across the queue delay.  Re-read mission state
        # and the exact clip/certificate/rollout bytes before creating any
        # training subprocess.
        from sculptor.mission import load_mission
        from sculptor.refs.track import TierDAdmissionError

        md = mission_store.mission_dir(project_dir, mission_slug)
        try:
            mission = load_mission(md)
            target_robot, admitted, current_target_receipt = (
                admit_mission_references_for_target(
                    project_dir,
                    mission,
                )
            )
            if (
                reference_target_receipt is not None
                and current_target_receipt != reference_target_receipt
            ):
                raise TierDAdmissionError(
                    "mission target execution contract changed after queue "
                    f"(pinned {reference_target_receipt}, current "
                    f"{current_target_receipt})"
                )
        except TierDAdmissionError as exc:
            job.emit({
                "type": "mission_reference_admission_failed",
                "mission_slug": mission_slug,
                "error": str(exc),
            })
            raise RuntimeError(
                f"mission reference admission failed before spawn: {exc}"
            ) from exc
        if admitted:
            job.emit({
                "type": "mission_references_admitted",
                "mission_slug": mission_slug,
                "boundary": "mission_worker_entry",
                "target_robot": target_robot,
                "target_receipt": current_target_receipt,
                "stages": {
                    stage_name: {
                        "reference_robot": certificate.robot,
                        "reference_clip_id": certificate.clip_id,
                        "clip_sha256": certificate.clip_content_sha256,
                        "rollout_sha256": certificate.rollout_sha256,
                        "certificate_sha256": certificate.certificate_sha256,
                        "execution_contract_sha256": (
                            certificate.execution_contract_sha256
                        ),
                        "execution_boundary_sha256": (
                            certificate.execution_boundary_sha256
                        ),
                    }
                    for stage_name, certificate in admitted.items()
                },
            })

        # Build cmd. `sculpt` is a typer entry point; spawn via
        # `python -m sculptor.cli` so we don't depend on PATH having
        # the entry-point shim (works in `uv run`, `pip install`,
        # editable installs uniformly).
        cmd = [
            sys.executable, "-m", "sculptor.cli",
            "mission-run",
            str(project_dir.resolve()),
            mission_slug,
            *extra_flags,
        ]

        env = dict(os.environ)
        # Mirror runs.py: opt out of wandb prompts in mission-execute
        # subprocesses too — every stage spawns its own sculpt-run
        # subprocess inheriting this env.
        env.setdefault("WANDB_MODE", "disabled")
        # §Ship 23d: same remote-GPU env injection as run_manager —
        # mission stages train through the identical adapter seam.
        from backend.services.remote_settings import remote_env

        env.update(remote_env(project_dir.parent))

        # Per-job log file under the mission dir for durability.
        md.mkdir(parents=True, exist_ok=True)
        log_path = md / f"_execute_{job.job_id}.log"
        job.params["log_file"] = str(log_path)

        creationflags = 0
        if sys.platform == "win32":
            creationflags = subprocess.CREATE_NEW_PROCESS_GROUP  # type: ignore[attr-defined]

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=str(project_dir),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env=env,
            creationflags=creationflags,
        )
        job.params["pid"] = proc.pid

        killer = asyncio.create_task(_kill_on_cancel(proc, cancel))
        reader = asyncio.create_task(_stream_stdout(
            job, proc, log_path,
            job_manager=job_manager,
            project_slug=project_slug,
            mission_slug=mission_slug,
        ))

        rc = await proc.wait()
        cancel.set()
        for t in (reader, killer):
            t.cancel()
            try:
                await t
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass

        if rc == 0:
            job.emit({
                "type": "mission_execute_completed",
                "return_code": rc,
                "mission_slug": mission_slug,
            })
        else:
            job.status = "errored"
            job.error = f"sculpt mission-run exited with code {rc}"
            job.emit({
                "type": "mission_execute_errored",
                "return_code": rc,
                "mission_slug": mission_slug,
                "error": job.error,
            })

        return {
            "return_code": rc,
            "mission_slug": mission_slug,
            "log_file": str(log_path),
        }

    return _runner


# ── Subprocess plumbing (modeled on run_manager.py) ──────────────────
async def _stream_stdout(
    job: Job,
    proc: asyncio.subprocess.Process,
    log_path: Path,
    *,
    job_manager: Optional[JobManager] = None,
    project_slug: Optional[str] = None,
    mission_slug: Optional[str] = None,
) -> None:
    """Tee subprocess stdout into job.events: every line as `log_line`,
    plus parsed `[SCULPT-EVENT]` JSON as a typed event.

    §Ship 21: when `job_manager` is supplied, register a child
    `mission_stage_run` Job for each stage_started event seen so the
    stage appears as a first-class entry in /runs (with its own iter
    timeline, metric chart, log viewer). Tee subsequent iter_* + log
    events to that child until the stage closes.
    """
    assert proc.stdout is not None

    try:
        logf = log_path.open("a", encoding="utf-8", buffering=1)
    except OSError:
        logf = None

    # Active child Job for the currently-running stage, or None.
    active_stage_job: Optional[Job] = None

    def _close_active_stage(final_status: str, error_msg: Optional[str] = None) -> None:
        nonlocal active_stage_job
        if active_stage_job is None:
            return
        from datetime import datetime as _dt, timezone as _tz
        active_stage_job.status = final_status  # type: ignore[assignment]
        active_stage_job.ended_at = _dt.now(tz=_tz.utc)
        if error_msg is not None:
            active_stage_job.error = error_msg
        active_stage_job = None

    try:
        while True:
            raw = await proc.stdout.readline()
            if not raw:
                break
            text = raw.decode("utf-8", errors="replace").rstrip("\r\n")
            if logf is not None:
                try:
                    logf.write(text + "\n")
                except OSError:
                    pass
            log_event = {"type": "log_line", "text": text}
            job.emit(log_event)
            # §Ship 21: tee log lines to the active child stage job too
            # so the per-stage Runs detail pane sees stdout in real time.
            if active_stage_job is not None:
                active_stage_job.emit(dict(log_event))

            if not text.startswith(_EVENT_TAG):
                continue
            payload_str = text[len(_EVENT_TAG):].strip()
            try:
                payload = json.loads(payload_str)
            except Exception:  # noqa: BLE001
                continue
            if not (isinstance(payload, dict) and payload.get("type")):
                continue
            ev = dict(payload)
            # Provenance under its own key — `source` is a payload field the
            # emitters use for real data (stage_warm_start_resolved carries a
            # checkpoint path there), and overwriting it lost that.
            ev["origin"] = "stdout"
            ev.setdefault("source", "stdout")
            ev_type = ev["type"]

            # Always emit on the parent (mission_execute) job.
            job.emit(ev)

            # §Ship 21: child stage-job lifecycle.
            if (
                ev_type == _STAGE_OPEN_EVENT
                and job_manager is not None
                and project_slug is not None
                and mission_slug is not None
            ):
                # Close any prior unclosed stage (defensive — should not
                # happen in normal flow because each stage emits a
                # close event, but if the orchestrator crashed mid-
                # stage the previous one is still "running"; mark it
                # errored so the UI's status is consistent).
                if active_stage_job is not None:
                    _close_active_stage(
                        "errored",
                        error_msg="stage_started fired without prior close event",
                    )
                # §Ship 21e (review fix): sanitize stage_name before it
                # enters job.params — it later builds a filesystem path
                # (routes/runs.py:_resolve_run_root → FileResponse).
                # Stage names are snake_case ≤32 chars by decompose-time
                # validation, but defense-in-depth against a corrupt /
                # hand-edited mission.json: reject anything outside the
                # safe charset and fall back to a non-traversing label.
                raw_stage_name = ev.get("stage_name") or "stage_unknown"
                stage_name = (
                    raw_stage_name
                    if _SAFE_STAGE_NAME.match(str(raw_stage_name))
                    else "stage_invalid"
                )
                stage_dir = ev.get("stage_dir")
                goal_text = ev.get("goal_text") or ""
                eff_max = ev.get("effective_max_iterations")
                stage_index = ev.get("stage_index")
                active_stage_job = job_manager.register_passive_job(
                    kind="mission_stage_run",
                    project_slug=project_slug,
                    parent_id=job.job_id,
                    params={
                        "mission_slug": mission_slug,
                        "stage_name": stage_name,
                        "stage_index": stage_index,
                        "stage_dir": stage_dir,
                        "behavior_goal": goal_text,
                        "iterations_requested": eff_max,
                        "parent_mission_goal": job.params.get("mission_slug"),
                    },
                )
                # Also emit the stage_started on the child for replay.
                active_stage_job.emit(dict(ev))
                continue

            if active_stage_job is not None and ev_type in _STAGE_TEE_EVENTS:
                active_stage_job.emit(dict(ev))

            if active_stage_job is not None and ev_type in _STAGE_CLOSE_EVENTS:
                # Map stage event type → job status. stage_succeeded /
                # stage_skipped → completed; stage_failed → errored.
                final = (
                    "errored" if ev_type == "stage_failed" else "completed"
                )
                err = (
                    ev.get("reason") or ev.get("detail")
                    if ev_type == "stage_failed"
                    else None
                )
                # Emit the close event on the child too so the UI
                # observes the terminal transition.
                active_stage_job.emit(dict(ev))
                _close_active_stage(final, error_msg=err)
    finally:
        # Parent subprocess ended (success or kill). Any still-open
        # child stage gets marked errored so the Runs UI doesn't show
        # a perpetually-running row.
        if active_stage_job is not None:
            _close_active_stage(
                "errored",
                error_msg="parent mission_execute terminated mid-stage",
            )
        if logf is not None:
            try:
                logf.close()
            except OSError:
                pass


async def _kill_on_cancel(
    proc: asyncio.subprocess.Process,
    cancel: asyncio.Event,
    *,
    grace_s: float = 5.0,
) -> None:
    """SIGTERM → wait grace_s → SIGKILL, mirroring run_manager."""
    await cancel.wait()
    if proc.returncode is not None:
        return
    try:
        proc.terminate()
    except ProcessLookupError:
        return
    try:
        await asyncio.wait_for(proc.wait(), timeout=grace_s)
    except asyncio.TimeoutError:
        try:
            proc.kill()
        except ProcessLookupError:
            return
