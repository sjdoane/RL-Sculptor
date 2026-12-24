"""Tests for mission-persistence increment 3 (project-level disk rows).

Covers:
  - GET /runs synthesizes ONE "disk:project" sculpt_run row when
    <project_dir>/runs/iter_* exist and no resident sculpt_run job
    covers them; dedups against resident sculpt_run jobs (live AND
    terminal); absent when there are no iter dirs.
  - status derives from durable terminal evidence; a bare partial directory
    does not fabricate an errored post-restart run row.
  - GET /projects/{slug}/iterations disk-truth list (metric fallback,
    dict-shaped metric_history.json, rollout/checkpoint flags).
  - GET /projects/{slug}/iterations/{i}/rollout 200 + 404 (missing and
    truncated file).
  - /runs/{disk:project} 404s cleanly on the _find_run-gated routes.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient


# ── helpers ─────────────────────────────────────────────────────────
def _make_project(client: TestClient, name: str = "Disk Runs Test") -> str:
    r = client.post("/projects", json={"name": name, "adapter": "gym_sb3"})
    assert r.status_code == 201, r.text
    return r.json()["slug"]


def _seed_project_iter(
    project_dir: Path,
    i: int,
    *,
    with_metrics: bool = True,
    with_checkpoint: bool = True,
    with_rollout: bool = False,
    mean_return: float | None = None,
    fitness: float | None = None,
    reward_version: str | None = None,
    fitness_contradiction: dict | None = None,
    with_completion: bool | None = None,
) -> Path:
    iter_dir = project_dir / "runs" / f"iter_{i}"
    iter_dir.mkdir(parents=True, exist_ok=True)
    if with_metrics:
        payload: dict = {"metrics": {}}
        if mean_return is not None:
            payload["metrics"]["mean_return"] = mean_return
        (iter_dir / "metrics.json").write_text(json.dumps(payload))
    if with_checkpoint:
        checkpoint = iter_dir / "checkpoint.pt"
        checkpoint_bytes = b"x" * 16
        checkpoint.write_bytes(checkpoint_bytes)
        if with_completion is None:
            with_completion = with_metrics
        if with_completion:
            (iter_dir / "iteration_complete.json").write_text(json.dumps({
                "schema": 2,
                "state": "completed",
                "iter": i,
                "checkpoint": str(checkpoint.resolve()),
                "checkpoint_sha256": hashlib.sha256(
                    checkpoint_bytes
                ).hexdigest(),
                "checkpoint_bytes": len(checkpoint_bytes),
            }))
    if with_rollout:
        rd = iter_dir / "rollout"
        rd.mkdir(parents=True, exist_ok=True)
        (rd / "rollout.mp4").write_bytes(b"v" * 4096)
    if fitness is not None:
        rd = iter_dir / "rollout"
        rd.mkdir(parents=True, exist_ok=True)
        (rd / "behavior.json").write_text(json.dumps({"fitness": fitness}))
    if reward_version is not None:
        (iter_dir / "reward_spec.json").write_text(
            json.dumps({"version": reward_version})
        )
    if fitness_contradiction is not None:
        # §D24 (F4): the durable flag `_maybe_emit_fitness_contradiction`
        # writes next to an iter's other artifacts.
        (iter_dir / "fitness_contradiction.json").write_text(
            json.dumps(fitness_contradiction)
        )
    return iter_dir


# ── GET /runs project-level disk row ──────────────────────────────────
def test_list_runs_synthesizes_project_disk_row(
    client: TestClient, tmp_projects_root: Path,
) -> None:
    slug = _make_project(client)
    project_dir = tmp_projects_root / slug
    _seed_project_iter(project_dir, 0)
    _seed_project_iter(project_dir, 1)

    r = client.get(f"/projects/{slug}/runs")
    assert r.status_code == 200
    rows = [row for row in r.json() if row["run_id"] == "disk:project"]
    assert len(rows) == 1
    row = rows[0]
    assert row["kind"] == "sculpt_run"
    assert row["status"] == "completed"
    assert row["error"] is None
    assert row["iterations_completed"] == 2
    assert row["iterations_requested"] == 0
    assert row["mission_slug"] is None
    assert row["stage_name"] is None


def test_project_disk_row_interrupted_last_iter(
    client: TestClient, tmp_projects_root: Path,
) -> None:
    """A bare last iter dir (no metrics.json, no checkpoint) means the
    process died mid-iteration → errored/interrupted."""
    slug = _make_project(client)
    project_dir = tmp_projects_root / slug
    _seed_project_iter(project_dir, 0)
    _seed_project_iter(project_dir, 1, with_metrics=False, with_checkpoint=False)

    r = client.get(f"/projects/{slug}/runs")
    rows = [row for row in r.json() if row["run_id"] == "disk:project"]
    assert rows == []


def test_project_disk_row_preserved_checkpoint_is_evaluation_failure(
    client: TestClient, tmp_projects_root: Path,
) -> None:
    slug = _make_project(client)
    project_dir = tmp_projects_root / slug
    _seed_project_iter(
        project_dir,
        0,
        with_metrics=True,
        with_checkpoint=True,
        with_completion=False,
    )
    log_path = project_dir / "runs" / "_run_job_evalfailure.log"
    log_path.write_text("\n".join([
        '[SCULPT-EVENT] {"type":"iter_started","iter":0,"steps":100}',
        '[SCULPT-EVENT] {"type":"iter_progress","rl_iter":100,'
        '"rl_total":100}',
        '[SCULPT-EVENT] {"type":"rollout_started"}',
        "RuntimeError: mjlab rollout runner exited 1",
    ]) + "\n")

    r = client.get(f"/projects/{slug}/runs")
    rows = [row for row in r.json() if row["run_id"] == "disk:project"]
    assert len(rows) == 1
    assert rows[0]["status"] == "errored"
    assert rows[0]["error"] == (
        "Training checkpoint preserved; evaluation failed"
    )
    classification = rows[0]["error_classification"]
    assert classification["kind"] == "post_training_rollout_failed"
    assert classification["evidence"]["failure_stage"] == "evaluation"
    assert rows[0]["iterations_completed"] == 0


def test_project_disk_row_checkpoint_without_failure_proof_is_interrupted(
    client: TestClient, tmp_projects_root: Path,
) -> None:
    slug = _make_project(client)
    project_dir = tmp_projects_root / slug
    _seed_project_iter(
        project_dir,
        0,
        with_metrics=True,
        with_checkpoint=True,
        with_completion=False,
    )

    r = client.get(f"/projects/{slug}/runs")
    rows = [row for row in r.json() if row["run_id"] == "disk:project"]
    assert rows == []


def test_project_disk_row_reconciles_verified_terminal_receipt(
    client: TestClient,
    tmp_projects_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from backend.services.run_lifecycle import (
        RunLifecycleSession,
        build_terminal_run_receipt,
        write_terminal_run_receipt,
    )
    from sculptor import run_manifests

    slug = _make_project(client)
    project_dir = tmp_projects_root / slug
    _seed_project_iter(project_dir, 5, with_completion=False)
    _seed_project_iter(project_dir, 6, with_completion=False)
    lifecycle = RunLifecycleSession(
        run_id="job_0123456789abcdef",
        expected_iterations=(5, 6),
    )
    lifecycle.observe_event({
        "type": "run_started",
        "iterations": 2,
        "start_iter": 5,
        "end_iter": 7,
    })
    iteration_receipts = []
    for index in (5, 6):
        lifecycle.observe_event({"type": "iter_started", "iter": index})
        lifecycle.observe_event({"type": "iter_completed", "iter": index})
        iteration_receipts.append({
            "schema": 3,
            "iter_index": index,
            "marker_sha256": f"{index + 1:064x}",
        })
    receipt = build_terminal_run_receipt(
        project_slug=slug,
        lifecycle_proof=lifecycle.finalize_proof(),
        iteration_receipts=iteration_receipts,
        started_at="2026-08-25T10:00:00+00:00",
        completed_at="2026-08-25T10:05:00+00:00",
    )
    write_terminal_run_receipt(project_dir, receipt)
    by_index = {
        entry["iter_index"]: entry for entry in iteration_receipts
    }
    monkeypatch.setattr(
        run_manifests,
        "verify_iteration_completion_marker",
        lambda path: by_index.get(int(Path(path).name.removeprefix("iter_"))),
    )

    rows = client.get(f"/projects/{slug}/runs").json()
    row = next(row for row in rows if row["run_id"] == "disk:project")
    assert row["status"] == "completed"
    assert row["iterations_requested"] == 2
    assert row["iterations_completed"] == 2
    assert row["error"] is None


def _seed_verified_receipts(
    project_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    completed_at: list[str],
) -> list[Path]:
    """One completed single-iteration run and terminal receipt per entry."""
    from backend.services.run_lifecycle import (
        RunLifecycleSession,
        build_terminal_run_receipt,
        write_terminal_run_receipt,
    )
    from sculptor import run_manifests

    by_index: dict[int, dict] = {}
    paths: list[Path] = []
    for index, ended in enumerate(completed_at):
        _seed_project_iter(project_dir, index, with_completion=False)
        by_index[index] = {
            "schema": 3,
            "iter_index": index,
            "marker_sha256": f"{index + 1:064x}",
        }
        lifecycle = RunLifecycleSession(
            run_id=f"job_receipt_{index}", expected_iterations=(index,))
        for event in (
            {"type": "run_started", "iterations": 1,
             "start_iter": index, "end_iter": index + 1},
            {"type": "iter_started", "iter": index},
            {"type": "iter_completed", "iter": index},
        ):
            lifecycle.observe_event(event)
        paths.append(Path(write_terminal_run_receipt(
            project_dir,
            build_terminal_run_receipt(
                project_slug=project_dir.name,
                lifecycle_proof=lifecycle.finalize_proof(),
                iteration_receipts=[by_index[index]],
                started_at="2026-08-25T09:00:00+00:00",
                completed_at=ended,
            ),
        )))
    monkeypatch.setattr(
        run_manifests,
        "verify_iteration_completion_marker",
        lambda path: by_index.get(int(Path(path).name.removeprefix("iter_"))),
    )
    return paths


def test_runs_list_verifies_only_the_receipt_it_uses(
    client: TestClient,
    tmp_projects_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from backend.routes import runs as runs_routes

    slug = _make_project(client)
    project_dir = tmp_projects_root / slug
    paths = _seed_verified_receipts(project_dir, monkeypatch, [
        f"2026-08-25T1{index}:00:00+00:00" for index in range(4)])

    verified: list[Path] = []
    counted: list[Path] = []
    real_verify = runs_routes.verify_terminal_run_receipt
    real_completed = runs_routes._iter_looks_completed

    def counting_verify(project, path, **kwargs):
        verified.append(Path(path))
        return real_verify(project, path, **kwargs)

    def counting_completed(iter_dir):
        counted.append(iter_dir)
        return real_completed(iter_dir)

    monkeypatch.setattr(
        runs_routes, "verify_terminal_run_receipt", counting_verify)
    monkeypatch.setattr(
        runs_routes, "_iter_looks_completed", counting_completed)

    def disk_row() -> dict:
        rows = client.get(f"/projects/{slug}/runs").json()
        return next(row for row in rows if row["run_id"] == "disk:project")

    row = disk_row()
    assert row["status"] == "completed"
    assert row["iterations_completed"] == 1
    assert row["ended_at"].startswith("2026-08-25T13:00:00")
    assert verified == [paths[3]]
    assert counted == []

    # A newest receipt that fails verification must not hide the one before
    # it, and an unreadable file must not break the list.
    broken = json.loads(paths[3].read_text())
    broken["iteration_receipts"][0]["marker_sha256"] = "f" * 64
    paths[3].write_text(json.dumps(broken))
    paths[1].write_text("[" * 200_000)
    verified.clear()
    row = disk_row()
    assert row["status"] == "errored"  # iter_3 now has no verified receipt
    assert row["error_classification"]["evidence"][
        "last_verified_iteration"] == 2
    assert verified == [paths[3], paths[2]]


def test_receipts_with_the_same_time_keep_directory_order(
    client: TestClient,
    tmp_projects_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from backend.routes import runs as runs_routes

    slug = _make_project(client)
    project_dir = tmp_projects_root / slug
    paths = _seed_verified_receipts(
        project_dir, monkeypatch, ["2026-08-25T10:00:00+00:00"] * 4)
    in_order = list(paths[0].parent.glob("*.json"))
    assert sorted(in_order) == sorted(paths)

    latest = runs_routes._latest_verified_project_terminal_receipt
    for path in in_order:
        expected = json.loads(path.read_text())["run_id"]
        assert latest(project_dir, slug)["run_id"] == expected
        path.write_text("{}")  # next time the following file must win
    assert latest(project_dir, slug) is None


def test_later_failed_iteration_overrides_older_success_receipt(
    client: TestClient,
    tmp_projects_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from backend.services.run_lifecycle import (
        RunLifecycleSession,
        build_terminal_run_receipt,
        write_terminal_run_receipt,
    )
    from sculptor import run_manifests

    slug = _make_project(client)
    project_dir = tmp_projects_root / slug
    _seed_project_iter(project_dir, 0, with_completion=False)
    _seed_project_iter(project_dir, 1, with_completion=False)

    lifecycle = RunLifecycleSession(
        run_id="job_older_verified_success",
        expected_iterations=(0,),
    )
    lifecycle.observe_event({
        "type": "run_started",
        "iterations": 1,
        "start_iter": 0,
        "end_iter": 1,
    })
    lifecycle.observe_event({"type": "iter_started", "iter": 0})
    lifecycle.observe_event({"type": "iter_completed", "iter": 0})
    iteration_receipt = {
        "schema": 3,
        "iter_index": 0,
        "marker_sha256": "1" * 64,
    }
    receipt = build_terminal_run_receipt(
        project_slug=slug,
        lifecycle_proof=lifecycle.finalize_proof(),
        iteration_receipts=[iteration_receipt],
        started_at="2026-08-25T10:00:00+00:00",
        completed_at="2026-08-25T10:05:00+00:00",
    )
    write_terminal_run_receipt(project_dir, receipt)
    monkeypatch.setattr(
        run_manifests,
        "verify_iteration_completion_marker",
        lambda path: (
            iteration_receipt
            if Path(path).name == "iter_0"
            else None
        ),
    )
    (project_dir / "runs" / "_run_job_laterfailure.log").write_text(
        "\n".join([
            '[SCULPT-EVENT] {"type":"iter_started","iter":1}',
            '[SCULPT-EVENT] {"type":"iter_progress","rl_iter":100,'
            '"rl_total":100}',
            '[SCULPT-EVENT] {"type":"rollout_started"}',
            "RuntimeError: mjlab rollout runner exited 1",
        ])
        + "\n",
        encoding="utf-8",
    )

    rows = client.get(f"/projects/{slug}/runs").json()
    row = next(row for row in rows if row["run_id"] == "disk:project")
    assert row["status"] == "errored"
    assert row["error"] == (
        "Training checkpoint preserved; evaluation failed"
    )
    assert row["error_classification"]["kind"] == (
        "post_training_rollout_failed"
    )
    assert row["error_classification"]["evidence"]["iteration"] == 1
    assert row["iterations_completed"] == 1
    assert row["iterations_requested"] == 1


def test_project_disk_row_metric_history_from_reports(
    client: TestClient, tmp_projects_root: Path,
) -> None:
    """The project-level reports/metric_history.json is a DICT with a
    "history" key (unlike the stage-level bare list) — the sparkline
    history must come from it."""
    slug = _make_project(client)
    project_dir = tmp_projects_root / slug
    _seed_project_iter(project_dir, 0)
    _seed_project_iter(project_dir, 1)
    reports = project_dir / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "metric_history.json").write_text(
        json.dumps({"primary_metric": "mean_return", "history": [1.5, None, 3.0]})
    )

    r = client.get(f"/projects/{slug}/runs")
    rows = [row for row in r.json() if row["run_id"] == "disk:project"]
    assert rows[0]["primary_metric_history"] == [1.5, None, 3.0]


def test_project_disk_row_dedups_against_resident_sculpt_run(
    client: TestClient, tmp_projects_root: Path,
) -> None:
    """ANY resident sculpt_run job — live or terminal — suppresses the
    synthetic row (iter dirs are one shared tree; the resident job's
    row already covers them)."""
    slug = _make_project(client)
    project_dir = tmp_projects_root / slug
    _seed_project_iter(project_dir, 0)

    app = client.app  # type: ignore[attr-defined]
    jobs = app.state.job_manager
    job = jobs.register_passive_job(
        kind="sculpt_run", project_slug=slug, params={},
    )

    r = client.get(f"/projects/{slug}/runs")
    rows = r.json()
    assert [row for row in rows if row["run_id"] == "disk:project"] == []

    # Terminal resident job: still deduped.
    job.status = "completed"
    r = client.get(f"/projects/{slug}/runs")
    rows = r.json()
    assert [row for row in rows if row["run_id"] == "disk:project"] == []
    assert [row for row in rows if row["run_id"] == job.job_id]


def test_project_disk_row_absent_without_iters(
    client: TestClient, tmp_projects_root: Path,
) -> None:
    slug = _make_project(client)
    r = client.get(f"/projects/{slug}/runs")
    assert r.status_code == 200
    assert [row for row in r.json() if row["run_id"] == "disk:project"] == []


def test_project_disk_row_not_suppressed_by_other_project_job(
    client: TestClient, tmp_projects_root: Path,
) -> None:
    """The dedup is per-project — a sculpt_run resident for a DIFFERENT
    project must not suppress this project's synthetic row."""
    slug = _make_project(client)
    other = _make_project(client, name="Other Project")
    project_dir = tmp_projects_root / slug
    _seed_project_iter(project_dir, 0)

    app = client.app  # type: ignore[attr-defined]
    app.state.job_manager.register_passive_job(
        kind="sculpt_run", project_slug=other, params={},
    )

    r = client.get(f"/projects/{slug}/runs")
    assert len([row for row in r.json() if row["run_id"] == "disk:project"]) == 1


# ── GET /projects/{slug}/iterations ───────────────────────────────────
def test_list_project_iterations(
    client: TestClient, tmp_projects_root: Path,
) -> None:
    slug = _make_project(client)
    project_dir = tmp_projects_root / slug
    _seed_project_iter(
        project_dir, 0,
        with_rollout=True, mean_return=12.5, fitness=0.8, reward_version="v3",
    )
    _seed_project_iter(project_dir, 1, with_checkpoint=False)

    r = client.get(f"/projects/{slug}/iterations")
    assert r.status_code == 200, r.text
    rows = r.json()
    assert [row["iter_index"] for row in rows] == [0, 1]
    assert rows[0]["primary_metric"] == 12.5
    assert rows[0]["fitness"] == 0.8
    assert rows[0]["has_rollout"] is True
    assert rows[0]["has_checkpoint"] is True
    assert rows[0]["reward_version"] == "v3"
    assert rows[1]["has_rollout"] is False
    assert rows[1]["has_checkpoint"] is False
    # §D24 (F4): no flag file seeded for either row → default False/None.
    assert rows[0]["fitness_contradiction"] is False
    assert rows[0]["fitness_components"] is None


def test_list_project_iterations_reports_fitness_contradiction_flag(
    client: TestClient, tmp_projects_root: Path,
) -> None:
    """§D24 (F4): a run-dir fixture with `fitness_contradiction.json` ->
    payload flag true + components passthrough; absent -> false/None."""
    slug = _make_project(client)
    project_dir = tmp_projects_root / slug
    _seed_project_iter(
        project_dir, 0, with_rollout=True, fitness=0.0,
        fitness_contradiction={
            "type": "fitness_contradiction",
            "stage_name": None,
            "iter": 0,
            "fitness": 0.0,
            "criterion": "metric > 0.5",
            "components": {"gate_upright_frac": 1.0},
        },
    )
    _seed_project_iter(project_dir, 1, with_rollout=True, fitness=0.8)

    r = client.get(f"/projects/{slug}/iterations")
    assert r.status_code == 200, r.text
    rows = r.json()
    row0 = next(row for row in rows if row["iter_index"] == 0)
    assert row0["fitness_contradiction"] is True
    assert row0["fitness_components"] == {"gate_upright_frac": 1.0}

    row1 = next(row for row in rows if row["iter_index"] == 1)
    assert row1["fitness_contradiction"] is False
    assert row1["fitness_components"] is None


def test_list_project_iterations_recovers_fitness_from_reward_spec_and_evidence(
    client: TestClient, tmp_projects_root: Path,
) -> None:
    """§list/detail fitness parity (UI item 8): this LIST endpoint used
    to bare-read `behavior.json['fitness']` only — null for any
    iteration whose objective fitness landed elsewhere on disk. It now
    shares `routes/missions.py::_extract_objective_fitness` (the same
    helper the stage-level detail endpoint uses), so it must also
    recover fitness from `reward_spec.json` and from `diagnosis.json`'s
    evidence prose."""
    slug = _make_project(client)
    project_dir = tmp_projects_root / slug

    # iter_0: fitness ONLY in reward_spec.json — no behavior.json at all.
    iter0 = _seed_project_iter(project_dir, 0, with_rollout=True)
    (iter0 / "reward_spec.json").write_text(
        json.dumps({"version": "v3", "objective_fitness": 0.87})
    )

    # iter_1: fitness ONLY recoverable from diagnosis.json's evidence
    # prose — no behavior.json, no structured reward_spec fitness field.
    iter1 = _seed_project_iter(project_dir, 1, with_rollout=True)
    (iter1 / "diagnosis.json").write_text(
        json.dumps({
            "evidence": "Objective fitness is 0.64123 on this rollout.",
        })
    )

    r = client.get(f"/projects/{slug}/iterations")
    assert r.status_code == 200, r.text
    rows = r.json()

    row0 = next(row for row in rows if row["iter_index"] == 0)
    assert row0["fitness"] == pytest.approx(0.87)

    row1 = next(row for row in rows if row["iter_index"] == 1)
    assert row1["fitness"] == pytest.approx(0.64123)


def test_list_project_iterations_prefers_metric_history(
    client: TestClient, tmp_projects_root: Path,
) -> None:
    slug = _make_project(client)
    project_dir = tmp_projects_root / slug
    _seed_project_iter(project_dir, 0, mean_return=99.0)
    reports = project_dir / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "metric_history.json").write_text(
        json.dumps({"primary_metric": "mean_return", "history": [7.25]})
    )

    r = client.get(f"/projects/{slug}/iterations")
    assert r.json()[0]["primary_metric"] == 7.25


def test_list_project_iterations_empty_and_unknown_project(
    client: TestClient, tmp_projects_root: Path,
) -> None:
    slug = _make_project(client)
    r = client.get(f"/projects/{slug}/iterations")
    assert r.status_code == 200
    assert r.json() == []

    r = client.get("/projects/no-such-project/iterations")
    assert r.status_code == 404


# ── GET /projects/{slug}/iterations/{i}/rollout ───────────────────────
def test_project_iter_rollout_200(
    client: TestClient, tmp_projects_root: Path,
) -> None:
    slug = _make_project(client)
    project_dir = tmp_projects_root / slug
    _seed_project_iter(project_dir, 0, with_rollout=True)

    r = client.get(f"/projects/{slug}/iterations/0/rollout")
    assert r.status_code == 200
    assert r.content == b"v" * 4096


def test_project_iter_fresh_rollout_is_counted_and_served(
    client: TestClient, tmp_projects_root: Path,
) -> None:
    slug = _make_project(client)
    project_dir = tmp_projects_root / slug
    iteration = _seed_project_iter(project_dir, 4, with_rollout=True)
    fresh = iteration / "rollout_fresh_0"
    fresh.mkdir()
    (fresh / "rollout.mp4").write_bytes(b"f" * 4096)

    rows = client.get(f"/projects/{slug}/iterations").json()
    assert rows[0]["fresh_rollout_count"] == 1
    response = client.get(f"/projects/{slug}/iterations/4/fresh-rollouts/0")
    assert response.status_code == 200
    assert response.content == b"f" * 4096


def test_project_iter_fresh_rollout_rejects_missing_or_truncated(
    client: TestClient, tmp_projects_root: Path,
) -> None:
    slug = _make_project(client)
    project_dir = tmp_projects_root / slug
    iteration = _seed_project_iter(project_dir, 1)
    fresh = iteration / "rollout_fresh_0"
    fresh.mkdir()
    (fresh / "rollout.mp4").write_bytes(b"f" * 100)

    rows = client.get(f"/projects/{slug}/iterations").json()
    assert rows[0]["fresh_rollout_count"] == 0
    for index in (-1, 0, 2):
        response = client.get(
            f"/projects/{slug}/iterations/1/fresh-rollouts/{index}"
        )
        assert response.status_code == 404


def test_project_iter_rollout_404_missing_and_truncated(
    client: TestClient, tmp_projects_root: Path,
) -> None:
    slug = _make_project(client)
    project_dir = tmp_projects_root / slug
    _seed_project_iter(project_dir, 0)  # no rollout at all
    it1 = _seed_project_iter(project_dir, 1)
    rd = it1 / "rollout"
    rd.mkdir(parents=True, exist_ok=True)
    (rd / "rollout.mp4").write_bytes(b"v" * 100)  # < 2048 → still rendering

    for i in (0, 1, 99):
        r = client.get(f"/projects/{slug}/iterations/{i}/rollout")
        assert r.status_code == 404
        assert r.headers["content-type"].startswith("application/problem+json")


# ── /runs/{disk:project} 404s cleanly on job-gated routes ─────────────
def test_disk_project_run_id_404s_on_job_gated_routes(
    client: TestClient, tmp_projects_root: Path,
) -> None:
    slug = _make_project(client)
    project_dir = tmp_projects_root / slug
    _seed_project_iter(project_dir, 0)

    run_id = "disk:project"
    assert client.get(f"/projects/{slug}/runs/{run_id}").status_code == 404
    assert client.delete(f"/projects/{slug}/runs/{run_id}").status_code == 404
    assert client.get(
        f"/projects/{slug}/runs/{run_id}/iterations/0/rollout"
    ).status_code == 404
    assert client.patch(
        f"/projects/{slug}/runs/{run_id}/control", json={"mode": "auto"},
    ).status_code == 404
