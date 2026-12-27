"""Regression: a RESUMED run must not surface the PRIOR run's iterations as
RUNNING (the long-standing "all previous iters show running at once" bug), and
a stranded mid-loop iter must not be promoted to completed without proof.

Root cause: the fs watcher emitted `iter_started` for every on-disk iter_<n>
dir, but `iter_completed` only ever comes from the live subprocess stdout for
the iters it actually runs — so a prior run's iters got `started` with no
matching `completed` and hung "running" forever.
"""
from __future__ import annotations

import json
from pathlib import Path

from backend.services.job_manager import Job
from backend.services.run_manager import (
    _emit_edit_applied,
    _preseed_seen,
    build_iterations_summary,
)


def _mk_iter(runs, n, *, complete: bool) -> None:
    d = runs / f"iter_{n}"
    (d / "rollout").mkdir(parents=True)
    if complete:
        (d / "diagnosis.json").write_text(
            json.dumps({"failure_modes": ["x"], "confidence": 0.5,
                        "proposed_edits": []}), encoding="utf-8")
        (d / "realism_audit.json").write_text(
            json.dumps({"verdict": "ok"}), encoding="utf-8")
        (d / "rollout" / "rollout.mp4").write_bytes(b"\0" * 5000)


def test_preseed_seeds_prior_state_without_emitting(tmp_path):
    """A project with a PRIOR run on disk: the pre-seed populates the dedup
    sets (so the watcher won't re-emit) and emits ZERO events."""
    runs = tmp_path / "runs"
    runs.mkdir()
    _mk_iter(runs, 0, complete=True)
    _mk_iter(runs, 1, complete=True)
    _mk_iter(runs, 2, complete=False)          # a half-finished prior iter
    rewards = tmp_path / "rewards"
    rewards.mkdir()
    for v in (0, 1, 2, 3):
        (rewards / f"v{v}.py").write_text("x = 1\n", encoding="utf-8")

    job = Job(job_id="t", kind="sculpt_run", project_slug="p", status="running")
    sets = dict(seen_iters=set(), seen_iter_done=set(), seen_rollouts=set(),
                seen_rewards=set(), seen_citations=set(), seen_realism=set())
    _preseed_seen(tmp_path, **sets)

    assert sets["seen_iters"] == {0, 1, 2}             # every dir
    # artifact-keyed sets only include the VALID ones (iter_2 is half-finished):
    assert sets["seen_iter_done"] == {0, 1}
    assert sets["seen_rollouts"] == {0, 1}
    assert sets["seen_realism"] == {0, 1}
    assert sets["seen_rewards"] == {1, 2, 3}           # v>0
    # the pre-seed NEVER emits — no phantom iter_started/edit_applied:
    assert job.events == []


def test_iter_events_does_not_infer_completion_from_later_start(tmp_path):
    """A later start is contradictory evidence, not prior completion proof."""
    job = Job(job_id="t2", kind="sculpt_run", project_slug="p", status="running")
    job.emit({"type": "iter_started", "iter": 9, "ts": "t9a"})
    job.emit({"type": "iter_completed", "iter": 9, "ts": "t9b"})
    job.emit({"type": "iter_started", "iter": 10, "ts": "t10"})
    # iter 10's iter_completed is MISSING …
    job.emit({"type": "iter_started", "iter": 11, "ts": "t11"})  # … but the loop moved on

    by = {it["iter_index"]: it for it in build_iterations_summary(job)}
    assert by[9]["status"] == "completed"
    assert by[10]["status"] == "errored"
    assert by[11]["status"] == "running"     # current iter, genuinely running


def test_iter_events_accepts_reverified_schema3_receipt(
    tmp_path, monkeypatch,
):
    from backend.services import iteration_completion

    runs = tmp_path / "runs"
    runs.mkdir()
    job = Job(
        job_id="t-receipt",
        kind="sculpt_run",
        project_slug="p",
        status="running",
        params={"log_file": str(runs / "_run_t-receipt.log")},
    )
    job.emit({"type": "iter_started", "iter": 10, "ts": "t10"})
    job.emit({"type": "iter_started", "iter": 11, "ts": "t11"})
    monkeypatch.setattr(
        iteration_completion,
        "attested_completion_receipt",
        lambda path: (
            {"schema": 3, "iter_index": 10, "marker_sha256": "1" * 64}
            if Path(path).name == "iter_10"
            else None
        ),
    )

    by = {it["iter_index"]: it for it in build_iterations_summary(job)}
    assert by[10]["status"] == "completed"
    assert by[11]["status"] == "running"


def test_iter_events_keeps_sole_running_iter(tmp_path):
    """The only started iter (no higher one) stays running — no false complete."""
    job = Job(job_id="t3", kind="sculpt_run", project_slug="p", status="running")
    job.emit({"type": "iter_started", "iter": 9, "ts": "t9"})
    by = {it["iter_index"]: it for it in build_iterations_summary(job)}
    assert by[9]["status"] == "running"


def test_edit_is_shown_on_the_iteration_that_wrote_it(tmp_path):
    """Running iter_4 writes v3 (an earlier iteration gave no edit): the edit
    belongs to iter_4 and must not add a card for iter_2, which never ran here."""
    rewards = tmp_path / "rewards"
    rewards.mkdir()
    (rewards / "v3.py").write_text("x = 1\n", encoding="utf-8")
    job = Job(job_id="t4", kind="sculpt_run", project_slug="p", status="running")
    job.emit({"type": "iter_started", "iter": 4, "ts": "t4"})

    _emit_edit_applied(job, rewards, 3, set())

    assert [it["iter_index"] for it in build_iterations_summary(job)] == [4]
    assert job.events[-1]["iter"] == 4
