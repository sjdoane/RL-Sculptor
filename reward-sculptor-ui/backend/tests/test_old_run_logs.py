"""A project with no live run gets its GET /runs row from disk.

Run logs left by earlier backend processes are read only when they can change
that row. The receipt behind it is checked again on every request.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.routes import runs as runs_routes
from backend.services.iteration_completion import attested_completion_receipt
from backend.services.run_lifecycle import (
    RunLifecycleSession,
    build_terminal_run_receipt,
    write_terminal_run_receipt,
)
from backend.tests.test_reports import _attest_iteration

START, END = "2026-08-25T10:00:00+00:00", "2026-08-25T10:05:00+00:00"
TAG = "[SCULPT-EVENT] "
ROLLOUT_FAILURE = [
    TAG + '{"type":"iter_started","iter":0}',
    TAG + '{"type":"iter_progress","rl_iter":100,"rl_total":100}',
    TAG + '{"type":"rollout_started"}',
    "RuntimeError: MJLab rollout runner exited 1",
]


def _make_project(client: TestClient) -> str:
    response = client.post(
        "/projects", json={"name": "Run Polls", "adapter": "gym_sb3"},
    )
    assert response.status_code == 201, response.text
    return response.json()["slug"]


def _disk_row(client: TestClient, slug: str) -> dict | None:
    response = client.get(f"/projects/{slug}/runs")
    assert response.status_code == 200, response.text
    return next(
        (row for row in response.json() if row["run_id"] == "disk:project"),
        None,
    )


def test_changed_terminal_receipt_is_noticed_on_the_next_poll(
    client: TestClient,
    tmp_projects_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    slug = _make_project(client)
    project_dir = tmp_projects_root / slug
    _attest_iteration(project_dir, 0)
    lifecycle = RunLifecycleSession(
        run_id="job_finished", expected_iterations=(0,),
    )
    lifecycle.observe_event({
        "type": "run_started", "iterations": 1, "start_iter": 0, "end_iter": 1,
    })
    lifecycle.observe_event({"type": "iter_started", "iter": 0})
    lifecycle.observe_event({"type": "iter_completed", "iter": 0})
    receipt_path = write_terminal_run_receipt(
        project_dir,
        build_terminal_run_receipt(
            project_slug=slug,
            lifecycle_proof=lifecycle.finalize_proof(),
            iteration_receipts=[
                attested_completion_receipt(project_dir / "runs" / "iter_0"),
            ],
            started_at=START,
            completed_at=END,
        ),
    )
    log_path = project_dir / "runs" / "_run_job_finished.log"
    log_path.write_text("\n".join(ROLLOUT_FAILURE) + "\n", encoding="utf-8")
    scans: list[Path] = []
    scan = runs_routes._post_training_rollout_failure_evidence
    monkeypatch.setattr(
        runs_routes,
        "_post_training_rollout_failure_evidence",
        lambda log, project: scans.append(log) or scan(log, project),
    )

    def verified() -> None:
        row = _disk_row(client, slug)
        assert row is not None
        assert (row["status"], row["iterations_requested"]) == ("completed", 1)

    # A verified receipt for the last iteration settles the row by itself.
    verified()
    assert scans == []

    original = receipt_path.read_bytes()
    for change in (
        lambda: receipt_path.write_bytes(original.replace(b"10:05", b"10:06")),
        receipt_path.unlink,
    ):
        change()
        row = _disk_row(client, slug)
        assert row is not None
        assert row["status"] == "errored"
        assert row["error_classification"]["kind"] == (
            "post_training_rollout_failed"
        )
        assert scans.pop() == log_path
        receipt_path.write_bytes(original)
        verified()
        assert scans == []

    checkpoint = project_dir / "runs" / "iter_0" / "checkpoint.pt"
    policy = checkpoint.read_bytes()
    checkpoint.write_bytes(b"other policy")
    row = _disk_row(client, slug)
    assert row is not None and row["status"] == "errored"
    checkpoint.write_bytes(policy)
    verified()

    # The receipt does not cover a later iteration, so its log counts again.
    _attest_iteration(project_dir, 1)
    log_path.write_text(
        "\n".join(ROLLOUT_FAILURE).replace('"iter":0', '"iter":1') + "\n",
        encoding="utf-8",
    )
    row = _disk_row(client, slug)
    assert row is not None
    assert row["error_classification"]["kind"] == "post_training_rollout_failed"


def test_old_logs_are_parsed_only_when_they_report_a_failure(
    client: TestClient,
    tmp_projects_root: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    slug = _make_project(client)
    runs_dir = tmp_projects_root / slug / "runs"
    _attest_iteration(tmp_projects_root / slug, 0)
    for index in range(3):
        (runs_dir / f"_run_job_old{index}.log").write_text(
            "\n".join(ROLLOUT_FAILURE[:3]) + "\n", encoding="utf-8",
        )
    parsed: list[str] = []
    parse = runs_routes._post_training_rollout_failure_evidence
    monkeypatch.setattr(
        runs_routes,
        "_post_training_rollout_failure_evidence",
        lambda log, project: parsed.append(log.name) or parse(log, project),
    )

    def status() -> str:
        row = _disk_row(client, slug)
        assert row is not None
        return row["status"]

    assert status() == "completed"
    assert parsed == []

    # A log that is still being written: half of the line, then all of it.
    log_path = runs_dir / "_run_job_old1.log"
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(ROLLOUT_FAILURE[3][:30])
        handle.flush()
        assert status() == "completed"
        handle.write(ROLLOUT_FAILURE[3][30:])
        handle.flush()
        assert status() == "errored"
    assert parsed == [log_path.name]

    # Truncated again: nothing is remembered.
    log_path.write_text("", encoding="utf-8")
    assert status() == "completed"


@pytest.mark.parametrize("offset", [-1, 0, 13, 26, 27])
def test_failure_text_is_found_across_a_read_boundary(
    tmp_path: Path, offset: int,
) -> None:
    text = b"MJLAB Rollout runner EXITED"
    log_path = tmp_path / "run.log"
    log_path.write_bytes(b"\xff" * ((1 << 18) - offset) + text + b"\n")
    assert runs_routes._log_reports_rollout_failure(log_path)
    log_path.write_bytes(b"\xff" * ((1 << 18) - offset) + text[:-1] + b"\n")
    assert not runs_routes._log_reports_rollout_failure(log_path)
    assert not runs_routes._log_reports_rollout_failure(tmp_path / "gone.log")
