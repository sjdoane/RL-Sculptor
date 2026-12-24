from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend.services.job_manager import Job
from backend.services.project_store import ProjectStore


def test_dashboard_empty_install(
    client: TestClient, tmp_projects_root: Path
) -> None:
    r = client.get("/dashboard")
    assert r.status_code == 200
    body = r.json()
    assert body["project_count"] == 0
    assert body["has_any_projects"] is False
    assert body["active_jobs"] == []
    assert body["recent_runs"] == []
    assert body["recent_kg_additions"] == []


def test_dashboard_populated(
    client: TestClient, tmp_projects_root: Path
) -> None:
    client.post(
        "/projects",
        json={"name": "Alpha", "iteration_budget": 5, "behavior_goal": "hop"},
    )
    client.post(
        "/projects",
        json={"name": "Beta", "iteration_budget": 10, "behavior_goal": "run"},
    )
    r = client.get("/dashboard")
    assert r.status_code == 200
    body = r.json()
    assert body["project_count"] == 2
    assert body["has_any_projects"] is True


def test_dashboard_reads_project_metadata_only(
    client: TestClient, tmp_projects_root: Path, monkeypatch
) -> None:
    """The page needs a count and display names, not full project details."""
    for name in ("Alpha Bot", "Beta Bot"):
        assert client.post("/projects", json={"name": name}).status_code == 201
    # Folders the project list leaves out must not be counted either.
    for folder, metadata in (("broken", "{"), ("Bad_Slug", "{}")):
        (tmp_projects_root / folder).mkdir()
        (tmp_projects_root / folder / "metadata.json").write_text(metadata)
    listed = {p["slug"]: p["display_name"] for p in client.get("/projects").json()}
    assert sorted(listed.values()) == ["Alpha Bot", "Beta Bot"]

    slug = next(s for s, name in listed.items() if name == "Beta Bot")
    for job_id, project_slug in (("run-beta", slug), ("run-gone", "deleted")):
        job = Job(job_id=job_id, kind="sculpt_run", project_slug=project_slug)
        client.app.state.job_manager._jobs[job_id] = job  # type: ignore[attr-defined]

    detail_reads = []
    real_get = ProjectStore.get
    monkeypatch.setattr(
        ProjectStore, "get",
        lambda self, s: (detail_reads.append(s), real_get(self, s))[1])
    body = client.get("/dashboard").json()

    assert body["project_count"] == len(listed)
    assert {r["run_id"]: r["project_display_name"] for r in body["recent_runs"]} == {
        "run-beta": "Beta Bot", "run-gone": "deleted"}
    assert body["recent_kg_additions"] == []
    assert detail_reads == []


def test_system_info_reports_sculptor_and_api_key(
    client: TestClient, monkeypatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-1234567890abcdef")
    r = client.get("/system/info")
    assert r.status_code == 200
    body = r.json()
    assert body["sculptor_ok"] is True
    assert body["anthropic_api_key_set"] is True
    # Masked — last 4 visible.
    assert body["anthropic_api_key_masked"].endswith("cdef")
    assert "sk-ant-1234567890" not in body["anthropic_api_key_masked"]
    assert "projects_root" in body


def test_system_info_no_api_key(client: TestClient, monkeypatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    r = client.get("/system/info")
    body = r.json()
    assert body["anthropic_api_key_set"] is False
    assert body["anthropic_api_key_masked"] is None
