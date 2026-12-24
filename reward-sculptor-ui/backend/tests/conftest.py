"""Pytest fixtures.

Every test runs with `$RS_PROJECTS_ROOT` pointed at a unique tmp dir
(R7: smoke-test never adopts OneDrive-resident dirs). Cloud-sync
override is explicitly disabled so the guard's default path is
exercised.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(autouse=True)
def _disable_network_adversarial(monkeypatch: pytest.MonkeyPatch):
    """§Metric-quality laws (LAW 9): the L3 adversarial gaming-archetype gate is
    DEFAULT ON in production (Sam's call) but makes a metric-blind LLM author call
    — at the novel-task grant AND the AUDIT-ONLY spec_* probe. Unit tests must not
    hit the network, so force the flag OFF by default; the dedicated audit test
    re-enables it with a mocked bridge. Read at module level, so monkeypatch the
    resolved constant, not the env var."""
    try:
        from backend.services import run_manager
        monkeypatch.setattr(run_manager, "_ADVERSARIAL_ENABLED", False)
    except Exception:  # noqa: BLE001 — tests that never import run_manager
        pass


@pytest.fixture(autouse=True)
def _isolate_saved_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Defense-in-depth: `sculptor.archive.saved_root()` has NO derivation
    from `RS_PROJECTS_ROOT` (unlike `Settings.resolved_trash_root`, which
    already safely falls back to a sibling of `projects_root` — itself
    tmp'd per test by `tmp_projects_root` below, so `RS_TRASH_ROOT` is
    deliberately left alone here; several existing tests assert against
    that derived default and pinning it would break them). With
    `RS_SAVED_ROOT` unset, `saved_root()` resolves straight to the real
    `~/.local/share/reward-sculptor/saved/`. Pin it into this test's own
    tmp dir up front so any test that exercises a save/archive code path
    — today's or a future one — can never write into the developer's
    real saved-missions library, even if it forgets its own override.
    `test_saved.py`'s own `saved_root` fixture still works fine on top
    of this — it just re-points to a different tmp dir, which is
    harmless."""
    monkeypatch.setenv("RS_SAVED_ROOT", str(tmp_path / "saved"))


@pytest.fixture(autouse=True)
def _isolate_knowledge_graph(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """2026-08-25 audit: two lineage tests built a `RunLineageSession` without
    setting `RS_KG_PATH`, so full backend-suite runs wrote fixture nodes —
    including the store's only TRACKS edge, with placeholder Tier-D hashes —
    into the developer's real `~/.local/share/sculptor/kg/graph.db` (purged
    the same day). KG isolation was previously opt-in via `tmp_projects_root`;
    make it unconditional so no backend test can ever resolve the shared
    default store. Tests that point `RS_KG_PATH` at a specific tmp file still
    win: their own monkeypatch runs after this autouse fixture."""
    monkeypatch.setenv("RS_KG_PATH", str(tmp_path / "kg-isolated.db"))


@pytest.fixture(autouse=True)
def _skip_embedder_prewarm(monkeypatch: pytest.MonkeyPatch) -> None:
    """§Ship-10: skip the sentence-transformers pre-warm during tests —
    loading the ~90MB model on every TestClient spin-up makes the
    suite unrunnable and masks which test is actually slow. Autouse, so a
    test that builds its own app cannot forget it."""
    monkeypatch.setenv("RS_SKIP_EMBEDDER_PREWARM", "1")


@pytest.fixture(scope="session", autouse=True)
def _build_routes_once():
    """Every test builds its own app, and FastAPI rebuilds the schemas of all
    ~130 routes each time. The routers never change, so build each one's
    routes once and give the same route objects to every later app. Settings,
    stores and startup handlers are still new for each test. Shared routes keep
    the first app's `dependency_overrides`, so do not use those in a test."""
    from fastapi import FastAPI

    real_include, built = FastAPI.include_router, {}

    def include_router(app, router, **options):
        if options:
            return real_include(app, router, **options)
        if id(router) not in built:
            before = len(app.router.routes)
            real_include(app, router)
            # Keep the router too, so its id cannot be reused by another one.
            built[id(router)] = router, app.router.routes[before:]
        else:
            app.router.routes.extend(built[id(router)][1])

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(FastAPI, "include_router", include_router)
        yield


@pytest.fixture
def tmp_projects_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "projects"
    root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("RS_PROJECTS_ROOT", str(root))
    monkeypatch.setenv("RS_ALLOW_CLOUD_SYNC", "false")
    # Redirect the user-wide shared KG into the per-test tmp dir so
    # the shared-default introduced in M7 Phase 1 doesn't pollute
    # ~/.local/share/sculptor/ during the backend test suite.
    monkeypatch.setenv("RS_KG_PATH", str(tmp_path / "shared_kg.db"))
    return root


@pytest.fixture
def client(tmp_projects_root: Path):
    # Late imports — Settings() reads env at construction time.
    from backend.config import Settings
    from backend.main import create_app

    settings = Settings()
    app = create_app(settings=settings)
    with TestClient(app) as c:
        yield c
