"""tests/test_kg.py — offline tests for schema + store.

No network. The ingest path is exercised by
`uv run python -m sculptor.kg.ingest ...`, not here.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from sculptor.kg.schema import (
    ArtifactAttestation,
    Edge,
    Environment,
    FailureMode,
    Paper,
    PolicyArtifact,
    PROVENANCE_ATTESTED_ARTIFACT,
    PROVENANCE_LLM_EXTRACTION,
    PROVENANCE_OBSERVED_RUN,
    PROVENANCE_PAPER_CLAIM,
    PROVENANCE_SEED,
    Relation,
    ReferenceMotion,
    RewardComponent,
    Result,
    RunCase,
    RobotEmbodiment,
    SoftwareEnvironment,
    Technique,
    TrainingRun,
    WorldArtifact,
    evidence_tag,
    make_environment_id,
    make_artifact_attestation_id,
    make_failure_mode_id,
    make_paper_id,
    make_policy_artifact_id,
    make_reference_motion_id,
    make_robot_embodiment_id,
    make_software_environment_id,
    make_reward_component_id,
    make_result_id,
    make_technique_id,
    make_training_run_id,
    make_world_artifact_id,
)
from sculptor.kg.store import SculptorKG


@pytest.fixture
def kg(tmp_path: Path):
    store = SculptorKG(tmp_path / "kg.db")
    yield store
    store.close()


def test_node_roundtrip_all_kinds(kg):
    paper = Paper(id=make_paper_id("1707.06347"), arxiv_id="1707.06347",
                  title="PPO", authors=["Schulman"], year=2017,
                  abstract="abs", conclusion_text="we showed that...")
    tech = Technique(id=make_technique_id("RAMIEL r_keep"),
                     name="RAMIEL r_keep",
                     description="horizontal velocity penalty",
                     tags=["locomotion", "regularization"])
    fm = FailureMode(id=make_failure_mode_id("walking not jumping"),
                     name="walking_not_jumping",
                     description="agent walks instead of jumping",
                     symptoms=["nonzero xy velocity during launch"],
                     environment_tag="continuous_locomotion")
    rc = RewardComponent(id=make_reward_component_id("ctrl_cost"),
                          name="ctrl_cost",
                          description="sum of squared actions",
                          formula="-w * ||a||^2",
                          hyperparameters={"w": 0.001})
    env = Environment(id=make_environment_id("Hopper-v4"), name="Hopper-v4",
                      description="gymnasium hopper", tags=["mujoco", "locomotion"])
    res = Result(id=make_result_id("paper:1707.06347", "mean_return", "environment:hopper-v4"),
                 paper_id="paper:1707.06347", metric_name="mean_return",
                 value=3200.0, environment_id="environment:hopper-v4",
                 notes="reference number")

    for node in (paper, tech, fm, rc, env, res):
        kg.add_node(node)
        fetched = kg.get_node(node.id)
        assert fetched is not None
        assert type(fetched) is type(node)
        assert fetched == node


def test_curated_seed_coverage_binds_source_curation_and_concepts(
    kg, tmp_path: Path,
):
    from sculptor.kg.ingest import assert_seed_coverage, seed_coverage_report

    source = tmp_path / "2403.04205.txt"
    source.write_text("exact paper text", encoding="utf-8")
    paper = Paper(
        id=make_paper_id("2403.04205"),
        arxiv_id="2403.04205",
        title="OGMP",
        rationale="Ground the real oracle boundary.",
        tags=["ogmp", "rho-bounded-exploration"],
        full_text_path=str(source),
        extracted=True,
    )
    technique = Technique(
        id=make_technique_id("receding horizon rho oracle"),
        name="Receding horizon rho oracle",
        description="Oracle-guided multi-mode permissible-state exploration.",
    )
    kg.add_node(paper)
    kg.add_node(technique)
    kg.add_edge(Edge(
        src=paper.id,
        dst=technique.id,
        relation=Relation.INTRODUCES,
    ))
    seeds = tmp_path / "seeds.yml"
    seeds.write_text(
        "papers:\n"
        "  - arxiv_id: '2403.04205'\n"
        "    tags: [ogmp, rho-bounded-exploration]\n"
        "    expected_concepts: [oracle, rho, multi-mode]\n",
        encoding="utf-8",
    )

    report = assert_seed_coverage(seeds, store=kg)
    assert report["ok"] is True
    row = report["papers"]["2403.04205"]
    assert len(row["source_sha256"]) == 64
    assert row["missing_concepts"] == []

    source.unlink()
    incomplete = seed_coverage_report(seeds, store=kg)
    assert incomplete["ok"] is False
    assert incomplete["papers"]["2403.04205"]["source_sha256"] is None
    with pytest.raises(ValueError, match="2403.04205"):
        assert_seed_coverage(seeds, store=kg)


def test_artifact_lineage_nodes_and_edges_roundtrip(kg):
    policy_sha = "a" * 64
    motion_sha = "b" * 64
    world_sha = "c" * 64
    contract_sha = "d" * 64
    software_sha = "e" * 64
    manifest_sha = "f" * 64
    policy = PolicyArtifact(
        id=make_policy_artifact_id(policy_sha),
        sha256=policy_sha,
        artifact_format="sanitized_pt",
        size_bytes=4096,
    )
    motion = ReferenceMotion(
        id=make_reference_motion_id(motion_sha),
        sha256=motion_sha,
    )
    world = WorldArtifact(
        id=make_world_artifact_id(world_sha),
        sha256=world_sha,
    )
    attestation = ArtifactAttestation(
        id=make_artifact_attestation_id(manifest_sha),
        manifest_digest=manifest_sha,
        trust_status="sanitized",
        source_format="safetensors",
        declared={
            "alias": "G1 parkour prior",
            "task_id": "Mjlab-G1-Parkour",
            "robot_slug": "g1",
            "policy_roles": ["actor", "critic"],
            "initialization_modes": ["actor_only", "actor_critic"],
        },
    )
    robot = RobotEmbodiment(
        id=make_robot_embodiment_id("g1", contract_sha),
        slug="g1",
        contract_digest=contract_sha,
        joint_names=["left_hip_pitch_joint"],
    )
    software = SoftwareEnvironment(
        id=make_software_environment_id(software_sha),
        lock_digest=software_sha,
        versions={"torch": "2.11.0"},
    )
    run = TrainingRun(
        id=make_training_run_id("parkour", "run-42"),
        project="parkour",
        run_id="run-42",
        requested_initialization_mode="actor_only",
        observed_initialization_mode="actor_only",
    )
    for node in (policy, motion, world, attestation, robot, software, run):
        kg.add_node(node)
        assert kg.get_node(node.id) == node
    for edge in (
        Edge(run.id, policy.id, Relation.INITIALIZED_FROM),
        Edge(run.id, motion.id, Relation.TRACKS),
        Edge(
            run.id, world.id, Relation.EXECUTES_IN,
            data={"activation_status": "active"},
        ),
        Edge(run.id, software.id, Relation.EXECUTES_IN),
        Edge(attestation.id, policy.id, Relation.ATTESTS),
        Edge(attestation.id, robot.id, Relation.DECLARES_TARGET),
        Edge(policy.id, robot.id, Relation.COMPATIBLE_WITH),
        Edge(run.id, policy.id, Relation.PRODUCED),
    ):
        kg.add_edge(edge)
    assert kg.count_edges(Relation.EXECUTES_IN) == 2
    assert kg.neighbors(run.id, relation=Relation.INITIALIZED_FROM)[0][1] == policy.id
    assert policy.provenance == PROVENANCE_ATTESTED_ARTIFACT


def test_artifact_ids_reject_non_sha256() -> None:
    with pytest.raises(ValueError, match="sha256"):
        make_policy_artifact_id("not-a-digest")


def test_add_node_is_upsert(kg):
    a = Paper(id=make_paper_id("x1"), arxiv_id="x1", title="Old")
    b = Paper(id=make_paper_id("x1"), arxiv_id="x1", title="New")
    kg.add_node(a)
    kg.add_node(b)
    got = kg.get_node(a.id)
    assert got.title == "New"
    assert kg.count_nodes(Paper.kind) == 1


def test_find_nodes_by_kind(kg):
    kg.add_node(Paper(id=make_paper_id("a"), arxiv_id="a", title="A"))
    kg.add_node(Paper(id=make_paper_id("b"), arxiv_id="b", title="B"))
    kg.add_node(Technique(id=make_technique_id("t"), name="t"))
    papers = kg.find_nodes(kind=Paper.kind)
    techs = kg.find_nodes(kind=Technique.kind)
    assert {p.arxiv_id for p in papers} == {"a", "b"}
    assert [t.name for t in techs] == ["t"]


def test_find_nodes_filter(kg):
    kg.add_node(Paper(id=make_paper_id("a"), arxiv_id="a", title="A", year=2017))
    kg.add_node(Paper(id=make_paper_id("b"), arxiv_id="b", title="B", year=2020))
    kg.add_node(Paper(id=make_paper_id("c"), arxiv_id="c", title="C",
                      year=2020, extracted=True))
    y2020 = kg.find_nodes(kind=Paper.kind, year=2020)
    assert {p.arxiv_id for p in y2020} == {"b", "c"}
    extracted = kg.find_nodes(kind=Paper.kind, extracted=True)
    assert [p.arxiv_id for p in extracted] == ["c"]


def test_edges_roundtrip_and_neighbors(kg):
    kg.add_node(Paper(id=make_paper_id("a"), arxiv_id="a", title="A"))
    kg.add_node(Paper(id=make_paper_id("b"), arxiv_id="b", title="B"))
    kg.add_node(Technique(id=make_technique_id("t1"), name="t1"))

    e1 = Edge(src=make_paper_id("a"), dst=make_paper_id("b"),
              relation=Relation.CITES, data={"snippet": "as shown in [b]"})
    e2 = Edge(src=make_paper_id("a"), dst=make_technique_id("t1"),
              relation=Relation.INTRODUCES)
    kg.add_edge(e1)
    kg.add_edge(e2)

    out_all = kg.neighbors(make_paper_id("a"))
    assert len(out_all) == 2
    citations = kg.neighbors(make_paper_id("a"), relation=Relation.CITES)
    assert len(citations) == 1
    edge, other = citations[0]
    assert edge.data["snippet"].startswith("as shown")
    assert other == make_paper_id("b")

    in_b = kg.neighbors(make_paper_id("b"), direction="in")
    assert len(in_b) == 1
    assert in_b[0][1] == make_paper_id("a")


def test_delete_node_cascades_edges(kg):
    kg.add_node(Paper(id=make_paper_id("a"), arxiv_id="a", title="A"))
    kg.add_node(Paper(id=make_paper_id("b"), arxiv_id="b", title="B"))
    kg.add_edge(Edge(src=make_paper_id("a"), dst=make_paper_id("b"),
                     relation=Relation.CITES))
    assert kg.count_edges() == 1
    assert kg.delete_node(make_paper_id("a"))
    assert kg.get_node(make_paper_id("a")) is None
    assert kg.count_edges() == 0  # cascade


def test_stats_shape(kg):
    kg.add_node(Paper(id=make_paper_id("a"), arxiv_id="a", title="A"))
    kg.add_node(Technique(id=make_technique_id("t"), name="t"))
    kg.add_edge(Edge(src=make_paper_id("a"), dst=make_technique_id("t"),
                     relation=Relation.INTRODUCES))
    s = kg.stats()
    assert s["total_nodes"] == 2
    assert s["total_edges"] == 1
    assert s["nodes_by_kind"] == {"Paper": 1, "Technique": 1}
    assert s["edges_by_relation"] == {"INTRODUCES": 1}


def test_ingest_conclusion_extraction():
    """Unit-test the heuristic: no network, no arxiv."""
    from sculptor.kg.ingest import _extract_conclusion

    text = (
        "1 Introduction\nLots of text.\n\n"
        "2 Method\nDetails.\n\n"
        "3 Results\nTables.\n\n"
        "4 Conclusion\n"
        "In this paper we presented PPO, an on-policy algorithm...\n"
        "We demonstrated strong performance on Mujoco.\n\n"
        "References\n[1] ..."
    )
    conc = _extract_conclusion(text)
    assert "presented PPO" in conc
    assert "References" not in conc


def test_ingest_normalize_arxiv_id():
    from sculptor.kg.ingest import _normalize_arxiv_id

    assert _normalize_arxiv_id("1707.06347") == "1707.06347"
    assert _normalize_arxiv_id("1707.06347v2") == "1707.06347"
    assert _normalize_arxiv_id("arxiv:1707.06347") == "1707.06347"
    assert _normalize_arxiv_id("https://arxiv.org/abs/1707.06347v3") == "1707.06347"


# ── M7 Phase 1: shared default DB path ────────────────────────────────────
def test_default_db_path_respects_sculptor_env(tmp_path, monkeypatch):
    """SCULPTOR_KG_PATH overrides the default resolution."""
    from sculptor.kg.store import default_db_path

    target = tmp_path / "override.db"
    monkeypatch.setenv("SCULPTOR_KG_PATH", str(target))
    monkeypatch.delenv("RS_KG_PATH", raising=False)

    assert default_db_path() == target.resolve()


def test_default_db_path_respects_backend_alias(tmp_path, monkeypatch):
    """RS_KG_PATH (backend-facing alias) overrides the default when set."""
    from sculptor.kg.store import default_db_path

    target = tmp_path / "rs_override.db"
    monkeypatch.delenv("SCULPTOR_KG_PATH", raising=False)
    monkeypatch.setenv("RS_KG_PATH", str(target))

    assert default_db_path() == target.resolve()


def test_default_db_path_ignores_legacy_cwd_db(tmp_path, monkeypatch, capsys):
    """2026-07-03: a cwd-relative kg/graph.db is NO LONGER honored — the
    back-compat preference fragmented the graph by launch directory (the
    tuck-jump E2E diagnosed against a 6-technique stub while the shared
    graph held 493 techniques). The shared path always wins; the stray
    file just triggers a stderr pointer at `sculpt kg merge`."""
    from sculptor.kg.store import default_db_path, shared_db_path

    monkeypatch.delenv("SCULPTOR_KG_PATH", raising=False)
    monkeypatch.delenv("RS_KG_PATH", raising=False)
    legacy_dir = tmp_path / "kg"
    legacy_dir.mkdir()
    legacy_db = legacy_dir / "graph.db"
    legacy_db.write_bytes(b"SQLite format 3\x00" + b"\x00" * 100)
    monkeypatch.chdir(tmp_path)

    assert default_db_path() == shared_db_path()
    assert "sculpt kg merge" in capsys.readouterr().err


def test_default_db_path_alias_precedence_matches_ui(tmp_path, monkeypatch):
    from sculptor.kg.store import default_db_path

    rs_path = tmp_path / "rs.db"
    sculptor_path = tmp_path / "sculptor.db"
    monkeypatch.setenv("RS_KG_PATH", str(rs_path))
    monkeypatch.setenv("SCULPTOR_KG_PATH", str(sculptor_path))
    assert default_db_path() == rs_path.resolve()


def test_merge_stores_is_additive_and_never_clobbers(tmp_path):
    """merge_stores copies missing nodes/edges/embeddings and NEVER
    overwrites an existing destination node (a legacy stub must not
    clobber the shared graph's richer node of the same id)."""
    import numpy as np

    from sculptor.kg.schema import Edge, FailureMode, Relation, RunCase
    from sculptor.kg.store import SculptorKG, merge_stores

    src = SculptorKG(tmp_path / "stray.db")
    dst = SculptorKG(tmp_path / "shared.db")
    try:
        # dst holds the rich node; src holds a stub with the SAME id.
        dst.add_node(FailureMode(
            id="failure:static_equilibrium", name="static_equilibrium",
            description="rich paper-derived description"))
        src.add_node(FailureMode(
            id="failure:static_equilibrium", name="static_equilibrium",
            description="(diagnoser-flagged stub)"))
        # A vector for the poorer same-id source node must NOT be copied onto
        # the richer destination node and later trust-stamped as fresh.
        src.set_embedding(
            "failure:static_equilibrium", "test-model",
            np.zeros(4, dtype=np.float32), text="stub text")
        # src-only content.
        case = RunCase(id="case:x", task="hop", symptom="stand-still")
        src.add_node(case)
        src.add_edge(Edge(src="case:x", dst="failure:static_equilibrium",
                          relation=Relation.INSTANTIATES))
        src.set_embedding("case:x", "test-model",
                          np.ones(4, dtype=np.float32), text="known source text")
        legacy_case = RunCase(id="case:legacy", task="hop", symptom="old")
        src.add_node(legacy_case)
        src.set_embedding("case:legacy", "test-model",
                          np.full(4, 2, dtype=np.float32))
        src.close()

        counts = merge_stores(tmp_path / "stray.db", dst)
        assert counts["nodes"] == 2                # both cases copied
        assert counts["nodes_skipped"] == 1        # stub did NOT clobber
        assert counts["edges"] == 1
        assert counts["embeddings"] == 1
        kept = dst.get_node("failure:static_equilibrium")
        assert kept.description == "rich paper-derived description"
        assert dst.has_node("case:x")
        assert dst.has_embedding("case:x", "test-model")
        assert dst.has_node("case:legacy")
        assert not dst.has_embedding("case:legacy", "test-model")
        assert not dst.has_embedding(
            "failure:static_equilibrium", "test-model")
        # Idempotent: merging again adds nothing.
        counts2 = merge_stores(tmp_path / "stray.db", dst)
        assert counts2["nodes"] == 0 and counts2["edges"] == 0
    finally:
        dst.close()


def test_merge_stores_unions_corroborating_edge_supports(tmp_path):
    from sculptor.kg.schema import Edge, FailureMode, Relation, Technique
    from sculptor.kg.store import SculptorKG, merge_stores

    src = SculptorKG(tmp_path / "stray.db")
    dst = SculptorKG(tmp_path / "shared.db")
    tech = Technique(id="technique:rsi", name="rsi")
    failure = FailureMode(id="failure:stuck", name="stuck")
    for store in (src, dst):
        store.add_node(tech)
        store.add_node(failure)
    dst.add_edge(Edge(
        src=tech.id, dst=failure.id, relation=Relation.ADDRESSES,
        data={"source_paper_id": "paper:dst", "evidence": "dst evidence",
              "supports": [{"source_paper_id": "paper:dst",
                            "evidence": "dst evidence"}]}))
    src.add_edge(Edge(
        src=tech.id, dst=failure.id, relation=Relation.ADDRESSES,
        data={"source_paper_id": "paper:src", "evidence": "src evidence",
              "supports": [{"source_paper_id": "paper:src",
                            "evidence": "src evidence"}]}))
    src.close()
    try:
        counts = merge_stores(tmp_path / "stray.db", dst)
        assert counts["edges"] == 1
        edge = dst.neighbors(
            tech.id, relation=Relation.ADDRESSES, direction="out")[0][0]
        assert edge.data["supports"] == [
            {"source_paper_id": "paper:dst", "evidence": "dst evidence"},
            {"source_paper_id": "paper:src", "evidence": "src evidence"},
        ]
        assert merge_stores(tmp_path / "stray.db", dst)["edges"] == 0
    finally:
        dst.close()


def test_merge_stores_rejects_self_merge(tmp_path):
    import pytest as _pytest

    from sculptor.kg.store import SculptorKG, merge_stores

    dst = SculptorKG(tmp_path / "one.db")
    try:
        with _pytest.raises(ValueError, match="same database"):
            merge_stores(tmp_path / "one.db", dst)
    finally:
        dst.close()


def test_default_db_path_falls_back_to_shared(monkeypatch, tmp_path):
    """With no env var and no legacy DB, returns the shared path."""
    from sculptor.kg.store import default_db_path, shared_db_path

    monkeypatch.delenv("SCULPTOR_KG_PATH", raising=False)
    monkeypatch.delenv("RS_KG_PATH", raising=False)
    empty = tmp_path / "empty_cwd"
    empty.mkdir()
    monkeypatch.chdir(empty)

    assert default_db_path() == shared_db_path()


def test_shared_db_path_is_under_local_share():
    """`shared_db_path()` points at ~/.local/share/sculptor/kg/graph.db
    so all UI backends + CLI usages converge on one location."""
    from sculptor.kg.store import shared_db_path

    p = shared_db_path()
    assert p.name == "graph.db"
    assert p.parent.name == "kg"
    assert p.parent.parent.name == "sculptor"
    assert p.parent.parent.parent.name == "share"


# ── §7.7: arxiv retry-with-backoff + stub-title heal ──────────────────────
def test_fetch_arxiv_metadata_retries_on_transient_failure(monkeypatch):
    """`_fetch_arxiv_metadata` must retry up to len(delays) times before
    returning None. Uses a stub arxiv module that succeeds on the 3rd
    attempt to exercise the retry path without network."""
    from sculptor.kg import ingest

    call_count = {"n": 0}
    slept: list[float] = []

    class _FakeResult:
        title = "Stub Title"
        authors: list = []
        published = None
        summary = "abs"

    class _FakeClient:
        def __init__(self, **_kw):
            pass

        def results(self, _search):
            call_count["n"] += 1
            if call_count["n"] < 3:
                raise RuntimeError("arxiv rate-limit (simulated)")

            class _Iter:
                def __iter__(self_inner):
                    return self_inner

                def __next__(self_inner):
                    return _FakeResult()

            return _Iter()

    class _FakeArxivModule:
        Client = _FakeClient

        class Search:
            def __init__(self, **_kw):
                pass

    monkeypatch.setitem(__import__("sys").modules, "arxiv", _FakeArxivModule)

    out = ingest._fetch_arxiv_metadata(
        "1234.5678",
        retry_delays_s=(0.0, 0.01, 0.01, 0.01),
        sleep_fn=lambda s: slept.append(s),
    )
    assert out is not None, "should have succeeded on 3rd attempt"
    assert out["title"] == "Stub Title"
    assert call_count["n"] == 3
    # Sleep called twice (between attempts 1→2 and 2→3).
    assert len(slept) == 2


def test_fetch_arxiv_metadata_returns_none_after_all_retries(monkeypatch):
    """All attempts fail → returns None (not raises). Exercises the
    `return None` branch after the last retry."""
    from sculptor.kg import ingest

    class _FailingClient:
        def __init__(self, **_kw):
            pass

        def results(self, _search):
            raise RuntimeError("permanent failure")

    class _FakeArxivModule:
        Client = _FailingClient

        class Search:
            def __init__(self, **_kw):
                pass

    monkeypatch.setitem(__import__("sys").modules, "arxiv", _FakeArxivModule)

    out = ingest._fetch_arxiv_metadata(
        "1234.5678",
        retry_delays_s=(0.0, 0.01, 0.01),
        sleep_fn=lambda s: None,
    )
    assert out is None


def test_heal_stub_titles_no_stubs_returns_empty(kg):
    """Happy-path KG (all titles populated) → no-op, returns empty dict."""
    kg.add_node(Paper(
        id=make_paper_id("2020.00001"), arxiv_id="2020.00001",
        title="A Real Title", authors=["Author"], year=2020,
    ))

    from sculptor.kg.ingest import heal_stub_titles
    assert heal_stub_titles(store=kg) == {}


def test_heal_stub_titles_identifies_stub_papers(kg, monkeypatch):
    """KG has two stub-titled papers + one healthy paper. Heal must
    attempt re-ingest on both stubs and leave the healthy paper alone."""
    kg.add_node(Paper(
        id=make_paper_id("9999.00001"), arxiv_id="9999.00001",
        title="arxiv:9999.00001",
        authors=[], year=None,
    ))
    kg.add_node(Paper(
        id=make_paper_id("9999.00002"), arxiv_id="9999.00002",
        title="arxiv:9999.00002",
        authors=[], year=None,
    ))
    kg.add_node(Paper(
        id=make_paper_id("2020.00001"), arxiv_id="2020.00001",
        title="Real Paper",
        authors=[], year=2020,
    ))

    attempted: list[str] = []

    def _fake_ingest(arxiv_id, *, store=None, force=False, fallback_metadata=None):
        attempted.append(arxiv_id)
        p = store.get_node(make_paper_id(arxiv_id))
        if p is not None:
            p.title = f"Healed Title for {arxiv_id}"
            store.add_node(p)
        return p

    from sculptor.kg import ingest
    monkeypatch.setattr(ingest, "ingest_arxiv", _fake_ingest)

    results = ingest.heal_stub_titles(store=kg)
    assert sorted(attempted) == ["9999.00001", "9999.00002"]
    assert results["9999.00001"] == "healed"
    assert results["9999.00002"] == "healed"
    assert "2020.00001" not in results


def test_heal_stub_titles_reports_still_stubbed_when_retry_fails(
    kg, monkeypatch,
):
    """Retry attempt lands during a rate-limit window → title stays as
    `arxiv:XXXX.XXXXX`. Heal result marks it `still_stubbed` so the
    caller knows to retry later."""
    kg.add_node(Paper(
        id=make_paper_id("9999.00099"), arxiv_id="9999.00099",
        title="arxiv:9999.00099",
        authors=[], year=None,
    ))

    def _fake_ingest(arxiv_id, *, store=None, force=False, fallback_metadata=None):
        return store.get_node(make_paper_id(arxiv_id))

    from sculptor.kg import ingest
    monkeypatch.setattr(ingest, "ingest_arxiv", _fake_ingest)

    results = ingest.heal_stub_titles(store=kg)
    assert results == {"9999.00099": "still_stubbed"}


# ── §Agentic-data upgrade 1: provenance trust tiers ───────────────────────
def test_provenance_defaults_per_node_type(kg):
    """Each node kind gets its documented default provenance when the
    field is omitted at construction."""
    paper = Paper(id=make_paper_id("x"), arxiv_id="x", title="X")
    tech = Technique(id=make_technique_id("t"), name="t")
    fm = FailureMode(id=make_failure_mode_id("f"), name="f")
    rc = RewardComponent(id=make_reward_component_id("c"), name="c")
    case = RunCase(id="case:x", task="kick")

    assert paper.provenance == PROVENANCE_SEED
    assert tech.provenance == PROVENANCE_PAPER_CLAIM
    assert fm.provenance == PROVENANCE_PAPER_CLAIM
    assert rc.provenance == PROVENANCE_PAPER_CLAIM
    assert case.provenance == PROVENANCE_OBSERVED_RUN

    for node in (paper, tech, fm, rc, case):
        kg.add_node(node)
        fetched = kg.get_node(node.id)
        assert fetched.provenance == node.provenance


def test_provenance_explicit_override_roundtrips(kg):
    tech = Technique(id=make_technique_id("t2"), name="t2",
                     provenance=PROVENANCE_LLM_EXTRACTION)
    kg.add_node(tech)
    fetched = kg.get_node(tech.id)
    assert fetched.provenance == PROVENANCE_LLM_EXTRACTION


def test_old_format_row_loads_with_type_default_provenance(kg):
    """A node serialized BEFORE the provenance field existed (no
    'provenance' key in the JSON blob) must still load — `row_to_node`
    calls `cls(id=node_id, **data)`, and a dataclass field with a default
    is simply absent from `**data`, so the type's own default fires."""
    import json as _json
    import sqlite3 as _sqlite3

    old_technique_blob = {"name": "old_tech", "description": "pre-upgrade row"}
    conn = _sqlite3.connect(kg.db_path)
    conn.execute(
        "INSERT INTO nodes (id, kind, data) VALUES (?, ?, ?)",
        (make_technique_id("old_tech"), "Technique", _json.dumps(old_technique_blob)),
    )
    conn.commit()
    conn.close()

    fetched = kg.get_node(make_technique_id("old_tech"))
    assert fetched is not None
    assert fetched.provenance == PROVENANCE_PAPER_CLAIM  # type default, not KeyError
    assert fetched.useful_citations == 0

    old_paper_blob = {"arxiv_id": "y", "title": "Old Paper"}
    conn = _sqlite3.connect(kg.db_path)
    conn.execute(
        "INSERT INTO nodes (id, kind, data) VALUES (?, ?, ?)",
        (make_paper_id("y"), "Paper", _json.dumps(old_paper_blob)),
    )
    conn.commit()
    conn.close()
    fetched_paper = kg.get_node(make_paper_id("y"))
    assert fetched_paper.provenance == PROVENANCE_SEED


def test_evidence_tag_covers_all_known_tiers():
    assert "observed" in evidence_tag(PROVENANCE_OBSERVED_RUN).lower()
    assert "paper" in evidence_tag(PROVENANCE_PAPER_CLAIM).lower()
    assert "seed" in evidence_tag(PROVENANCE_SEED).lower()
    assert "llm" in evidence_tag(PROVENANCE_LLM_EXTRACTION).lower()


def test_evidence_tag_degrades_gracefully_on_unknown_value():
    """Provenance is advisory rendering metadata — an unrecognized value
    (e.g. a stray string, or None from a very old row) must never raise;
    it degrades to the least-trusted tag."""
    assert evidence_tag(None) == evidence_tag(PROVENANCE_LLM_EXTRACTION)
    assert evidence_tag("some_future_tier") == evidence_tag(PROVENANCE_LLM_EXTRACTION)


def test_useful_citations_defaults_to_zero_and_roundtrips(kg):
    tech = Technique(id=make_technique_id("cited"), name="cited")
    assert tech.useful_citations == 0
    tech.useful_citations = 7
    kg.add_node(tech)
    fetched = kg.get_node(tech.id)
    assert fetched.useful_citations == 7


# ── edge lookups: cost, order and the relation filter ───────────────────────
def _paper(name: str) -> str:
    return make_paper_id(name)


def _tech(name: str) -> str:
    return make_technique_id(name)


def _link(kg, src: str, dst: str, relation: Relation) -> None:
    kg.add_edge(Edge(src=src, dst=dst, relation=relation))


def _sqlite_steps(kg, call) -> int:
    """SQLite virtual-machine steps used by `call`: work done, not time."""
    steps = 0

    def tick() -> int:
        nonlocal steps
        steps += 1
        return 0

    kg._conn.set_progress_handler(tick, 1)
    try:
        call()
    finally:
        kg._conn.set_progress_handler(None, 0)
    return steps


@pytest.mark.parametrize("node, direction", [
    (_paper("a"), "out"), (_tech("t"), "in"), (_paper("a"), "both"),
])
def test_neighbors_cost_ignores_other_nodes_edges(kg, node, direction):
    """SQLite picked the relation index, so one node's lookup read every edge
    of that relation and listing all techniques was quadratic."""
    _link(kg, _paper("a"), _tech("t"), Relation.INTRODUCES)

    def lookup():
        found = kg.neighbors(node, relation=Relation.INTRODUCES, direction=direction)
        assert len(found) == 1

    before = _sqlite_steps(kg, lookup)
    with kg.transaction():
        for i in range(500):
            _link(kg, _paper(f"p{i}"), _tech(f"t{i}"), Relation.INTRODUCES)
    assert _sqlite_steps(kg, lookup) <= before + 10


def test_neighbors_both_applies_the_relation_to_outgoing_edges(kg):
    """`src = ? OR dst = ? AND relation = ?` filtered the incoming side only."""
    _link(kg, _paper("a"), _paper("cited"), Relation.CITES)
    _link(kg, _paper("a"), _tech("t"), Relation.INTRODUCES)
    _link(kg, _paper("citing"), _paper("a"), Relation.CITES)
    _link(kg, _paper("other"), _tech("t"), Relation.INTRODUCES)

    def others(**kw):
        return [o for _e, o in kg.neighbors(_paper("a"), direction="both", **kw)]

    assert others(relation=Relation.CITES) == [_paper("cited"), _paper("citing")]
    assert others(relation=Relation.INTRODUCES) == [_tech("t")]
    assert others(relation=Relation.USES) == []
    assert others() == [_paper("cited"), _tech("t"), _paper("citing")]


@pytest.mark.parametrize("analyzed", [False, True])
def test_neighbors_order_is_write_order_whatever_the_plan(kg, analyzed):
    hub = _paper("hub")
    _link(kg, _paper("z"), hub, Relation.CITES)
    for name in ("c", "a", "b"):
        _link(kg, hub, _paper(name), Relation.CITES)
    _link(kg, _paper("y"), hub, Relation.CITES)
    _link(kg, hub, _paper("c"), Relation.CITES)  # a rewrite moves to the end
    if analyzed:
        kg._conn.execute("ANALYZE")

    outgoing = [_paper("a"), _paper("b"), _paper("c")]
    incoming = [_paper("z"), _paper("y")]
    for relation in (None, Relation.CITES):
        for direction, expected in (
            ("out", outgoing), ("in", incoming), ("both", outgoing + incoming),
        ):
            found = kg.neighbors(hub, relation=relation, direction=direction)
            assert [other for _e, other in found] == expected


def test_neighbors_by_node_equals_neighbors_for_every_node(kg):
    for i in range(12):
        _link(kg, _paper(f"p{i % 5}"), _tech(f"t{i % 7}"), Relation.INTRODUCES)
    _link(kg, _paper("p0"), _paper("p0"), Relation.CITES)  # self edge
    _link(kg, _paper("p0"), _tech("t1"), Relation.INTRODUCES)  # rewrite
    with kg._tx() as cx:
        cx.execute("INSERT INTO edges VALUES (?, ?, 'INTRODUCES', 'not json')",
                   (_paper("p0"), _tech("corrupt")))
        cx.execute("INSERT INTO edges VALUES (?, ?, 'FUTURE_RELATION', '{}')",
                   (_paper("p0"), _tech("t0")))
    ids = {n for e in kg.all_edges() for n in (e.src, e.dst)} | {_tech("corrupt")}

    for relation in (Relation.INTRODUCES, Relation.CITES, Relation.USES,
                     "INTRODUCES", "FUTURE_RELATION"):
        for direction in ("out", "in"):
            grouped = kg.neighbors_by_node(relation=relation, direction=direction)
            singles = {n: kg.neighbors(n, relation=relation, direction=direction)
                       for n in ids}
            assert grouped == {n: found for n, found in singles.items() if found}
    assert _tech("corrupt") not in kg.neighbors_by_node(
        relation=Relation.INTRODUCES, direction="in")


def test_neighbors_by_node_rejects_other_directions(kg):
    with pytest.raises(ValueError, match="direction"):
        kg.neighbors_by_node(relation=Relation.CITES, direction="both")
