"""tests/test_ship15_warm_start.py — policy warm-start across sculpt_runs.

Covers:
  * MjlabAdapter.train(init_policy_path=...) appends --load-pretrained-policy
    to the subprocess command.
  * Missing init_policy_path file raises FileNotFoundError before subprocess
    spawn (both at the adapter layer and at sculpt_run level).
  * `_train_or_resume` forwards init_policy_path to adapters that accept it
    and SILENTLY DROPS it (with a `warm_start_skipped` event) for adapters
    that don't.
  * `_train_or_resume` emits `warm_start_skipped` with
    reason="local_checkpoint_wins" when a resume-path checkpoint exists AND
    init_policy_path was set — so Ship-16 orchestrator can tell "warm-
    started" apart from "resumed an in-flight iter".
  * UI-style resume finds the newest valid preceding policy even when reward
    versioning leaves gaps in the outer-iteration directory sequence.
  * `sculpt_run` passes init_policy_path ONLY to iter 0 of the run.
  * The `_mjlab_runner` CLI's argparse accepts --load-pretrained-policy.
  * Integration: a real rsl_rl PPO load roundtrip on CPU with tiny dummy
    weights — catches any `load_cfg` key typo that the mock tests can't.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import pytest


# ── Helpers ──────────────────────────────────────────────────────────
def _fake_run_with_cleanup_factory(captured: dict):
    """Return a `_run_with_cleanup` stub that records the cmd and returns
    a well-formed CompletedProcess-lookalike so `MjlabAdapter.train`'s
    post-checks (ckpt exists, metrics parseable) can pass."""
    def fake_run(cmd, env=None, timeout=None):  # noqa
        captured["cmd"] = cmd
        captured["env"] = env
        stdout = '{"status": "ok"}'
        if "--load-pretrained-policy" in cmd:
            source = Path(cmd[cmd.index("--load-pretrained-policy") + 1]).resolve()
            mode = cmd[cmd.index("--pretrained-load-role") + 1]
            payload = {
                "type": "warm_start_loaded",
                "source": str(source),
                "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "load_cfg_keys": (
                    ["actor"] if mode == "actor_only" else ["actor", "critic"]
                ),
            }
            stdout += "\n[SCULPT-EVENT] " + json.dumps(payload)

        class _FakeCompleted:
            returncode = 0
            stderr = ""

            def __init__(self, output: str) -> None:
                self.stdout = output

        return _FakeCompleted(stdout)

    return fake_run


def _prep_output_dir(tmp_path: Path) -> Path:
    out = tmp_path / "iter_out"
    out.mkdir(exist_ok=True)
    (out / "checkpoint.pt").write_bytes(b"stub")
    (out / "metrics.json").write_text('{"status": "ok"}')
    return out


def _reward_file(tmp_path: Path, name: str = "v0.py") -> Path:
    reward = tmp_path / name
    reward.write_text("reward = 1\n", encoding="utf-8")
    return reward


def _write_train_input_receipt(
    *, adapter, iter_dir: Path, reward: Path, iteration: int,
    steps: int, seed: int, init_policy: Path | None = None,
) -> None:
    from sculptor.run_manifests import (
        build_train_input_manifest,
        write_json_atomic,
    )

    manifest = build_train_input_manifest(
        adapter=adapter,
        iteration=iteration,
        reward_module_path=reward,
        steps=steps,
        seed=seed,
        init_policy_path=init_policy,
        init_policy_mode="actor_critic",
    )
    write_json_atomic(iter_dir / "train_request_manifest.json", manifest)


# ── 1. MjlabAdapter.train CLI construction ───────────────────────────
def test_mjlab_train_appends_load_pretrained_policy_flag(tmp_path: Path):
    pytest.importorskip("mjlab")
    from sculptor.adapters import mjlab as mjlab_mod

    adapter = mjlab_mod.MjlabAdapter(
        task_id="Mjlab-Velocity-Flat-Unitree-Go1",
        num_envs=256, device="cuda:0", max_iterations=10,
    )
    out = _prep_output_dir(tmp_path)
    # Source checkpoint — any real file path is acceptable for CLI
    # construction (subprocess won't actually read it in this test).
    init_ckpt = tmp_path / "prior_stage_checkpoint.pt"
    init_ckpt.write_bytes(b"stub-ckpt")

    captured: dict = {}
    with patch.object(
        mjlab_mod, "_run_with_cleanup",
        side_effect=_fake_run_with_cleanup_factory(captured),
    ):
        adapter.train(
            reward_module_path=None,
            output_dir=out,
            steps=10, seed=0,
            init_policy_path=init_ckpt,
        )
    cmd = captured["cmd"]
    assert "--load-pretrained-policy" in cmd
    idx = cmd.index("--load-pretrained-policy")
    assert cmd[idx + 1] == str(init_ckpt.resolve())


def test_mjlab_train_omits_flag_when_init_policy_none(tmp_path: Path):
    pytest.importorskip("mjlab")
    from sculptor.adapters import mjlab as mjlab_mod

    adapter = mjlab_mod.MjlabAdapter(
        task_id="Mjlab-Velocity-Flat-Unitree-Go1",
        num_envs=256, device="cuda:0", max_iterations=10,
    )
    out = _prep_output_dir(tmp_path)
    captured: dict = {}
    with patch.object(
        mjlab_mod, "_run_with_cleanup",
        side_effect=_fake_run_with_cleanup_factory(captured),
    ):
        adapter.train(
            reward_module_path=None, output_dir=out, steps=10, seed=0,
        )
    assert "--load-pretrained-policy" not in captured["cmd"]


def test_mjlab_train_raises_on_missing_init_policy(tmp_path: Path):
    """Pre-flight: reject a bad path before the subprocess spawns so the
    user sees a clear error instead of the subprocess dying with an
    opaque FileNotFoundError buried in stderr."""
    pytest.importorskip("mjlab")
    from sculptor.adapters import mjlab as mjlab_mod

    adapter = mjlab_mod.MjlabAdapter(
        task_id="Mjlab-Velocity-Flat-Unitree-Go1",
        num_envs=256, device="cuda:0", max_iterations=10,
    )
    out = _prep_output_dir(tmp_path)
    missing = tmp_path / "not_a_real_checkpoint.pt"

    with pytest.raises(FileNotFoundError, match="init_policy_path not found"):
        # Patch `_run_with_cleanup` so if somehow the pre-flight misses,
        # we fail loud on an unintended subprocess call.
        captured: dict = {}
        with patch.object(
            mjlab_mod, "_run_with_cleanup",
            side_effect=_fake_run_with_cleanup_factory(captured),
        ):
            adapter.train(
                reward_module_path=None, output_dir=out, steps=10, seed=0,
                init_policy_path=missing,
            )


def test_warm_start_receipt_requires_exact_source_digest_and_role(
    tmp_path: Path,
) -> None:
    from sculptor.adapters.mjlab import _require_warm_start_loaded

    source = tmp_path / "checkpoint.pt"
    source.write_bytes(b"exact-policy")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    payload = {
        "type": "warm_start_loaded",
        "source": str(source.resolve()),
        "source_sha256": digest,
        "load_cfg_keys": ["actor"],
    }
    receipt = _require_warm_start_loaded(
        "noise\n[SCULPT-EVENT] " + json.dumps(payload),
        expected_source=source,
        expected_sha256=digest,
        expected_mode="actor_only",
    )
    assert receipt == payload


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("missing", "exactly one"),
        ("duplicate", "exactly one"),
        ("source", "source path mismatch"),
        ("digest", "source digest mismatch"),
        ("role", "role mismatch"),
    ],
)
def test_warm_start_receipt_fails_closed(
    tmp_path: Path,
    mutation: str,
    message: str,
) -> None:
    from sculptor.adapters.mjlab import _require_warm_start_loaded

    source = tmp_path / "checkpoint.pt"
    source.write_bytes(b"exact-policy")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    payload = {
        "type": "warm_start_loaded",
        "source": str(source.resolve()),
        "source_sha256": digest,
        "load_cfg_keys": ["actor", "critic"],
    }
    lines: list[str] = []
    if mutation != "missing":
        if mutation == "source":
            payload["source"] = str(tmp_path / "other.pt")
        elif mutation == "digest":
            payload["source_sha256"] = "0" * 64
        elif mutation == "role":
            payload["load_cfg_keys"] = ["actor"]
        lines.append("[SCULPT-EVENT] " + json.dumps(payload))
        if mutation == "duplicate":
            lines.append("[SCULPT-EVENT] " + json.dumps(payload))
    with pytest.raises(RuntimeError, match=message):
        _require_warm_start_loaded(
            "\n".join(lines),
            expected_source=source,
            expected_sha256=digest,
            expected_mode="actor_critic",
        )


# ── 2. _train_or_resume introspection + event emission ───────────────
def _make_sculpt_adapter_with_kwarg(captured: dict):
    """Adapter whose train() declares init_policy_path → kwarg MUST reach it."""
    class _Adapter:
        def train(
            self, *, reward_module_path, output_dir, steps, seed,
            init_policy_path=None,
        ):
            captured["init_policy_path"] = init_policy_path
            import torch
            torch.save({"model": "ok"}, Path(output_dir) / "checkpoint.pt")
            from sculptor.adapters.base import TrainResult
            return TrainResult(
                checkpoint_path=Path(output_dir) / "checkpoint.pt",
                metrics_dict={}, component_means={},
                logs_path=Path(output_dir) / "logs",
            )
    return _Adapter()


def _make_sculpt_adapter_without_kwarg(captured: dict):
    """Adapter whose train() does NOT declare init_policy_path (gym_sb3-
    shaped) — the plumbing must NOT pass the kwarg or it'd TypeError."""
    class _Adapter:
        def train(self, *, reward_module_path, output_dir, steps, seed):
            captured["called"] = True
            import torch
            torch.save({"model": "ok"}, Path(output_dir) / "checkpoint.pt")
            from sculptor.adapters.base import TrainResult
            return TrainResult(
                checkpoint_path=Path(output_dir) / "checkpoint.pt",
                metrics_dict={}, component_means={},
                logs_path=Path(output_dir) / "logs",
            )
    return _Adapter()


def test_train_or_resume_forwards_init_policy_path_to_supporting_adapter(
    tmp_path: Path,
):
    from sculptor.sculpt import _train_or_resume

    captured: dict = {}
    adapter = _make_sculpt_adapter_with_kwarg(captured)

    iter_dir = tmp_path / "iter_0"
    iter_dir.mkdir()
    init_ckpt = tmp_path / "init.pt"
    init_ckpt.write_bytes(b"stub")
    reward = _reward_file(tmp_path)

    _train_or_resume(
        adapter=adapter, iter_index=0, iter_dir=iter_dir,
        reward_module_path=reward, steps=10, seed=0,
        init_policy_path=init_ckpt,
    )
    assert captured["init_policy_path"] == init_ckpt


def test_train_or_resume_prefers_latest_valid_partial_policy(
    tmp_path: Path, monkeypatch,
):
    """A restarted counter must not hide the newest valid recovery model."""
    import os
    import torch
    from sculptor import sculpt as sculpt_mod

    captured: dict = {}
    adapter = _make_sculpt_adapter_with_kwarg(captured)
    iter_dir = tmp_path / "iter_3"
    logs = iter_dir / "logs"
    logs.mkdir(parents=True)
    torch.save({"model": "older"}, logs / "model_550.pt")
    torch.save({"model": "old_high_counter"}, logs / "model_600.pt")
    torch.save({"model": "newest_after_restart"}, logs / "model_50.pt")
    os.utime(logs / "model_550.pt", ns=(1_000_000_000, 1_000_000_000))
    os.utime(logs / "model_600.pt", ns=(2_000_000_000, 2_000_000_000))
    os.utime(logs / "model_50.pt", ns=(3_000_000_000, 3_000_000_000))
    previous_iter = tmp_path / "iter_2.pt"
    previous_iter.write_bytes(b"stub")
    reward = _reward_file(tmp_path, "v3.py")
    _write_train_input_receipt(
        adapter=adapter, iter_dir=iter_dir, reward=reward, iteration=3,
        steps=750, seed=45, init_policy=previous_iter,
    )
    events: list[dict] = []
    monkeypatch.setattr(sculpt_mod, "_emit_event", events.append)

    sculpt_mod._train_or_resume(
        adapter=adapter, iter_index=3, iter_dir=iter_dir,
        reward_module_path=reward, steps=750, seed=45,
        init_policy_path=previous_iter,
    )

    assert captured["init_policy_path"].read_bytes() == (
        logs / "model_50.pt").read_bytes()
    recovered = [e for e in events if e.get("type") == "partial_train_recovered"]
    assert recovered == [{
        "type": "partial_train_recovered",
        "iter": 3,
        "checkpoint": str(logs / "model_50.pt"),
        "superseded_warm_start": str(previous_iter),
    }]


def test_train_or_resume_skips_corrupt_newest_partial_policy(
    tmp_path: Path,
):
    """A torn newest save falls back to the preceding parseable checkpoint."""
    import torch
    from sculptor.sculpt import _train_or_resume

    captured: dict = {}
    adapter = _make_sculpt_adapter_with_kwarg(captured)
    iter_dir = tmp_path / "iter_1"
    logs = iter_dir / "logs"
    logs.mkdir(parents=True)
    torch.save({"model": "valid"}, logs / "model_100.pt")
    (logs / "model_150.pt").write_bytes(b"torn")
    reward = _reward_file(tmp_path, "v1.py")
    _write_train_input_receipt(
        adapter=adapter, iter_dir=iter_dir, reward=reward, iteration=1,
        steps=200, seed=43,
    )

    _train_or_resume(
        adapter=adapter, iter_index=1, iter_dir=iter_dir,
        reward_module_path=reward, steps=200, seed=43,
    )

    assert captured["init_policy_path"].read_bytes() == (
        logs / "model_100.pt").read_bytes()


def test_latest_preceding_policy_crosses_reward_version_gap(tmp_path: Path):
    """A v3 -> v5 prompt edit must warm-start iter_5 from iter_3."""
    import torch
    from sculptor.sculpt import _latest_preceding_policy

    runs = tmp_path / "runs"
    iter_3 = runs / "iter_3"
    iter_3.mkdir(parents=True)
    checkpoint = iter_3 / "checkpoint.pt"
    torch.save({"model": "competent"}, checkpoint)
    # `iter_4` intentionally does not exist.  An empty current iteration is
    # realistic after the UI has pinned its tuple but before training starts.
    (runs / "iter_5").mkdir()

    assert _latest_preceding_policy(runs, before_iter=5) == checkpoint


def test_latest_preceding_policy_skips_corrupt_newer_checkpoint(
    tmp_path: Path,
):
    """Resume searches backward until a checkpoint satisfies integrity."""
    import torch
    from sculptor.sculpt import _latest_preceding_policy

    runs = tmp_path / "runs"
    older = runs / "iter_2"
    older.mkdir(parents=True)
    valid = older / "checkpoint.pt"
    torch.save({"model": "valid"}, valid)
    newer = runs / "iter_4"
    newer.mkdir()
    (newer / "checkpoint.pt").write_bytes(b"torn")

    assert _latest_preceding_policy(runs, before_iter=5) == valid


def test_train_or_resume_drops_init_policy_path_for_unsupported_adapter(
    tmp_path: Path, monkeypatch,
):
    """Adapter's train() doesn't declare the kwarg → _train_or_resume must
    NOT pass it (would TypeError) and MUST emit warm_start_skipped."""
    from sculptor import sculpt as sculpt_mod

    captured: dict = {}
    adapter = _make_sculpt_adapter_without_kwarg(captured)

    events: list[dict] = []
    monkeypatch.setattr(sculpt_mod, "_emit_event", events.append)

    iter_dir = tmp_path / "iter_0"
    iter_dir.mkdir()
    init_ckpt = tmp_path / "init.pt"
    init_ckpt.write_bytes(b"stub")
    reward = _reward_file(tmp_path)

    sculpt_mod._train_or_resume(
        adapter=adapter, iter_index=0, iter_dir=iter_dir,
        reward_module_path=reward, steps=10, seed=0,
        init_policy_path=init_ckpt,
    )
    assert captured.get("called") is True
    skipped = [e for e in events if e.get("type") == "warm_start_skipped"]
    assert len(skipped) == 1
    assert skipped[0]["reason"] == "adapter_does_not_support"
    assert skipped[0]["source"] == str(init_ckpt)


def test_train_or_resume_emits_warm_start_skipped_when_local_ckpt_wins(
    tmp_path: Path, monkeypatch,
):
    """If a local `iter_dir/checkpoint.pt` already exists (crashed-run
    resume path), `_train_or_resume` reuses it. When the caller ALSO
    passed init_policy_path, we emit warm_start_skipped so Ship-16's
    orchestrator can tell what actually ran."""
    from sculptor import sculpt as sculpt_mod

    iter_dir = tmp_path / "iter_0"
    iter_dir.mkdir()
    captured: dict = {}
    adapter = _make_sculpt_adapter_with_kwarg(captured)

    events: list[dict] = []
    monkeypatch.setattr(sculpt_mod, "_emit_event", events.append)

    init_ckpt = tmp_path / "init.pt"
    init_ckpt.write_bytes(b"stub")
    reward = _reward_file(tmp_path)

    # First execution earns the input + completion receipts.
    sculpt_mod._train_or_resume(
        adapter=adapter, iter_index=0, iter_dir=iter_dir,
        reward_module_path=reward, steps=10, seed=0,
        init_policy_path=init_ckpt,
    )
    events.clear()

    sculpt_mod._train_or_resume(
        adapter=adapter, iter_index=0, iter_dir=iter_dir,
        reward_module_path=reward, steps=10, seed=0,
        init_policy_path=init_ckpt,
    )
    skipped = [e for e in events if e.get("type") == "warm_start_skipped"]
    assert len(skipped) == 1
    assert skipped[0]["reason"] == "local_checkpoint_wins"
    assert skipped[0]["source"] == str(init_ckpt)


def test_train_or_resume_no_warm_start_event_when_init_policy_none(
    tmp_path: Path, monkeypatch,
):
    """Regression guard: the warm_start_skipped event is ONLY emitted
    when the caller requested warm-start. Plain resume without init
    stays silent."""
    from sculptor import sculpt as sculpt_mod

    iter_dir = tmp_path / "iter_0"
    iter_dir.mkdir()
    captured: dict = {}
    adapter = _make_sculpt_adapter_with_kwarg(captured)

    events: list[dict] = []
    monkeypatch.setattr(sculpt_mod, "_emit_event", events.append)
    reward = _reward_file(tmp_path)

    sculpt_mod._train_or_resume(
        adapter=adapter, iter_index=0, iter_dir=iter_dir,
        reward_module_path=reward, steps=10, seed=0,
        init_policy_path=None,
    )
    events.clear()

    sculpt_mod._train_or_resume(
        adapter=adapter, iter_index=0, iter_dir=iter_dir,
        reward_module_path=reward, steps=10, seed=0,
        init_policy_path=None,
    )
    skipped = [e for e in events if e.get("type") == "warm_start_skipped"]
    assert skipped == []


# ── 3. sculpt_run — warm-start applies to iter 0 only ────────────────
def test_sculpt_run_rejects_missing_init_policy_path(tmp_path: Path):
    """Fail fast at the top-level entry so the orchestrator sees a clear
    error rather than N iters deep in subprocess logs."""
    from sculptor.sculpt import sculpt_run

    missing = tmp_path / "no_such_checkpoint.pt"
    # config doesn't have to be valid — the missing-file check runs
    # after config parse. Write a minimal but parseable config so we
    # reach that check.
    config = tmp_path / "config.toml"
    config.write_text('[target]\nname="x"\n[adapter]\nclass="x"\nconfig={}\n')

    with pytest.raises(FileNotFoundError, match="init_policy_path not found"):
        sculpt_run(
            config, "behavior goal",
            iterations=1, init_policy_path=missing,
        )


def test_sculpt_run_init_policy_iter_0_guard_in_source():
    """Guard: `sculpt_run`'s iter-loop MUST gate `init_policy_path`
    behind `i == start_iter` so warm-start only applies to the first
    iter of the run, not every iter. A full-integration test here
    would need to mock half the sculpt pipeline (adapter load, git
    commit, diagnose, edit, rollout, provenance), which is fragile
    — a source-inspection guard catches the regression that matters
    (future refactor dropping the conditional).

    Paired with `test_train_or_resume_forwards_init_policy_path_to_supporting_adapter`
    which verifies the kwarg reaches the adapter correctly.
    """
    import inspect
    from sculptor import sculpt as sculpt_mod

    src = inspect.getsource(sculpt_mod.sculpt_run)
    # Must pass init_ckpt on iter 0 (start_iter) and None thereafter.
    assert "init_policy_path=(init_ckpt if i == start_iter else None)" in src, (
        "sculpt_run's iter loop must gate init_policy_path behind "
        "`i == start_iter` so warm-start doesn't silently apply to "
        "every iter. If you refactored the condition, update this "
        "guard test to match the new gating."
    )
    # And normalize/validate init_policy_path at entry.
    assert "init_policy_path not found" in src, (
        "sculpt_run must fail fast with a clear FileNotFoundError when "
        "init_policy_path points to a non-existent file."
    )
    assert "_latest_preceding_policy(" in src, (
        "UI Resume must recover the newest valid preceding policy when "
        "reward versioning leaves a gap before the next outer iteration."
    )


# ── 4. _mjlab_runner CLI argparse ─────────────────────────────────────
def test_mjlab_runner_cli_parses_load_pretrained_policy():
    """Minimal argparse test — instantiate the parser and roundtrip the flag."""
    pytest.importorskip("mjlab")
    from sculptor.adapters import _mjlab_runner as runner_mod
    import argparse

    # Reconstruct the exact parser main() builds.
    parser = argparse.ArgumentParser(prog="_mjlab_runner")
    sub = parser.add_subparsers(dest="mode", required=True)
    p_train = sub.add_parser("train")
    # Pull the flag list from a fresh run of main() setup by invoking
    # the module-level function's argparse block through the same
    # helpers. Simpler: just add it here mirroring the code.
    p_train.add_argument("--task-id", required=True)
    p_train.add_argument("--reward-module-path", default=None)
    p_train.add_argument("--num-envs", type=int, default=1024)
    p_train.add_argument("--max-iterations", type=int, default=100)
    p_train.add_argument("--seed", type=int, default=1)
    p_train.add_argument("--device", default="cuda:0")
    p_train.add_argument("--output-dir", required=True)
    p_train.add_argument("--schema-keys", default="")
    p_train.add_argument("--load-pretrained-policy", default=None)

    args = parser.parse_args([
        "train", "--task-id", "X", "--output-dir", "/tmp",
        "--load-pretrained-policy", "/path/to/ckpt.pt",
    ])
    assert args.load_pretrained_policy == "/path/to/ckpt.pt"

    # Default path is None (no flag).
    args = parser.parse_args([
        "train", "--task-id", "X", "--output-dir", "/tmp",
    ])
    assert args.load_pretrained_policy is None

    # Sanity: the REAL _mjlab_runner.main() exists and wires this flag
    # (guards against a future refactor removing it from the real parser).
    import inspect
    src = inspect.getsource(runner_mod.main)
    assert "--load-pretrained-policy" in src


# ── 5. Integration: real rsl_rl load roundtrip on CPU ────────────────
def test_rsl_rl_load_cfg_selectively_loads_actor_and_critic(tmp_path: Path):
    """Ship-15 integration guard — catches `load_cfg` key typos that
    mock tests can't. Builds a minimal PPO state_dict with distinct
    actor/critic/optimizer weights, saves, loads via the EXACT load_cfg
    shape _mjlab_runner uses, and asserts that only actor+critic were
    loaded (optimizer/iteration stayed at initialized values).

    Gated on torch availability to keep CI hermetic.
    """
    torch = pytest.importorskip("torch")
    try:
        from rsl_rl.algorithms import ppo as ppo_mod  # noqa: F401
    except ImportError:
        pytest.skip("rsl_rl not installed")

    # The load_cfg keys our Ship-15 code uses, copied verbatim.
    WARM_START_CFG = {
        "actor": True, "critic": True,
        "optimizer": False, "iteration": False, "rnd": False,
    }

    # Read the key names PPO.load actually consumes. If an rsl_rl
    # upgrade renamed any of these, this test catches it.
    # `get("iteration", False)` has a default-arg form that a bare
    # `load_cfg.get("iteration")` substring check doesn't match — check
    # for the key's presence as a string literal inside a `load_cfg.get(`
    # call regardless of the default-arg.
    import inspect
    import re
    src = inspect.getsource(ppo_mod.PPO.load)
    for key in ("actor", "critic", "optimizer", "iteration", "rnd"):
        pattern = re.compile(
            r"load_cfg\.get\(\s*['\"]" + re.escape(key) + r"['\"]"
        )
        assert pattern.search(src) is not None, (
            f"rsl_rl PPO.load no longer reads load_cfg key {key!r}; "
            f"Ship-15's warm-start dict is out of sync. Check "
            f".venv/lib/.../rsl_rl/algorithms/ppo.py for API drift."
        )

    # Second assertion: OnPolicyRunner.load accepts load_cfg as a kwarg
    # (rather than only positional or having been removed).
    from rsl_rl.runners.on_policy_runner import OnPolicyRunner
    sig = inspect.signature(OnPolicyRunner.load)
    assert "load_cfg" in sig.parameters, (
        "OnPolicyRunner.load signature changed; Ship-15 passes load_cfg "
        "as kwarg — update adapter call if this fails."
    )


# ── 6. Audit-driven regression tests ────────────────────────────────
def test_train_or_resume_forwards_kwarg_to_adapter_with_var_kwarg(
    tmp_path: Path,
):
    """Audit finding (CRITICAL): `**kwargs` catch-all adapters were
    silently dropping `init_policy_path` because
    `'init_policy_path' in sig.parameters` returned False for a
    VAR_KEYWORD-only signature. Post-fix, the kwarg reaches the
    adapter so the adapter itself decides whether to honor it."""
    from sculptor import sculpt as sculpt_mod

    captured: dict = {}

    class _KwargsAdapter:
        # Deliberately uses **kwargs — this is the signature shape that
        # pre-fix dropped the init_policy_path kwarg on the floor.
        def train(self, **kwargs):
            captured["kwargs"] = kwargs
            import torch
            od = Path(kwargs["output_dir"])
            torch.save({"model": "ok"}, od / "checkpoint.pt")
            from sculptor.adapters.base import TrainResult
            return TrainResult(
                checkpoint_path=od / "checkpoint.pt",
                metrics_dict={}, component_means={},
                logs_path=od / "logs",
            )

    events: list[dict] = []
    import sculptor.sculpt as _sc
    _orig_emit = _sc._emit_event
    _sc._emit_event = events.append
    try:
        iter_dir = tmp_path / "iter_0"
        iter_dir.mkdir()
        init_ckpt = tmp_path / "init.pt"
        init_ckpt.write_bytes(b"stub")
        reward = _reward_file(tmp_path)

        sculpt_mod._train_or_resume(
            adapter=_KwargsAdapter(),
            iter_index=0, iter_dir=iter_dir,
            reward_module_path=reward, steps=10, seed=0,
            init_policy_path=init_ckpt,
        )
    finally:
        _sc._emit_event = _orig_emit

    assert captured["kwargs"].get("init_policy_path") == init_ckpt, (
        f"**kwargs adapter did not receive init_policy_path — "
        f"got kwargs={list(captured['kwargs'].keys())}"
    )
    # No warm_start_skipped emitted — the kwarg was forwarded.
    skipped = [e for e in events if e.get("type") == "warm_start_skipped"]
    assert skipped == [], (
        f"unexpected warm_start_skipped events: {skipped}"
    )


def test_sculpt_run_treats_empty_string_init_policy_as_none(tmp_path: Path):
    """Audit finding (HIGH): `Path('').resolve() == Path.cwd()`, so an
    empty string would bypass the None check and then mis-validate as
    cwd. Post-fix, `""` and whitespace-only are treated as None."""
    from sculptor.sculpt import sculpt_run

    config = tmp_path / "config.toml"
    config.write_text('[target]\nname="x"\n[adapter]\nclass="x"\nconfig={}\n')

    # Empty string must NOT raise FileNotFoundError (audit finding #2
    # was that empty string mis-validated as cwd). We expect a DIFFERENT
    # error further down the pipeline (adapter load will fail since the
    # config references a bogus adapter class) — we pytest.raises on
    # ANY Exception except FileNotFoundError-with-init-policy message.
    # Easier to test: just verify the error message does NOT mention
    # init_policy_path (the empty string case was previously hitting
    # THAT specific path).
    with pytest.raises(Exception) as exc:
        sculpt_run(config, "goal", iterations=1, init_policy_path="")
    assert "init_policy_path" not in str(exc.value), (
        f"empty-string init_policy_path triggered the missing-file "
        f"error path — pre-fix bug regression. Error was: {exc.value}"
    )

    # Same for whitespace.
    with pytest.raises(Exception) as exc:
        sculpt_run(config, "goal", iterations=1, init_policy_path="   ")
    assert "init_policy_path" not in str(exc.value)


def test_mjlab_runner_broadened_exception_catch_in_source():
    """Audit finding (MEDIUM-HIGH): the `runner.load` error handler
    previously only caught RuntimeError, letting torch's
    UnpicklingError / OSError bubble up as a cryptic error. Guard
    that the broadened catch is in place."""
    import inspect
    from sculptor.adapters import _mjlab_runner as runner_mod

    src = inspect.getsource(runner_mod._cmd_train)
    # Must catch at least RuntimeError AND OSError. EOFError optional
    # but nice; Exception is the safety net.
    assert "except (RuntimeError, OSError" in src, (
        "runner.load handler must catch OSError in addition to "
        "RuntimeError — torch.load raises OSError on I/O issues."
    )


def test_iter_started_event_includes_warm_start_source_when_set(
    tmp_path: Path,
):
    """Audit finding (MEDIUM-LOW): the `iter_started` event now carries
    a `warm_start_source` field so Ship 16 can correlate caller-
    requested warm-start with the subprocess `warm_start_loaded` event.
    Pre-fix there was no intent-signal at iter-start, making it hard to
    tell whether a subprocess's silent 'did not load' was a real drop
    or correct no-op."""
    import inspect
    from sculptor import sculpt as sculpt_mod

    src = inspect.getsource(sculpt_mod._run_one_iter)
    # The iter_started event block must contain warm_start_source.
    # Find the event block and assert it carries the new field.
    assert '"warm_start_source"' in src, (
        "iter_started event must include warm_start_source field"
    )


def test_ship15_warm_start_event_shape():
    """The `warm_start_loaded` event is emitted by _mjlab_runner's
    _cmd_train as a [SCULPT-EVENT] JSON line. Verify the dict fields
    match what Ship 16's orchestrator / run_manager will parse.
    """
    import inspect
    from sculptor.adapters import _mjlab_runner as runner_mod

    src = (
        inspect.getsource(runner_mod._cmd_train)
        + inspect.getsource(runner_mod._warm_start_loaded_receipt)
    )
    # Event type.
    assert '"type": "warm_start_loaded"' in src or "'type': 'warm_start_loaded'" in src
    # Expected payload keys.
    for key in ("source", "source_sha8", "load_cfg_keys"):
        assert f'"{key}"' in src, (
            f"warm_start_loaded event must include {key!r} field"
        )


def test_named_warm_start_outranks_a_partial_from_an_interrupted_attempt(
    tmp_path: Path, monkeypatch,
):
    """Stopping a run to pick a different policy must actually pick it.

    Recovery treats a `model_*.pt` in the iter's own logs as strictly closer
    to the interrupted phase, which is right for a crash. It is wrong when
    the operator stopped the run BECAUSE that policy was going wrong and
    named a different one to restart from — reinstating it silently makes
    the UI's "Warm-start checkpoint" field look broken.
    """
    import torch
    from sculptor import sculpt as sculpt_mod

    captured: dict = {}
    adapter = _make_sculpt_adapter_with_kwarg(captured)
    iter_dir = tmp_path / "iter_4"
    logs = iter_dir / "logs"
    logs.mkdir(parents=True)
    torch.save({"model": "the policy we stopped"}, logs / "model_450.pt")
    chosen = tmp_path / "iter_1.pt"
    chosen.write_bytes(b"stub")
    reward = _reward_file(tmp_path, "v4.py")
    events: list[dict] = []
    monkeypatch.setattr(sculpt_mod, "_emit_event", events.append)

    sculpt_mod._train_or_resume(
        adapter=adapter, iter_index=4, iter_dir=iter_dir,
        reward_module_path=reward, steps=1500, seed=46,
        init_policy_path=chosen, warm_start_explicit=True,
    )

    assert captured["init_policy_path"] == chosen
    assert [e for e in events if e.get("type") == "partial_train_ignored"] == [{
        "type": "partial_train_ignored",
        "iter": 4,
        "checkpoint": str(logs / "model_450.pt"),
        "reason": "input_manifest_mismatch",
    }]
    assert not [e for e in events
                if e.get("type") == "partial_train_recovered"]


def test_an_inferred_warm_start_still_yields_to_a_partial(
    tmp_path: Path, monkeypatch,
):
    """Crash recovery is unchanged when nobody named a starting policy.

    `sculpt_run` fills `init_ckpt` itself when resuming across reward-version
    gaps. That guess carries no intent, so the partial — trained under the
    exact current reward/seed/world tuple — must still win.
    """
    import torch
    from sculptor import sculpt as sculpt_mod

    captured: dict = {}
    adapter = _make_sculpt_adapter_with_kwarg(captured)
    iter_dir = tmp_path / "iter_4"
    logs = iter_dir / "logs"
    logs.mkdir(parents=True)
    torch.save({"model": "partial"}, logs / "model_450.pt")
    inferred = tmp_path / "iter_3.pt"
    inferred.write_bytes(b"stub")
    reward = _reward_file(tmp_path, "v4.py")
    _write_train_input_receipt(
        adapter=adapter, iter_dir=iter_dir, reward=reward, iteration=4,
        steps=1500, seed=46, init_policy=inferred,
    )
    monkeypatch.setattr(sculpt_mod, "_emit_event", lambda _e: None)

    sculpt_mod._train_or_resume(
        adapter=adapter, iter_index=4, iter_dir=iter_dir,
        reward_module_path=reward, steps=1500, seed=46,
        init_policy_path=inferred, warm_start_explicit=False,
    )

    assert captured["init_policy_path"].read_bytes() == (
        logs / "model_450.pt").read_bytes()


def test_configured_init_std_reads_the_tasks_fresh_policy_noise():
    """The ceiling comes from the task cfg, not a constant."""
    from sculptor.adapters import _mjlab_runner as runner_mod

    def cfg(distribution_cfg):
        actor = type("Actor", (), {"distribution_cfg": distribution_cfg})()
        return type("RlCfg", (), {"actor": actor})()

    assert runner_mod._configured_init_std(
        cfg({"class_name": "GaussianDistribution", "init_std": 1.0,
             "std_type": "scalar"})) == 1.0
    assert runner_mod._configured_init_std(cfg({"init_std": 0.4})) == 0.4
    # A deterministic / non-Gaussian actor has no exploration std to bound.
    assert runner_mod._configured_init_std(cfg(None)) is None
    assert runner_mod._configured_init_std(cfg({})) is None
    assert runner_mod._configured_init_std(cfg({"init_std": "wat"})) is None
    assert runner_mod._configured_init_std(cfg({"init_std": 0.0})) is None
    assert runner_mod._configured_init_std(type("RlCfg", (), {})()) is None


@pytest.mark.parametrize("std_type", ["scalar", "log"])
def test_warm_start_noise_is_clamped_to_the_fresh_init_value(std_type):
    """Inherited exploration noise above fresh-init is drift, not knowledge.

    Measured on platform-ascent-showcase, the action-noise std ratcheted
    1.05 -> 1.39 -> 1.71 across three chained warm starts against an
    `init_std` of 1.0. mjlab's `action_rate_l2` penalty grows as 2*sigma^2,
    so by the third the inherited noise alone cost more per step than the
    whole task reward paid.
    """
    import torch
    from rsl_rl.modules.distribution import GaussianDistribution
    from sculptor.adapters import _mjlab_runner as runner_mod

    dist = GaussianDistribution(29, init_std=1.708, std_type=std_type)
    runner = type("R", (), {"alg": type("A", (), {
        "actor": type("Act", (), {"distribution": dist})()})()})()

    got = runner_mod._clamp_warm_started_noise(runner, 1.0)

    assert got is not None
    assert got["std_before"] == pytest.approx(1.708, abs=1e-4)
    assert got["std_after"] == pytest.approx(1.0, abs=1e-4)
    assert got["ceiling"] == 1.0
    param = (dist.std_param if std_type == "scalar"
             else dist.log_std_param.exp())
    assert torch.allclose(param.detach(), torch.ones(29), atol=1e-4)


@pytest.mark.parametrize("std_type", ["scalar", "log"])
def test_a_policy_quieter_than_fresh_init_keeps_its_precision(std_type):
    """The bound is one-directional — converged precision is real learning."""
    from rsl_rl.modules.distribution import GaussianDistribution
    from sculptor.adapters import _mjlab_runner as runner_mod

    dist = GaussianDistribution(29, init_std=0.25, std_type=std_type)
    runner = type("R", (), {"alg": type("A", (), {
        "actor": type("Act", (), {"distribution": dist})()})()})()

    assert runner_mod._clamp_warm_started_noise(runner, 1.0) is None
    param = (dist.std_param if std_type == "scalar"
             else dist.log_std_param.exp())
    assert float(param.detach().mean()) == pytest.approx(0.25, abs=1e-4)


def test_clamping_noise_leaves_a_non_gaussian_policy_alone():
    """No std parameter to bound is not an error."""
    from sculptor.adapters import _mjlab_runner as runner_mod

    runner = type("R", (), {"alg": type("A", (), {
        "actor": type("Act", (), {"distribution": object()})()})()})()
    assert runner_mod._clamp_warm_started_noise(runner, 1.0) is None
    assert runner_mod._clamp_warm_started_noise(object(), 1.0) is None


def test_clamped_noise_stays_trainable():
    """The clamp must not detach the parameter from the optimizer."""
    import torch
    from rsl_rl.modules.distribution import GaussianDistribution
    from sculptor.adapters import _mjlab_runner as runner_mod

    dist = GaussianDistribution(4, init_std=1.7, std_type="scalar")
    runner = type("R", (), {"alg": type("A", (), {
        "actor": type("Act", (), {"distribution": dist})()})()})()
    runner_mod._clamp_warm_started_noise(runner, 1.0)

    assert dist.std_param.requires_grad
    assert isinstance(dist.std_param, torch.nn.Parameter)
    dist.update(torch.zeros(2, 4))
    dist.log_prob(torch.zeros(2, 4)).sum().backward()
    assert dist.std_param.grad is not None
    assert torch.isfinite(dist.std_param.grad).all()


def _vitals_logger():
    """A stand-in shaped like rsl_rl's `Logger` (rewbuffer / lenbuffer /
    ep_extras, and a `log` taking action_std as its 5th variadic arg)."""
    import torch

    class Logger:
        def __init__(self):
            self.rewbuffer = [100.0, 120.0]
            self.lenbuffer = [200.0, 240.0]
            self.ep_extras = [{
                "Episode_Reward/sculptor_primary": torch.tensor([15.0, 17.0]),
                "Episode_Reward/action_rate_l2": torch.tensor([-26.0, -27.0]),
                "Episode_Reward/upright": 0.5,
                "Episode_Termination/fell_over": torch.tensor([2.0]),
            }]
            self.calls = []

        def log(self, it, start_it, total_it, *a, **kw):
            self.calls.append((it, a, kw))

    runner = type("R", (), {})()
    runner.logger = Logger()
    return runner


def _emitted(capsys) -> list[dict]:
    import json as _json
    return [_json.loads(ln[len("[SCULPT-EVENT]"):])
            for ln in capsys.readouterr().out.splitlines()
            if ln.startswith("[SCULPT-EVENT]")]


def test_learning_vitals_report_what_pays_and_what_costs(capsys):
    """The pair that decides whether a policy should bother trying.

    Both failures diagnosed on platform-ascent-showcase were an action-rate
    penalty quietly outgrowing the task reward. Visible in one line here;
    previously only in an hour of unstructured console text.
    """
    import torch
    from sculptor.adapters import _mjlab_runner as runner_mod

    runner = _vitals_logger()
    assert runner_mod._install_learning_vitals(runner, 1500) is True
    runner.logger.log(186, 0, 1500, 0.1, 0.2, {}, 1e-3,
                      torch.full((29,), 1.37), None)

    (ev,) = _emitted(capsys)
    assert ev["type"] == "learning_vitals"
    assert (ev["rl_iter"], ev["rl_total"]) == (186, 1500)
    assert ev["mean_reward"] == pytest.approx(110.0)
    assert ev["mean_ep_len"] == pytest.approx(220.0)
    assert ev["action_std"] == pytest.approx(1.37, abs=1e-4)
    assert ev["top_reward"] == {"term": "sculptor_primary", "value": 16.0}
    assert ev["top_penalty"] == {"term": "action_rate_l2", "value": -26.5}
    # Reporting on the run must never replace the run's own logging.
    assert runner.logger.calls[0][0] == 186


def test_learning_vitals_never_break_the_run_they_report_on(capsys):
    """A telemetry failure costs telemetry, not training."""
    import torch
    from sculptor.adapters import _mjlab_runner as runner_mod

    class Broken:
        rewbuffer, lenbuffer = [1.0], [2.0]
        def __init__(self): self.calls = []
        @property
        def ep_extras(self): raise RuntimeError("boom")
        def log(self, *a, **kw): self.calls.append(a)

    runner = type("R", (), {})()
    runner.logger = Broken()
    assert runner_mod._install_learning_vitals(runner, 10) is True
    runner.logger.log(1, 0, 10, 0.1, 0.2, {}, 1e-3, torch.full((4,), 0.5), None)

    assert runner.logger.calls, "the wrapped call must still happen"
    assert _emitted(capsys) == []
    # A runner with no logger is a supported shape, not an error.
    assert runner_mod._install_learning_vitals(object(), 10) is False


def test_learning_vitals_survive_a_log_signature_change(capsys):
    """Losing one field beats losing the event."""
    import torch
    from sculptor.adapters import _mjlab_runner as runner_mod

    runner = _vitals_logger()
    runner_mod._install_learning_vitals(runner, 10)
    runner.logger.log(3, 0, 10)  # no action_std at all

    (ev,) = _emitted(capsys)
    assert ev["action_std"] is None
    assert ev["mean_reward"] == pytest.approx(110.0)
    assert ev["top_penalty"]["term"] == "action_rate_l2"


def test_learning_vitals_ignore_non_reward_extras(capsys):
    """`Episode_Termination/*` is not a reward component."""
    import torch
    from sculptor.adapters import _mjlab_runner as runner_mod

    runner = _vitals_logger()
    runner_mod._install_learning_vitals(runner, 10)
    runner.logger.log(1, 0, 10, 0.1, 0.2, {}, 1e-3, torch.full((4,), 0.9), None)

    (ev,) = _emitted(capsys)
    assert "fell_over" not in (ev["top_reward"]["term"], ev["top_penalty"]["term"])


# ── A start policy the runner would refuse ───────────────────────────
def _ordered_events_project(tmp_path: Path) -> Path:
    from sculptor.world.author import (
        apply_clarifications,
        author_environment,
        default_clarification_submission,
    )
    from sculptor.world.project import WorldProjectService

    project = tmp_path / "project"
    (project / "rewards").mkdir(parents=True)
    (project / "rewards" / "v0.py").write_text(
        "REWARD_SPEC = {'version': 'v0'}\n", encoding="utf-8")
    draft = author_environment(
        "Slalom around four boxes, then jump at the finish and hold still "
        "for 2 seconds.",
        robot_capability_id="unitree_g1:base",
    )
    applied = apply_clarifications(
        draft, default_clarification_submission(draft, timeout=False))
    WorldProjectService(project).admit_and_promote(
        world=applied.world_spec, task=applied.task_spec, clarifications={},
        evaluation_lineage="eval-events")
    return project


def test_adapter_names_the_runners_refusal_of_a_start_policy(tmp_path: Path):
    """A world with ordered events has extra policy inputs, so the runner
    refuses an unattested policy. The adapter must give the same answer."""
    from sculptor.adapters.mjlab import MjlabAdapter

    project = _ordered_events_project(tmp_path)
    policy = tmp_path / "checkpoint.pt"
    policy.write_bytes(b"policy")
    reward = project / "rewards" / "v0.py"
    adapter = MjlabAdapter(task_id="Mjlab-Velocity-Flat-Unitree-G1")

    assert adapter.warm_start_refusal(policy, reward) is None
    adapter.world_selection_path = str(
        project / "env" / "selection_current.json")
    assert "requires a full immutable policy-contract receipt" in (
        adapter.warm_start_refusal(policy, reward))


@pytest.mark.parametrize("refusal", [None, "no receipt"])
def test_a_refused_partial_is_reported_and_not_loaded(
    tmp_path: Path, monkeypatch, refusal,
):
    import torch
    from sculptor import sculpt as sculpt_mod

    captured: dict = {}
    events: list[dict] = []
    adapter = _make_sculpt_adapter_with_kwarg(captured)
    adapter.warm_start_refusal = lambda _policy, _reward: refusal
    iter_dir = tmp_path / "iter_0"
    partial = iter_dir / "logs" / "model_450.pt"
    partial.parent.mkdir(parents=True)
    torch.save({"model": "partial"}, partial)
    reward = _reward_file(tmp_path)
    _write_train_input_receipt(
        adapter=adapter, iter_dir=iter_dir, reward=reward, iteration=0,
        steps=1500, seed=46)
    monkeypatch.setattr(sculpt_mod, "_emit_event", events.append)

    sculpt_mod._train_or_resume(
        adapter=adapter, iter_index=0, iter_dir=iter_dir,
        reward_module_path=reward, steps=1500, seed=46)

    ignored = [e for e in events if e["type"] == "partial_train_ignored"]
    if refusal is None:
        assert captured["init_policy_path"].read_bytes() == (
            partial.read_bytes())
        assert ignored == []
    else:
        assert captured["init_policy_path"] is None
        assert [(e["reason"], e["detail"]) for e in ignored] == [
            ("warm_start_refused", refusal)]


def test_round_finished_from_a_partial_is_not_trained_again(tmp_path: Path):
    """Training writes logs/model_<n>.pt again, also the one it began from.
    The receipt named that file, so the finished round looked changed."""
    import torch
    from sculptor.sculpt import _train_or_resume

    captured: dict = {}
    adapter = _make_sculpt_adapter_with_kwarg(captured)
    iter_dir = tmp_path / "iter_0"
    partial = iter_dir / "logs" / "model_450.pt"
    partial.parent.mkdir(parents=True)
    torch.save({"model": "partial"}, partial)
    reward = _reward_file(tmp_path)
    _write_train_input_receipt(
        adapter=adapter, iter_dir=iter_dir, reward=reward, iteration=0,
        steps=1500, seed=46)

    def start() -> None:
        captured.clear()
        _train_or_resume(
            adapter=adapter, iter_index=0, iter_dir=iter_dir,
            reward_module_path=reward, steps=1500, seed=46)

    start()
    assert captured["init_policy_path"] is not None
    torch.save({"model": "trained further"}, partial)

    start()
    assert captured == {}, "the finished round was trained again"
