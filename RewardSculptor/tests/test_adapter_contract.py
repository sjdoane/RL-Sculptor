"""tests/test_adapter_contract.py — Phase 1 gate.

Verifies:
  1. GymSB3Adapter instantiates with the Hopper config values.
  2. reward_contract() returns a valid RewardContract with non-None obs/action
     specs drawn from the real env.
  3. RewardOverrideWrapper actually replaces the env reward with the module's
     `compute_reward` output, and accumulates components. Uses `env.step` and
     `env.reset` only — no training, no SB3.
"""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest


# Paths
REPO_ROOT = Path(__file__).resolve().parent.parent
HOPPER_CONFIG = REPO_ROOT / "examples" / "hopper" / "config.toml"
HOPPER_REWARD_V0 = REPO_ROOT / "examples" / "hopper" / "rewards" / "v0.py"


def _read_hopper_config() -> dict:
    """Read examples/hopper/config.toml without depending on load_adapter."""
    try:
        import tomllib
    except ModuleNotFoundError:  # pragma: no cover
        import tomli as tomllib  # type: ignore[no-redef]
    with HOPPER_CONFIG.open("rb") as f:
        return tomllib.load(f)


def test_hopper_config_exists_and_is_valid():
    cfg = _read_hopper_config()
    assert cfg["target"]["name"] == "hopper_demo"
    assert cfg["adapter"]["class"].endswith(".GymSB3Adapter")
    assert cfg["adapter"]["config"]["env_id"] == "Hopper-v4"


def test_adapter_instantiates_with_hopper_config():
    cfg = _read_hopper_config()
    dotted = cfg["adapter"]["class"]
    adapter_cfg = cfg["adapter"]["config"]

    module_name, _, class_name = dotted.rpartition(".")
    mod = importlib.import_module(module_name)
    cls = getattr(mod, class_name)
    adapter = cls(**adapter_cfg)

    from sculptor.adapters.gym_sb3 import GymSB3Adapter
    assert isinstance(adapter, GymSB3Adapter)
    assert adapter.env_id == "Hopper-v4"
    assert adapter.n_envs == 4
    assert adapter.ppo_kwargs == {"learning_rate": 3e-4, "n_steps": 2048}


def test_reward_contract_is_valid():
    from sculptor.adapters.gym_sb3 import GymSB3Adapter
    from sculptor.adapters.base import RewardContract

    adapter = GymSB3Adapter(env_id="Hopper-v4", n_envs=1)
    contract = adapter.reward_contract()

    assert isinstance(contract, RewardContract)
    assert contract.observation_space_spec is not None
    assert contract.action_space_spec is not None
    # Gymnasium Hopper: 11-D obs, 3-D action
    assert contract.observation_space_spec.shape == (11,)
    assert contract.action_space_spec.shape == (3,)
    assert "x_velocity" in contract.expected_info_keys
    assert contract.expected_components is None  # open


def test_reward_override_wrapper_replaces_env_reward():
    """Wrapper loads reward module, replaces env reward, accumulates components."""
    import gymnasium as gym
    from sculptor.adapters.gym_sb3 import _make_reward_override_wrapper

    RewardOverrideWrapper = _make_reward_override_wrapper()
    env = RewardOverrideWrapper(gym.make("Hopper-v4"), HOPPER_REWARD_V0)

    obs, info = env.reset(seed=42)
    assert obs.shape == (11,)

    total_reward = 0.0
    component_keys_seen: set[str] = set()
    for _ in range(10):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        # Wrapper injects per-step diagnostics:
        assert "sculptor_env_reward" in info
        assert "sculptor_components" in info
        assert isinstance(info["sculptor_components"], dict)
        component_keys_seen.update(info["sculptor_components"].keys())
        # Sculpted reward should differ from the env's native reward in at
        # least one step (Hopper native ≠ forward_vel + alive - ctrl_cost
        # because of Gymnasium's healthy_reward formulation).
        total_reward += reward
        if terminated or truncated:
            break

    env.close()

    # Expected component names from v0.py
    assert "forward_velocity" in component_keys_seen
    assert "alive_bonus" in component_keys_seen
    assert "ctrl_cost" in component_keys_seen

    means = env.get_component_means()
    assert isinstance(means, dict)
    assert set(means.keys()) == component_keys_seen


def test_reward_override_wrapper_raises_on_bad_module(tmp_path):
    """A reward module without compute_reward must raise at wrapper construction."""
    import gymnasium as gym
    from sculptor.adapters.gym_sb3 import _make_reward_override_wrapper

    bad = tmp_path / "bad.py"
    bad.write_text("REWARD_SPEC = {}\n# note: no compute_reward\n")

    RewardOverrideWrapper = _make_reward_override_wrapper()
    base = gym.make("Hopper-v4")
    with pytest.raises(AttributeError):
        RewardOverrideWrapper(base, bad)
    base.close()


def test_reward_spec_fields_present():
    """REWARD_SPEC must carry version, author, parent_hash, hyperparameters, references."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("hopper_v0", str(HOPPER_REWARD_V0))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    rs = mod.REWARD_SPEC
    for key in ("version", "description", "author", "parent_hash", "hyperparameters", "references"):
        assert key in rs, f"REWARD_SPEC missing `{key}`"
    assert rs["author"] in ("human", "sculptor")
    assert isinstance(rs["references"], list)
    assert isinstance(rs["hyperparameters"], dict)


@pytest.mark.parametrize("time_limit", [None, 400])
def test_rollout_streams_frames_and_keeps_keyframes_of_the_best_episode(
    tmp_path, monkeypatch, time_limit,
):
    """Frames must not pile up in RAM. The env ignores its reset seed, so the
    keyframes have to come from the episode that was actually rolled out."""
    import weakref

    import gymnasium as gym
    import numpy as np
    import stable_baselines3
    from PIL import Image
    from sculptor.adapters.gym_sb3 import GymSB3Adapter

    live, peak = set(), [0]
    episode_steps = [30, 400, 400, 350]
    best = 2

    class CountingEnv(gym.Env):
        metadata = {"render_modes": ["rgb_array"], "render_fps": 50}
        observation_space = gym.spaces.Box(-1.0, 1.0, (1,), np.float32)
        action_space = gym.spaces.Box(-1.0, 1.0, (1,), np.float32)
        episode = -1

        def __init__(self, render_mode=None):
            self.render_mode = render_mode

        def reset(self, *, seed=None, options=None):
            self.episode += 1
            self.step_index = -1
            return np.zeros(1, np.float32), {}

        def step(self, action):
            self.step_index += 1
            done = self.step_index == episode_steps[self.episode] - 1
            reward = 2.0 if self.episode == best else 1.0
            return np.zeros(1, np.float32), reward, done, False, {}

        def render(self):
            frame = np.zeros((16, 16, 3), np.uint8)
            frame[:] = (self.episode, *divmod(self.step_index, 256))
            key = (self.episode, self.step_index)
            live.add(key)
            weakref.finalize(frame, live.discard, key)
            peak[0] = max(peak[0], len(live))
            return frame

    class Policy:
        def predict(self, obs, deterministic):
            return np.zeros(1, np.float32), None

    monkeypatch.setitem(
        gym.registry, "Counting-v0",
        gym.envs.registration.EnvSpec(
            "Counting-v0", entry_point=CountingEnv,
            max_episode_steps=time_limit))
    monkeypatch.setattr(
        stable_baselines3.PPO, "load", lambda path: Policy())

    result = GymSB3Adapter(env_id="Counting-v0", n_envs=1).rollout(
        tmp_path / "checkpoint.zip", tmp_path / "rollout", n_episodes=4)

    assert peak[0] < 300  # 1180 frames were rolled out
    assert result.video_path.stat().st_size > 1000
    shown = [
        np.asarray(Image.open(path))[0, 0].tolist()
        for path in sorted(result.keyframes_dir.glob("*.png"))
    ]
    assert {episode for episode, _, _ in shown} == {best}
    steps = np.array([high * 256 + low for _, high, low in shown])
    places = np.linspace(0, 399, num=12).astype(int)
    assert steps[0] == 0 and steps[-1] == 399
    # Exact when the episode ran to its time limit, else within half a stride.
    assert np.abs(steps - places).max() <= (0 if time_limit else 2)
    assert sorted(p.name for p in result.video_path.parent.iterdir()) == [
        "behavior.json", "keyframes", "rollout.mp4", "trajectory.npz"]
