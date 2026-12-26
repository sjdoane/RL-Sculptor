"""A world admitted on one machine must run on another, and only that world.

MuJoCo's compiled numbers differ in their last digits between processors, so a
second machine is played here by moving every compile by one rounding step.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.tasks.registry import load_env_cfg

from sculptor.world.compiler import (
    ResolvedEvaluation,
    WorldCompileError,
    apply_world_selection,
    compile_world,
    verify_resolved_evaluation,
)
from sculptor.world.project import (
    WorldProjectService,
    WorldPromotionError,
    WorldVariationEdit,
    apply_world_variation_edits,
)
from tests.test_world_compiler_gates import _task, _world
from tests.test_world_project import _admissible_world_task, _project

ROBOT_XML = """
<mujoco>
  <asset><mesh name="shell" file="shell.obj"/></asset>
  <worldbody>
    <body name="trunk">
      <freejoint name="root"/>
      <geom name="shell" type="mesh" mesh="shell" mass="2"/>
      <body name="shin" pos="0 0 -0.2">
        <joint name="knee" axis="0 1 0" range="-1 1"/>
        <geom name="shin" type="capsule" size="0.02" fromto="0 0 0 0 0 -0.2"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""
SHELL_OBJ = """
v 0 0 0
v 0.1 0 0
v 0 0.1 0
v 0 0 0.1
f 1 3 2
f 1 2 4
f 1 4 3
f 2 3 4
"""


def _move_to_another_machine(monkeypatch: pytest.MonkeyPatch) -> None:
    compile_here = mujoco.MjSpec.compile

    def compile_there(spec, *args, **kwargs):
        model = compile_here(spec, *args, **kwargs)
        model.body_inertia[:] = np.nextafter(model.body_inertia, np.inf)
        return model

    monkeypatch.setattr(mujoco.MjSpec, "compile", compile_there)


@pytest.fixture
def own_robot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A robot from the user's own descriptor, robot file and mesh."""
    folder = tmp_path / "robot"
    folder.mkdir()
    (folder / "robot.xml").write_text(ROBOT_XML, encoding="utf-8")
    (folder / "shell.obj").write_text(SHELL_OBJ, encoding="utf-8")
    motor = {"stiffness": 20.0, "damping": 1.0, "effort_limit": 5.0,
             "armature": 0.01}

    def factory() -> EntityCfg:
        return EntityCfg(
            spec_fn=lambda: mujoco.MjSpec.from_file(str(folder / "robot.xml")),
            articulation=EntityArticulationInfoCfg(actuators=(
                BuiltinPositionActuatorCfg(
                    target_names_expr=("knee",), **motor),)),
        )

    monkeypatch.setitem(
        sys.modules, "own_robot", SimpleNamespace(factory=factory))
    descriptor = folder / "robot.json"
    descriptor.write_text(json.dumps({
        "capability_id": "own:hopper", "asset_id": "own_hopper",
        "asset_hash": "own", "asset_factory": "own_robot:factory",
        "root_body": "trunk", "body_roles": {"torso": ["trunk"]},
        "capabilities": ["locomotion"],
        "supported_commands": ["robot_to_region"],
        "supported_observations": [
            "proprioception", "object_relative", "region_relative"],
        "geometry": {
            "standing_height_m": 0.3, "leg_length_m": 0.2,
            "foot_length_m": 0.05, "reach_radius_m": 0.2,
            "max_step_height_m": 0.1, "max_gap_m": 0.1,
        },
        "actuator_profile": {
            "profile_id": "own_motor", "model": "dc_motor_back_emf",
            "velocity_limits_rad_s": {"knee": 20.0},
        },
    }), encoding="utf-8")
    world, task = _world(robot="own:hopper"), _task(robot="own:hopper")
    world["shared"]["robot"] = {
        "capability_id": "own:hopper", "required_capabilities": ["locomotion"],
        "descriptor_path": str(descriptor),
    }
    task["shared"]["contacts"]["desired"] = []
    compiled = compile_world(world, task, materialize_dir=tmp_path / "assets")
    manifest = compiled.resolved_eval.with_admission({"ok": True})

    def verify(manifest: ResolvedEvaluation = manifest) -> None:
        verify_resolved_evaluation(
            world, task, compiled.channel_catalog, manifest.to_dict(),
            asset_base=tmp_path)

    return SimpleNamespace(
        folder=folder, motor=motor, manifest=manifest, verify=verify)


def test_only_the_same_robot_passes_on_another_machine(
    own_robot, monkeypatch: pytest.MonkeyPatch,
) -> None:
    own_robot.verify()
    _move_to_another_machine(monkeypatch)
    own_robot.verify()

    changes = [
        ("robot.xml", 'mass="2"', 'mass="2.000000000001"'),
        ("robot.xml", 'range="-1 1"', 'range="-1 1.001"'),
        ("robot.xml", 'type="capsule" size="0.02"',
         'type="capsule" size="0.021"'),
        ("robot.xml", '<body name="shin"',
         '<geom name="extra" size="0.01" mass="0"/><body name="shin"'),
        ("shell.obj", "v 0.1 0 0", "v 0.1001 0 0"),
        ("robot.json", '"standing_height_m": 0.3', '"standing_height_m": 0.4'),
    ]
    for name, old, new in changes:
        path = own_robot.folder / name
        original = path.read_text(encoding="utf-8")
        assert old in original
        path.write_text(original.replace(old, new), encoding="utf-8")
        with pytest.raises(WorldCompileError, match="robot"):
            own_robot.verify()
        path.write_text(original, encoding="utf-8")
    for name in own_robot.motor:
        original = own_robot.motor[name]
        own_robot.motor[name] = original * 1.001
        with pytest.raises(WorldCompileError, match="robot asset differs"):
            own_robot.verify()
        own_robot.motor[name] = original
    own_robot.verify()

    versions = {**own_robot.manifest.dependency_versions, "mujoco": "0.0.0"}
    tampered = {**own_robot.manifest.to_dict(), "dependency_versions": versions}
    with pytest.raises(WorldCompileError, match="hash mismatch"):
        ResolvedEvaluation.from_dict(tampered)


def test_a_manifest_from_before_keeps_its_hash_and_its_check(
    own_robot, monkeypatch: pytest.MonkeyPatch,
) -> None:
    values = own_robot.manifest.to_dict()
    for name in ("robot_source_hash", "installed_base_robot_source_hash",
                 "manifest_hash", "manifest_version"):
        assert values.pop(name)
    before = ResolvedEvaluation.build(**values)
    assert not {"robot_source_hash", "installed_base_robot_source_hash"} & \
        before.to_dict().keys()
    assert ResolvedEvaluation.from_dict(before.to_dict()) == before
    own_robot.verify(before)
    _move_to_another_machine(monkeypatch)
    with pytest.raises(WorldCompileError, match="composed robot asset differs"):
        own_robot.verify(before)


def _admitted(tmp_path: Path, *, rough: bool = False) -> WorldProjectService:
    project = _project(tmp_path)
    world, task = _admissible_world_task()
    if rough:
        terrain = _world(generated=True)["shared"]["terrain"]
        terrain["layout"]["tile_size_m"] = [12.0, 12.0]
        world["shared"]["terrain"] = terrain
    world["shared"]["objects"]["ball"]["nominal"]["mass_kg"] = 0.2
    world["train"]["variations"] = [{
        "id": "ball_mass",
        "target": "/shared/objects/ball/nominal/mass_kg",
        "class": "model_field",
        "distribution": {"kind": "uniform", "low": 0.15, "high": 0.25},
    }]
    service = WorldProjectService(project)
    service.admit_and_promote(
        world=world, task=task, clarifications={},
        evaluation_lineage="eval-other-machine")
    return service


def _edit(service: WorldProjectService, low: float) -> dict:
    return apply_world_variation_edits(
        service.project_dir,
        [WorldVariationEdit("ball_mass", {
            "kind": "uniform", "low": low, "high": 0.3})],
        service=service)


def test_training_starts_and_edits_continue_on_another_machine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _admitted(tmp_path, rough=True)
    _move_to_another_machine(monkeypatch)
    for low in (0.1, 0.12):
        result = _edit(service, low)
        assert result["selection"], result["rejected"]
    selection = service.store.env_dir / "selection_current.json"
    for train in (True, False):
        apply_world_selection(
            load_env_cfg("Mjlab-Velocity-Flat-Unitree-G1"), selection,
            train=train)


def test_an_edit_on_another_machine_still_refuses_a_changed_robot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mjlab.asset_zoo import robots

    service = _admitted(tmp_path)
    before = service.store.read_selection()
    _move_to_another_machine(monkeypatch)
    stock = robots.get_g1_robot_cfg

    def heavier_rotor() -> EntityCfg:
        robot = copy.deepcopy(stock())
        robot.articulation.actuators[0].armature *= 1.01
        return robot

    monkeypatch.setattr(robots, "get_g1_robot_cfg", heavier_rotor)
    with pytest.raises(WorldPromotionError, match="robot_asset_hash"):
        _edit(service, 0.1)
    assert service.store.read_selection() == before


@pytest.mark.parametrize("command", ["rollout", "train"])
def test_a_policy_from_a_graphics_card_is_loaded_onto_this_device(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str,
) -> None:
    from unittest.mock import MagicMock

    import mjlab.envs
    import mjlab.rl
    import mjlab.tasks.registry

    from sculptor.adapters import _mjlab_runner

    class Loaded(Exception):
        pass

    class Runner:
        def __init__(self, *_args):
            pass

        def load(self, _path, load_cfg=None, map_location=None):
            raise Loaded(map_location)

    monkeypatch.setattr(mjlab.envs, "ManagerBasedRlEnv", MagicMock())
    monkeypatch.setattr(mjlab.rl, "RslRlVecEnvWrapper", MagicMock())
    monkeypatch.setattr(
        mjlab.tasks.registry, "load_runner_cls", lambda _task_id: Runner)
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"policy")
    policy = (
        ["--checkpoint-path", str(checkpoint), "--n-episodes", "1"]
        if command == "rollout"
        else ["--load-pretrained-policy", str(checkpoint), "--num-envs", "1"]
    )
    monkeypatch.setattr(sys, "argv", [
        "runner", command, "--task-id", "Mjlab-Velocity-Flat-Unitree-G1",
        *policy, "--output-dir", str(tmp_path / "out"), "--device", "cpu",
    ])
    # Training wraps the loader's error in its own.
    with pytest.raises((Loaded, RuntimeError), match="cpu$|Loaded: cpu"):
        _mjlab_runner.main()
