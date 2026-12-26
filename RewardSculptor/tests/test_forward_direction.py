"""A "walk forward" metric must tell forward from backward and sideways.

Forward is where the robot itself faces, so it is read from the body-frame
velocity. That is signed, and turning the whole walk does not change it.
"""
from __future__ import annotations

import numpy as np
import pytest
from sculptor.eval import partition_gate as pg
from sculptor.eval.generated_metric import load_generated_metric
from sculptor.eval.ladder_synth import MotionSpec, render_rung
from sculptor.eval.metric_axioms import _add_travel, _yaw_rotate, check_metric_axioms
from sculptor.eval.metric_calibration import calibrate_metric
from sculptor.eval.metric_validate import (
    _NAMES_12,
    _archetypes,
    redirect_walk,
    validate_generated_metric,
    with_body_velocity,
)
from sculptor.prompts import load_prompt
from sculptor.refs.convert import clip_to_arrays

import tests.test_generated_metric as TG

BODY_FORWARD = TG.GOOD
BODY_BACKWARD = TG.GOOD.replace("max(0.0, float(", "max(0.0, -float(")
WORLD_FORWARD = TG.DISTANCE_ONLY.replace(
    "float(np.linalg.norm(root[-1, :, :2].mean(0) - root[0, :, :2].mean(0)))",
    "max(0.0, float((root[-1, :, 0] - root[0, :, 0]).mean()))")
BEHAVIOR = {"max_episode_steps": 120, "rollout_num_envs": 4, "step_dt": 0.02}


def _validate(tmp_path, source, goal):
    path = tmp_path / "metric.py"
    path.write_text(source, encoding="utf-8")
    return validate_generated_metric(source, path, behavior_goal=goal), path


def test_body_forward_metric_passes_and_rejects_other_directions(tmp_path):
    result, path = _validate(tmp_path, BODY_FORWARD, "Walk forward at a steady pace")
    assert result["ok"], result["reasons"]
    assert result["walk_axis"] == "+x"
    assert result["axioms"]["axioms"]["forward_only"] is True

    fn, walk = load_generated_metric(path), _archetypes()["walker"]
    meta = {"joint_names": list(_NAMES_12)}
    assert fn(walk, BEHAVIOR, meta)["spec_score"] > 0.5
    for deg in (180.0, 90.0, -90.0):
        turned = fn(redirect_walk(walk, deg), BEHAVIOR, meta)
        assert turned["spec_score"] < 0.01, deg


def test_direction_blind_metric_is_rejected_for_a_forward_goal(tmp_path):
    result, _ = _validate(
        tmp_path, TG.DISTANCE_ONLY, "Walk forward at a steady pace")
    assert not result["ok"]
    assert result["axioms"]["axioms"]["forward_only"] is False
    (reason,) = result["reasons"]
    assert reason.startswith("[axiom:forward_only]")
    assert "root_link_lin_vel_b[..., 0]" in reason


@pytest.mark.parametrize("distance,forward_only", [
    ("np.maximum(0.0, vel[..., 0].sum(0) * 0.02)", True),
    ("np.linalg.norm(root[-1, :, :2] - root[0, :, :2], axis=-1)", False),
])
def test_walk_then_stop_is_checked_on_its_own_walk(tmp_path, distance, forward_only):
    """The battery's constant walks never stop, so they score zero here and
    prove nothing; the prompt's own walk has to be the one replayed."""
    source = f'''import numpy as np
def compute_spec(arrays, behavior, meta):
    root = arrays.get("root_link_pos_w"); vel = arrays.get("root_link_lin_vel_b")
    if root is None or vel is None:
        return {{"spec_score": 0.0}}
    stopped = np.abs(np.diff(root[-20:], axis=0)).max((0, 2)) < 0.001
    dist = {distance}
    return {{"spec_score": float(((1.0 - np.exp(-dist / 0.3)) * stopped).mean())}}
'''
    result, _ = _validate(tmp_path, source, "walk forward and then stand still")
    assert result["archetype_scores"]["walker"] == 0.0
    assert result["archetype_scores"]["prompt_competent"] > 0.9
    assert result["axioms"]["axioms"]["forward_only"] is forward_only
    assert result["axioms"]["details"]["forward_only"]["forward"] > 0.9


def test_world_axis_metric_still_fails_the_heading_check(tmp_path):
    result, _ = _validate(tmp_path, WORLD_FORWARD, "Walk forward at a steady pace")
    assert not result["ok"]
    assert result["axioms"]["axioms"]["yaw_rotation_invariant"] is False
    assert result["axioms"]["axioms"]["forward_only"] is True


@pytest.mark.parametrize("source,goal", [
    (TG.GOOD_KICK, "kick forward with one leg"),
    (TG.GOOD_JUMP, "jump up"),
    (TG.DISTANCE_ONLY, "stand still"),
    (TG.DISTANCE_ONLY, "squat down and stand back up"),
    (TG.DISTANCE_ONLY, "strafe left while walking"),
    (TG.DISTANCE_ONLY, "walk in place"),
    (TG.DISTANCE_ONLY, "walk forward without drifting backwards"),
])
def test_other_goals_get_no_direction_check(tmp_path, source, goal):
    result, _ = _validate(tmp_path, source, goal)
    assert result["walk_axis"] is None
    assert "forward_only" not in result["axioms"]["axioms"]


@pytest.mark.parametrize("axis,goal", [
    ("+x", "Walk forward at a steady pace while staying upright."),
    ("+x", "Walk forward, stay upright, and recover from a low crouch when possible."),
    ("+x", "walk forward while resisting shoves from behind"),
    ("+x", "march ahead with high knees"),
    ("-x", "walk backwards slowly"),
    ("-x", "run in reverse"),
    # No direction named.
    (None, "walk"),
    (None, "run fast"),
    (None, "jog on the spot"),
    (None, "run on a treadmill"),
    (None, "walk in a circle"),
    (None, "walk in a figure eight"),
    (None, "run laps around the cone"),
    (None, "zigzag run between cones"),
    (None, "walk and turn 180 degrees"),
    (None, "turn around while walking"),
    (None, "walk to a random target position"),
    (None, "walk toward the ball"),
    (None, "walk omnidirectionally"),
    (None, "track velocity commands while walking"),
    (None, "shuttle run between two lines"),
    (None, "walk back and forth"),
    (None, "walk while resisting shoves from behind"),
    # The direction belongs to a fall or a push, not to the walking.
    (None, "walk without falling backward"),
    (None, "walk and recover from a backward push"),
    # Both directions named.
    (None, "walk forward then backward"),
    # A direction named together with a turn, side, path or return.
    (None, "walk forward and then turn left"),
    (None, "walk forward in a circle"),
    (None, "walk forward along a curved path"),
    (None, "walk forward and then return to the start"),
    (None, "sidestep left while facing forward"),
    (None, "walk diagonally forward"),
    (None, "walk backward around the cone"),
])
def test_only_a_goal_that_names_one_direction_gets_the_check(tmp_path, axis, goal):
    result, _ = _validate(tmp_path, BODY_FORWARD, goal)
    assert result["walk_axis"] == axis
    assert ("forward_only" in result["axioms"]["axioms"]) is (axis == "+x")


def test_direction_check_is_off_for_direct_callers(tmp_path):
    path = tmp_path / "metric.py"
    path.write_text(TG.DISTANCE_ONLY, encoding="utf-8")
    result = check_metric_axioms(load_generated_metric(path), family="locomotion")
    assert result["ok"] and "forward_only" not in result["axioms"]


def test_backward_goal_accepts_and_calibrates_the_signed_metric(tmp_path):
    goal = "Walk backward slowly"
    result, path = _validate(tmp_path, BODY_BACKWARD, goal)
    assert result["ok"], result["reasons"]
    assert result["walk_axis"] == "-x"
    assert calibrate_metric(path, "go1_trot", walk_axis="-x")["ok"]
    assert not calibrate_metric(path, "go1_trot")["ok"]

    # Direction-blind metrics for this goal are accepted as before; one that
    # scores the opposite direction is not.
    assert _validate(tmp_path, TG.DISTANCE_ONLY, goal)[0]["ok"]
    assert not _validate(tmp_path, BODY_FORWARD, goal)[0]["ok"]


def _assert_velocity_matches_path(arrays, label=""):
    root, velocity = arrays["root_link_pos_w"], arrays["root_link_lin_vel_b"]
    # Trapezoid sum of m/s over 0.02 s steps gives the travelled path back.
    travelled = ((velocity[1:] + velocity[:-1]) / 2 * 0.02).sum(0)
    np.testing.assert_allclose(
        travelled[..., :2], (root[-1] - root[0])[..., :2], atol=0.05, err_msg=label)


def test_made_up_rollouts_carry_the_velocity_of_their_path():
    arche = _archetypes()
    for name, arrays in arche.items():
        _assert_velocity_matches_path(arrays, name)
    assert arche["walker"]["root_link_lin_vel_b"][..., 0].mean() > 0.2
    _assert_velocity_matches_path(_add_travel(arche["still"]), "added travel")
    foot = np.array([0.2, 0.1, -0.6])
    walk = {**arche["walker"],
            "left_foot_pos_w": arche["walker"]["root_link_pos_w"] + foot}
    turned = redirect_walk(walk, 180.0)
    _assert_velocity_matches_path(turned, "backward")
    assert turned["root_link_lin_vel_b"][..., 0].mean() < -0.2
    np.testing.assert_allclose(      # the feet stay under the robot
        turned["left_foot_pos_w"] - turned["root_link_pos_w"],
        np.broadcast_to(foot, walk["left_foot_pos_w"].shape), atol=1e-12)
    arrays, _, _ = render_rung(MotionSpec(forward_speed_mps=0.8), list(_NAMES_12))
    np.testing.assert_allclose(arrays["root_link_lin_vel_b"][..., 0], 0.8, atol=1e-6)
    # Turning the whole walk, robot included, leaves the body frame alone.
    np.testing.assert_array_equal(
        _yaw_rotate(arche["walker"])["root_link_lin_vel_b"],
        arche["walker"]["root_link_lin_vel_b"])


def test_reference_clip_velocity_uses_the_clips_own_orientation():
    steps, fps = 40, 50.0
    clip = {
        "fps": fps, "root_pos_z": np.full(steps, 0.75),
        # Facing world +y and walking along world +y at 1 m/s: forward.
        "root_pos_xy": np.stack([np.zeros(steps), np.arange(steps) / fps], axis=1),
        "root_quat_wxyz": np.tile(
            [np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)], (steps, 1)),
    }
    velocity = clip_to_arrays(clip, n_envs=2)[0]["root_link_lin_vel_b"]
    np.testing.assert_allclose(velocity, np.broadcast_to(
        [1.0, 0.0, 0.0], (steps, 2, 3)), atol=1e-9)
    # Without an orientation the body frame is unknown.
    del clip["root_quat_wxyz"]
    assert "root_link_lin_vel_b" not in clip_to_arrays(clip)[0]


@pytest.mark.parametrize("array", ["root_link_pos_w", "root_link_lin_vel_b"])
def test_reward_forward_speed_is_held_out_for_either_array(array):
    for name in ("base_lin_vel_b", "base_horizontal_speed"):
        assert pg.observable_of(name, {array}) == array
        assert name in pg.held_out_channels({array})
        assert pg.observable_of(name, {"joint_vel"}) is None


@pytest.mark.parametrize(
    "prompt", ["gen_objective_metric", "review_objective_metric"])
def test_author_and_reviewer_name_the_same_forward_signal(prompt):
    assert "root_link_lin_vel_b[..., 0]" in load_prompt(prompt)


@pytest.mark.parametrize("gravity,speed", [
    ((0.0, 0.0, -1.0), (1.0, 0.0, 0.0)),   # upright: its own forward axis
    ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),    # on hands and knees: its own up axis
    ((-1.0, 0.0, 0.0), (0.0, 0.0, -1.0)),  # on its back
])
def test_the_robot_frame_speed_leans_with_the_body(gravity, speed):
    path = np.zeros((50, 1, 3))
    path[..., 0] = np.arange(50)[:, None] * 0.02  # 1 m/s along the world's x
    walk = with_body_velocity({
        "root_link_pos_w": path,
        "projected_gravity_b": np.tile(np.array(gravity), (50, 1, 1))})
    assert np.allclose(walk["root_link_lin_vel_b"], speed)
