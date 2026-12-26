"""A goal that names a leg is checked against an example that uses that leg.

The built-in kick used only the left leg and the built-in jump had no feet, so correct
scores for "kick with the right leg" and "hop on one leg" were refused."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sculptor.eval.metric_calibration import kick_required_losers
from sculptor.eval.metric_validate import (
    _archetypes,
    named_leg_examples,
    validate_generated_metric,
)

RIGHT = "Kick forward with the right leg."
LEFT = "Kick forward with the left leg."

# One leg swings its foot forward and up while the robot stands still and upright.
ONE_LEG_KICK = '''import numpy as np
REQUIRED_JOINT_ROLES = ["SIDE_knee"]
def compute_spec(arrays, behavior, meta):
    jv = arrays.get("joint_vel"); grav = arrays.get("projected_gravity_b")
    root = arrays.get("root_link_pos_w"); foot = arrays.get("SIDE_foot_pos_b")
    other = arrays.get("OTHER_foot_pos_b")
    roles = (meta or {}).get("joint_roles", {})
    if jv is None or grav is None or root is None or foot is None or other is None:
        return {"spec_score": 0.0}
    if "SIDE_knee" not in roles:
        return {"spec_score": 0.0}
    up = float(np.mean(grav[..., 2] < -0.85))
    xy = root[..., :2]
    drift = float(np.linalg.norm(xy.max(0) - xy.min(0), axis=-1).mean())
    reach = np.clip((foot[..., 0] - foot[:1, :, 0]).max(0) / 0.4, 0.0, 1.0)
    planted = np.exp(-np.abs(other - other[:1]).max(axis=(0, 2)) / 0.2)
    burst = 1.0 - np.exp(-np.abs(jv[..., roles["SIDE_knee"]]).max(0) / 8.0)
    score = up * np.exp(-drift / 0.4) * (reach * planted * burst).mean()
    return {"spec_score": float(np.clip(score, 0.0, 1.0))}
'''


# The body leaves the ground again and again, pushed off by one foot only.
ONE_LEG_HOP = '''import numpy as np
def compute_spec(arrays, behavior, meta):
    grav = arrays.get("projected_gravity_b"); root = arrays.get("root_link_pos_w")
    foot = arrays.get("SIDE_foot_pos_w"); other = arrays.get("OTHER_foot_pos_w")
    if grav is None or root is None or foot is None or other is None:
        return {"spec_score": 0.0}
    up = float(np.mean(grav[..., 2] < -0.85))
    lifted = (other[..., 2] > 0.12).mean(0)
    hops = ((foot[1:, :, 2] > 0.1) & (foot[:-1, :, 2] <= 0.1)).sum(0)
    return {"spec_score": float(up * (lifted * np.clip(hops / 3.0, 0.0, 1.0)).mean())}
'''


def _metric(side: str, source: str = ONE_LEG_KICK) -> str:
    other = "left" if side == "right" else "right"
    return source.replace("SIDE", side).replace("OTHER", other)


def _validate(tmp_path: Path, source: str, goal: str) -> dict:
    path = tmp_path / "metric.py"
    path.write_text(source, encoding="utf-8")
    return validate_generated_metric(source, path, behavior_goal=goal, robot_hint="g1")


@pytest.mark.parametrize("goal, side", [(RIGHT, "right"), (LEFT, "left")])
def test_a_correct_score_for_the_named_leg_is_accepted(tmp_path, goal, side):
    verdict = _validate(tmp_path, _metric(side), goal)
    assert verdict["ok"], verdict["reasons"]


@pytest.mark.parametrize("goal, side", [(RIGHT, "left"), (LEFT, "right")])
def test_a_score_for_the_wrong_leg_is_refused(tmp_path, goal, side):
    assert not _validate(tmp_path, _metric(side), goal)["ok"]


@pytest.mark.parametrize("rewarded", [
    'arrays["OTHER_foot_pos_w"][..., 2] > 0.12',
    'arrays["SIDE_foot_pos_w"][..., 2] > 0.12',
], ids=["stands on one leg", "lifts the leg"])
def test_a_hop_score_without_a_hop_is_refused(tmp_path, rewarded):
    source = _metric("right", f'''import numpy as np
def compute_spec(arrays, behavior, meta):
    if arrays.get("right_foot_pos_w") is None or arrays.get("left_foot_pos_w") is None:
        return {{"spec_score": 0.0}}
    return {{"spec_score": float(({rewarded}).any(0).mean())}}
''')
    assert not _validate(tmp_path, source, "Hop in place on the right leg.")["ok"]


def test_a_right_kick_score_that_ignores_direction_is_refused(tmp_path):
    source = _metric("right").replace(
        "(foot[..., 0] - foot[:1, :, 0]).max(0)", "np.abs(foot[..., 0] - foot[:1, :, 0]).max(0)")
    verdict = _validate(tmp_path, source, RIGHT)
    assert not verdict["ok"]
    assert any("active_kick_behind" in r for r in verdict["reasons"]), verdict["reasons"]


@pytest.mark.parametrize("goal, side, accepted", [
    ("Hop in place on the right leg.", "right", True),
    ("Hop in place on one leg.", "right", True),
    ("Hop in place on the left leg.", "left", True),
    ("Hop in place on the left leg.", "right", False),
    ("Hop in place.", "right", False),
])
def test_a_one_leg_hop_score_needs_a_one_leg_goal(tmp_path, goal, side, accepted):
    verdict = _validate(tmp_path, _metric(side, ONE_LEG_HOP), goal)
    assert verdict["ok"] is accepted, verdict["reasons"]


KICKS = {"active_kick", "active_kick_behind", "one_leg_balance", "partial_kick"}


@pytest.mark.parametrize("goal, changed", [
    (RIGHT, KICKS),
    ("A right front kick", KICKS),
    ("Stand on the left foot and kick with the right leg", KICKS),
    ("Hop forward on one leg", {"active_jump", "still", "leg_lifts"}),
    (LEFT, set()),
    ("Kick forward while standing on the right leg", set()),
    ("Keep the right foot planted and kick forward", set()),
    ("Kick with the right leg, then kick with the left leg", set()),
    ("Turn right then kick", set()),
    ("Hop in place", set()),
    ("Balance on one leg", set()),
    (None, set()),
])
def test_only_goals_that_name_the_leg_change_the_examples(goal, changed):
    assert set(named_leg_examples(_archetypes(), goal)) == changed


def test_launch_cheats_use_the_named_leg():
    names = [f"{side}_{joint}_joint" for side in ("left", "right") for joint in (
        "hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
    left = kick_required_losers(names, LEFT, "Unitree-G1")
    right = kick_required_losers(names, RIGHT, "Unitree-G1")
    assert left and [c["name"] for c in left] == [c["name"] for c in right]
    for a, b in zip(left, right):
        np.testing.assert_array_equal(
            a["arrays"]["left_foot_pos_b"], b["arrays"]["right_foot_pos_b"])
        np.testing.assert_array_equal(
            a["arrays"]["joint_pos"][..., :6], b["arrays"]["joint_pos"][..., 6:])
