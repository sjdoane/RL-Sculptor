"""The validator's example has to show the motion the goal asks for."""
import numpy as np
import pytest

from sculptor.eval.metric_validate import (
    _abstract_objective_probe,
    resolve_behavior_family,
    validate_generated_metric,
)

GOAL = "Stand up from lying on the back."


def _metric(score: str) -> str:
    return f'''import numpy as np
ABSTRACT_OBJECTIVE = {{"phases": ["recover"]}}
def compute_spec(arrays, behavior, meta):
    g = arrays.get("projected_gravity_b"); root = arrays.get("root_link_pos_w")
    vel = arrays.get("joint_vel")
    if g is None or root is None or vel is None:
        return {{"spec_score": 0.0}}
    up = np.clip(-g[..., 2], 0.0, 1.0); z = root[..., 2]
    return {{"spec_score": float(np.clip({score}, 0.0, 1.0))}}
'''


GET_UP = ("((z[-15:].min(0) > 0.6) * (up[-15:].min(0) > 0.85)"
          " * np.clip((z[-15:].mean(0) - z[:10].mean(0)) / 0.4, 0.0, 1.0)).mean()")


def _validate(tmp_path, score, goal=GOAL):
    path = tmp_path / "metric.py"
    path.write_text(_metric(score), encoding="utf-8")
    return validate_generated_metric(
        path.read_text(encoding="utf-8"), path, behavior_goal=goal)


@pytest.mark.parametrize("goal", [
    GOAL,
    "Get up from the floor.",
    "stand up from a prone pose and hold a stable upright posture",
])
def test_a_correct_get_up_metric_is_accepted(tmp_path, goal):
    result = _validate(tmp_path, GET_UP, goal)
    assert result["ok"], result["reasons"]
    assert result["archetype_scores"]["prompt_competent"] > 0.9


@pytest.mark.parametrize("score", [
    "up.mean()",                                   # already standing
    "(z[-15:].mean(0) / 0.7).mean()",              # tall, never rose
    "(np.abs(vel).mean() / 3.0)",                  # flailing
    "1.0 - up[:10].mean()",                        # only lies down
    "1.0",
])
def test_metrics_that_do_not_need_a_get_up_stay_rejected(tmp_path, score):
    assert not _validate(tmp_path, score)["ok"]


def test_example_rises_from_the_ground_and_stays_up():
    for goal, facing in ((GOAL, -1.0), ("stand up from a prone pose", 1.0)):
        probe = _abstract_objective_probe(["recover"], behavior_goal=goal)
        gravity, height = probe["projected_gravity_b"], probe["root_link_pos_w"][..., 2]
        assert np.all(gravity[0, :, 0] == facing) and np.all(height[0] == 0.10)
        assert np.allclose(gravity[-60:, :, 2], -1.0)
        assert np.allclose(height[-60:], 0.70)
        assert np.allclose(np.linalg.norm(gravity, axis=-1), 1.0)
        assert np.allclose(probe["left_foot_pos_w"][..., 2], 0.0)


@pytest.mark.parametrize("goal", [
    "stand upright without lying down",
    "stand up straight and wave",
    "lift one foot from the ground and stand",
    "crouch, then stand up",
])
def test_goals_that_start_standing_keep_their_example(goal):
    probe = _abstract_objective_probe(["recover"], behavior_goal=goal)
    assert np.all(probe["root_link_pos_w"][..., 2] == 0.55)
    assert np.all(probe["projected_gravity_b"][..., 2] == -1.0)


BALANCE = ("((left != right)[-250:].min(0) * (up[-250:].min(0) > 0.85)).mean()"
           " if len(z) >= 250 else 0.0")


def _balance(score):
    return _metric(score).replace("    up = ", """    left = arrays.get("left_foot_contact"); right = arrays.get("right_foot_contact")
    if left is None or right is None:
        return {"spec_score": 0.0}
    up = """, 1).replace("recover", "dwell")


@pytest.mark.parametrize("goal", [
    "Balance on one leg for five seconds.",
    "Balance on its left leg for 5 seconds.",
])
def test_a_correct_one_leg_metric_is_accepted(tmp_path, goal):
    path = tmp_path / "metric.py"
    path.write_text(_balance(BALANCE), encoding="utf-8")
    result = validate_generated_metric(
        path.read_text(encoding="utf-8"), path, behavior_goal=goal)
    assert result["ok"], result["reasons"]
    path.write_text(_balance("up.mean()"), encoding="utf-8")
    assert not validate_generated_metric(
        path.read_text(encoding="utf-8"), path, behavior_goal=goal)["ok"]


@pytest.mark.parametrize("goal,lifted", [
    ("Balance on one leg for five seconds.", "left"),
    ("Stand on the right foot", "left"),
    ("Balance on its left leg for 5 seconds.", "right"),
])
def test_one_leg_example_lifts_the_other_foot(goal, lifted):
    probe = _abstract_objective_probe(["dwell"], behavior_goal=goal)
    other = "right" if lifted == "left" else "left"
    assert np.all(probe[f"{lifted}_foot_contact"][-30:] == 0.0)
    assert np.all(probe[f"{other}_foot_contact"] == 1.0)
    assert np.allclose(probe[f"{lifted}_foot_pos_w"][-1, :, 2], 0.25)
    assert np.allclose(probe[f"{other}_foot_pos_w"][..., 2], 0.0)


def test_only_a_one_leg_balance_leaves_the_cartpole_family():
    assert resolve_behavior_family("Balance on one leg for five seconds.") is None
    assert resolve_behavior_family("balance the pole") == "cartpole"
    assert resolve_behavior_family("keep the balance") == "cartpole"


HEADER = """    w = arrays.get("root_link_ang_vel_b"); mask = arrays.get("first_episode_valid_mask")
    if w is None or mask is None or not mask.all():
        return {"spec_score": 0.0}
    turned = np.abs(w[..., 2].sum(0)) * 0.02; lean = (1.0 - g[..., 2] * -1.0).max(0)
    forward = root[-1, :, 0] - root[0, :, 0]
    up = """
MOTIONS = {
    "turn": ("Turn around in place.", ["tilt", "dwell"],
             "((turned > 2.5) * (up.min(0) > 0.8)).mean()"),
    "push": ("Recover balance after a push.", ["recover"],
             "((lean > 0.05) * (up[-30:].min(0) > 0.9)).mean()"),
    "crawl": ("Crawl forward on hands and knees.", ["crouch", "move_forward"],
              "((forward > 0.5) * (np.median(up, 0) < 0.7)).mean()"),
}


def _accepted(tmp_path, kind, score):
    goal, phases, _ = MOTIONS[kind]
    path = tmp_path / "metric.py"
    path.write_text(_metric(score).replace("    up = ", HEADER, 1).replace(
        '["recover"]', repr(phases)), encoding="utf-8")
    return validate_generated_metric(
        path.read_text(encoding="utf-8"), path, behavior_goal=goal)


@pytest.mark.parametrize("kind", MOTIONS)
def test_a_correct_turn_push_or_crawl_metric_is_accepted(tmp_path, kind):
    result = _accepted(tmp_path, kind, MOTIONS[kind][2])
    assert result["ok"], result["reasons"]
    assert result["archetype_scores"]["prompt_competent"] == 1.0
    assert result["archetype_scores"]["prompt_standing"] == 0.0


@pytest.mark.parametrize("kind,score", [
    ("turn", "up.mean()"), ("turn", "(np.abs(vel).max((0, 2)) > 1.0).mean()"),
    ("push", "up.mean()"), ("push", "(up[-30:].min(0) > 0.9).mean()"),
    ("push", "1.0 - up[-30:].mean()"),
    ("crawl", "(forward > 0.5).mean()"), ("crawl", "1.0 - up.mean()"),
])
def test_metrics_that_skip_the_turn_push_or_crawl_stay_rejected(tmp_path, kind, score):
    assert not _accepted(tmp_path, kind, score)["ok"]


@pytest.mark.parametrize("goal,degrees", [
    ("Turn around in place.", 180), ("Turn left.", 90), ("Turn right in place", -90),
    ("Spin around", 360), ("Rotate 45 degrees to the right", -45),
    ("turn counter-clockwise on the spot", 180), ("do a quarter turn", 90),
])
def test_the_example_turns_as_far_as_the_goal_says(goal, degrees):
    probe = _abstract_objective_probe(["oscillate"], behavior_goal=goal)
    turned = np.degrees(probe["root_link_ang_vel_b"][..., 2].sum(0) * 0.02)
    assert np.allclose(turned, degrees, atol=2.0)
    assert np.all(probe["projected_gravity_b"][..., 2] == -1.0)
    feet = probe["left_foot_pos_w"] - probe["right_foot_pos_w"]
    assert np.allclose(np.linalg.norm(feet, axis=-1), 0.2)


@pytest.mark.parametrize("goal", [
    "turn its head to the left", "spin kick", "turn around the cone",
    "push the box", "do ten push-ups", "balance the pole after a push",
    "stand while pushing the wall",
])
def test_goals_that_only_sound_like_a_turn_or_a_push_keep_their_example(goal):
    probe = _abstract_objective_probe(["dwell"], behavior_goal=goal)
    assert np.all(probe["root_link_ang_vel_b"] == 0.0)
    assert np.all(probe["root_link_pos_w"][..., 2] == 0.55)


def test_a_push_leaves_the_cartpole_family_but_a_pole_does_not():
    assert resolve_behavior_family("Recover balance after a push.") is None
    assert resolve_behavior_family("balance the pole after a push") == "cartpole"
    assert resolve_behavior_family(
        "Recover balance after a push.", "Mjlab-Cartpole-Balance") == "cartpole"


def test_a_correct_sidestep_metric_that_counts_steps_is_accepted(tmp_path):
    path = tmp_path / "metric.py"
    path.write_text(_metric(
        '((root[-1, :, 1] - root[0, :, 1] > 0.5) * '
        '(np.minimum(*[(np.diff(arrays[side + "_foot_contact"], axis=0) < 0).sum(0)'
        ' for side in ("left", "right")]) > 1)).mean()'
        ' if "left_foot_contact" in arrays else 0.0').replace(
        '["recover"]', '["move_left"]'), encoding="utf-8")
    result = validate_generated_metric(
        path.read_text(encoding="utf-8"), path, behavior_goal="Sidestep to the left.")
    assert result["ok"], result["reasons"]


@pytest.mark.parametrize("goal,steps", [
    ("sidestep to the left", True), ("take two steps to the left", True),
    ("move to the left", False), ("move left and step onto the box", False),
])
def test_the_example_steps_only_when_the_goal_asks_for_steps(goal, steps):
    probe = _abstract_objective_probe(["move_left"], behavior_goal=goal)
    left, right = probe["left_foot_contact"], probe["right_foot_contact"]
    assert bool((left == 0).any() and (right == 0).any()) is steps
    assert np.all(left + right >= 1.0)  # never in the air
