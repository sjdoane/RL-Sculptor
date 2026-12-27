"""A success rule must be found broken before its stage trains, not after."""

from __future__ import annotations

import numpy as np
import pytest

from sculptor.decompose import (
    StageTrainingFeedback,
    _DecompositionModel,
    _RedecompositionModel,
    _StageModel,
    decompose_task,
    redecompose_stage,
)
from sculptor.mission import Mission, MissionValidationError, Stage
from sculptor.mission_runtime import (
    CriterionEvalError,
    _evaluate_success_criterion,
)
from tests.test_decompose import _default_contract, _StubClient

Z = "trajectory['root_height']"


def _stage(name="stand", rule="metric > 0.5", parent=None, **extra):
    return dict(
        name=name, goal_text="Stand.", success_criterion=rule,
        max_iterations=2, parent_stage=parent, reward_seed_prompt="alive",
        **extra)


def _plan(**change):
    return _DecompositionModel(
        decomposition_rationale="one stage",
        stages=[_StageModel(**{**_stage(), **change})])


def _decompose(client):
    return decompose_task(
        "Stand", _default_contract(), client=client, attach_references=False)


def _verdict(rule, height, metric=1.0):
    trajectory = {"root_height": np.asarray(height)}
    return _evaluate_success_criterion(rule, {
        "metric": metric, "behavior": {"n_episodes": 3}, "components": {},
        "trajectory": trajectory, "info": trajectory,
    })


@pytest.mark.parametrize("height,both,either", [
    ([0.7, 0.8], True, True), ([0.7, 1.5], False, True),
    ([0.1, 0.2], False, True), ([0.7, float("nan")], False, False),
])
def test_elementwise_and_or(height, both, either):
    assert _verdict(f"(({Z} > 0.6) & ({Z} < 1.0)).all()", height) is both
    assert _verdict(f"(({Z} > 0.6) | ({Z} < 1.0)).all()", height) is either


@pytest.mark.parametrize("rule", [
    "~(metric > 0.5)",                        # ~True is -2: counts as passed
    "metric > 0 & behavior['n_episodes'] < 2",      # metric > (0 & 3) < 2
    "(metric > 0) & behavior['n_episodes'] < 2",    # (True & 3) < 2
    "not (metric > 9) & (metric > 8)",              # not (a & b)
    "(metric > 9) & (metric > 8) == (metric > 7)",  # (a & b) == c
])
def test_forms_that_would_pass_a_failed_stage_are_refused(rule):
    with pytest.raises(CriterionEvalError):
        _verdict(rule, [0.7])
    client = _StubClient(_plan(success_criterion=rule), _plan())
    assert _decompose(client).stages[0].success_criterion == "metric > 0.5"


@pytest.mark.parametrize("slip,named", [
    ({"success_criterion": f"np.mean({Z}) > 0.6"}, "'np'"),
    ({"success_criterion": f"{Z}.max().item() > 0.6"}, "item"),
    ({"steering_metric": "jump_height"}, "jump_height"),
    ({"kg_seed_papers": ["2312.17507v2"]}, "2312.17507v2"),
    ({"init_skill_id": "stand-g1"}, "stand-g1"),
])
def test_refused_plan_is_asked_again_once(slip, named):
    client = _StubClient(_plan(**slip), _plan())
    assert len(_decompose(client).stages) == 1
    assert len(client.messages.calls) == 2
    assert named in client.messages.calls[1]["messages"][-1]["content"]

    client = _StubClient(_plan(**slip), _plan(**slip), _plan())
    with pytest.raises(MissionValidationError, match=named):
        _decompose(client)
    assert len(client.messages.calls) == 2


def test_replan_checks_new_rules_and_keeps_the_old_final_one():
    old_rule = f"np.mean({Z}) > 0.6"   # saved before the check existed
    mission = Mission(
        goal="Stand", stages=[Stage(**_stage(rule=old_rule))],
        decomposition_model="m", decomposition_rationale="")

    def replan(first_rule):
        answer = _RedecompositionModel(decomposition_rationale="", stages=[
            _StageModel(**_stage("a", first_rule)),
            _StageModel(**_stage("b", old_rule, parent="a"))])
        return redecompose_stage(
            mission, 0, reward_contract=_default_contract(),
            client=_StubClient(answer), feedback=StageTrainingFeedback(
                "", {}, {}, [], [], "criterion_not_met"))

    assert [s.success_criterion for s in replan("metric > 0.1")] == [
        "metric > 0.1", old_rule]
    with pytest.raises(MissionValidationError, match="'any'"):
        replan(f"any({Z} > 0.6)")
