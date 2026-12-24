"""D23 golden regression: the live sat-up rollout that scored fitness 0.0.

On 2026-07-12 (g1-standing / starting-from-lying-flat-on-its, torso_righting
iter 0) the policy sat up correctly from the settled supine reset — end-window
projected-gravity z −0.917 (more upright than the reference clip's own end
window), joints articulating — and the certified stage metric scored 0.0,
because it was certified against the FULL lying→standing clip and demanded
z_end ≥ 0.35 / rise ≥ 0.20, which a physically correct floor-sit can never
satisfy (pelvis stays ~0.14 m). See REFERENCE_BUILD_LOG.md D23.

The fixture directory snapshots the live artifacts:
  - trajectory.npz        rollout arrays, 500 frames x 16 envs (sliced from 64)
  - behavior.json         rollout behavior meta (step_dt etc.)
  - metric_as_shipped.py  the certified metric that produced the live 0.0
  - meta_as_shipped.json  its certification record
  - reference_clip.npz    the attached clip (fallandgetup2_subject3--seg00)
  - eval_reset.json       the stage's settled eval reset

The test here asserts that the repaired metric class (sub-span
certification, D24) scores this same rollout well above zero. The as-shipped
files stay as the record of the failure; no test runs them.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "torso_righting_satup"


def _load_metric(path: Path):
    spec = importlib.util.spec_from_file_location(f"fixture_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def satup_arrays() -> dict:
    with np.load(FIXTURE_DIR / "trajectory.npz") as npz:
        return {k: npz[k] for k in npz.files}


@pytest.fixture(scope="module")
def satup_behavior() -> dict:
    return json.loads((FIXTURE_DIR / "behavior.json").read_text())


def test_fixed_metric_scores_the_situp_well_above_zero(
    satup_arrays, satup_behavior,
):
    """The repaired torso_righting metric (certified against the
    goal-aligned 0-8.1 s sub-span; live regen 2026-07-12, all six
    reference gates green) scores the same rollout 1.0.

    Honest scope (Opus audit L1): this pins the snapshotted ARTIFACT
    (metric_fixed.py), not the pipeline — it would still pass if the
    span/validation code regressed. The pipeline behavior itself is
    pinned by test_reference_spans.py (selection + QC),
    test_reference_anchored_validation.py (the six gates and their
    exploit families), and test_criterion_ground.py (criterion
    re-grounding); together with this file the class is covered from
    both ends."""
    fixed = FIXTURE_DIR / "metric_fixed.py"
    if not fixed.is_file():
        pytest.skip("metric_fixed.py not yet snapshotted (D24 in flight)")
    mod = _load_metric(fixed)
    out = mod.compute_spec(satup_arrays, satup_behavior, {})
    assert out["spec_score"] >= 0.5
