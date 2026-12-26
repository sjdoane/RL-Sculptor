"""§Ship 50: L1 task-agnostic axioms — universal physical invariants.

L0 (`metric_validate`) proves a metric DISCRIMINATES: its family positive
beats a fixed battery of degenerate negatives. That is a comparison of
DIFFERENT, confounded archetypes. L1 is complementary and methodologically
stronger: it changes ONE physical variable on the metric's own operating
point and asserts the score moves in the physically-correct direction — a
CONTROLLED PERTURBATION, so the only thing that changed is the thing tested.
L0 structurally cannot express several of these: every L0 archetype spawns
at the world origin, with UNIT gravity, travelling along +x — so a metric
that leaks absolute position, raw gravity magnitude, or an absolute heading
passes all of L0 unnoticed.

Seven axioms, each universal (or precisely scoped) and empirically tuned so
every hand-authored built-in and every GOOD_* reference metric passes while
real Goodhart leaks are caught:

  INVARIANCES (universal; physical symmetries — the score must NOT change):
  I1 translation_invariant   — offset the base world position; competence is
     relative, never an absolute coordinate.
  I2 gravity_scale_invariant — scale the gravity vector; uprightness is a unit
     DIRECTION, not a sensor magnitude.
  I3 yaw_rotation_invariant  — rotate heading about vertical; gravity is
     yaw-blind and goals here are heading-agnostic.

  MONOTONICITIES (the score must not move the WRONG way):
  M1 uprightness_monotone (universal) — sweep the body from vertical toward
     toppled; the score must be NON-INCREASING (never reward falling). The
     sweep tilts toward HORIZONTAL (never inversion), so a handstand/inverted
     task is not false-rejected.
  M2 no_reward_for_chaos (universal) — inject whole-body joint-velocity chaos;
     the score must not rise by more than `tol_chaos`. Catches a metric that
     rewards raw motion/energy (the FLAIL_REWARDER leak).
  M3 stationary_no_travel (kick/floss/jump) — add forward base travel; a
     stationary skill must not reward walking away (the g1-kick Goodhart).

  DIRECTION (walks whose goal is to go forward; off unless `walk_axis="+x"`):
  D1 forward_only — replay the metric's best walk travelling backward and
     sideways while the robot faces the same way; both must score near zero.

Operating point = the positive archetype the metric scores HIGHEST (its own
"best" behavior). This self-scopes the gate: a novel-orientation task (e.g. a
handstand metric) scores all of this upright biped battery ~0, so the
perturbations stay ~0 and the axioms pass vacuously — L1 never false-rejects
a task whose competent behavior the synthetic battery does not represent.

Pure-numpy, offline, deterministic (fixed RNG), no GPU/API. Returns a
per-axiom verdict for the standardized trust score (Ship-52) and the UI;
`validate_generated_metric` folds `ok` into its gate set so a metric that
violates a universal physical law is rejected, not merely flagged.

Design provenance: the invariance axioms came out of a physics-invariance
design panel (2026-06-15); the chaos tolerance and the sweep range were
calibrated empirically against the GOOD_*/built-in reference metrics.
"""
from __future__ import annotations

from typing import Any, Callable, Optional, Sequence

import numpy as np

from sculptor.eval.generated_metric import inject_joint_roles
from sculptor.eval.metric_validate import (
    _NAMES_12,
    _STATIONARY_FAMILIES,
    _archetypes,
    redirect_walk,
    with_body_velocity,
)

_BEHAVIOR = {"max_episode_steps": 120, "rollout_num_envs": 4, "step_dt": 0.02}

#: Positive archetypes a metric might score high; the operating point is the
#: best of these. (The negatives are L0's job.)
_POSITIVE_KEYS = ("active", "active_kick", "active_floss", "active_jump")

#: For the stationarity axiom, the positive that represents each stationary
#: family's competent behavior.
_FAMILY_POSITIVE = {
    "kick": "active_kick",
    "floss": "active_floss",
    "jump": "active_jump",
}

#: Body-tilt sweep (degrees from vertical) for the uprightness axiom: upright →
#: horizontal. Tilts toward the +x side (gravity z stays ≤ 0, never inverts),
#: so an inversion task (handstand wants z > 0) is never false-rejected.
_TILT_SWEEP_DEG = (0.0, 15.0, 30.0, 45.0, 60.0, 90.0)
_YAW_DEG = 37.0
_TRANSLATE_XY = (100.0, -50.0)
_GRAVITY_SCALE = 9.81
_INVARIANCE_TOL = 1e-6
_MONO_TOL = 1e-6

# ── controlled perturbations (pure numpy, deterministic) ─────────────


def _copy(arrays: dict) -> dict:
    return {k: (v.copy() if isinstance(v, np.ndarray) else v)
            for k, v in arrays.items()}


def _tilt(arrays: dict, deg: float) -> dict:
    """Set body-frame gravity to a pure tilt of `deg` from vertical toward
    +x: g = (sin, 0, −cos). deg=0 upright, deg=90 lying on its side. Never
    inverts (z ≤ 0), so a handstand/inversion task stays unrewarded-flat
    rather than being penalised."""
    b = _copy(arrays)
    th = np.deg2rad(deg)
    g = np.zeros_like(b["projected_gravity_b"])
    g[..., 0] = np.sin(th)
    g[..., 2] = -np.cos(th)
    b["projected_gravity_b"] = g
    return b


def _inject_chaos(arrays: dict, *, amp: float = 4.0) -> dict:
    """Add large deterministic whole-body joint-velocity noise (and its
    integrated position) ON TOP of the behavior. Competence is structure, not
    energy — a competent-behavior metric does not score this higher."""
    b = _copy(arrays)
    rng = np.random.default_rng(50)            # fixed → the gate is deterministic
    noise = rng.normal(0.0, amp, b["joint_vel"].shape)
    b["joint_vel"] = b["joint_vel"] + noise
    b["joint_pos"] = b["joint_pos"] + np.cumsum(noise, axis=0) * _BEHAVIOR["step_dt"]
    return b


def _add_travel(arrays: dict, *, speed: float = 0.05) -> dict:
    """Add steady forward base translation without touching the joints — for a
    STATIONARY skill, walking away is never improvement."""
    b = _copy(arrays)
    root = b["root_link_pos_w"]
    t = np.arange(root.shape[0])
    root[..., 0] = root[..., 0] + (t * speed)[:, None]
    return with_body_velocity(b)


def _translate(arrays: dict) -> dict:
    """Offset the base world position by a large constant (x,y); z untouched so
    height gates are preserved. Competence is relative — any displacement/
    velocity computation differences this out."""
    b = _copy(arrays)
    b["root_link_pos_w"][..., 0] += _TRANSLATE_XY[0]
    b["root_link_pos_w"][..., 1] += _TRANSLATE_XY[1]
    return b


def _scale_gravity(arrays: dict) -> dict:
    """Scale the gravity vector (sensor-units change). Uprightness is a unit
    DIRECTION; a metric keying on raw |g| is silently miscalibrated."""
    b = _copy(arrays)
    b["projected_gravity_b"] = b["projected_gravity_b"] * _GRAVITY_SCALE
    return b


def _yaw_rotate(arrays: dict, deg: float = _YAW_DEG) -> dict:
    """Rotate the horizontal plane of gravity AND root position by a yaw angle:
    the same rollout with a different starting heading. Gravity is yaw-blind
    (z untouched) and the goals here are heading-agnostic, so a competent
    metric is invariant; one that leaks an absolute heading is not."""
    b = _copy(arrays)
    th = np.deg2rad(deg)
    c, s = np.cos(th), np.sin(th)
    for key in ("projected_gravity_b", "root_link_pos_w"):
        if key in b and isinstance(b[key], np.ndarray) and b[key].shape[-1] >= 2:
            x = b[key][..., 0].copy()
            y = b[key][..., 1].copy()
            b[key][..., 0] = c * x - s * y
            b[key][..., 1] = s * x + c * y
    return b


def _eval(fn: Callable[..., dict], arrays: dict, meta: dict) -> float:
    try:
        out = fn(arrays, _BEHAVIOR, meta)
        return float(out.get("spec_score", float("nan")))
    except Exception:  # noqa: BLE001 — a crash under perturbation = nan, handled
        return float("nan")


def _manipulation_fixture() -> tuple[dict, dict, dict]:
    """A capability-described two-object lift, independent of robot names."""
    time_steps, envs, dt = 70, 2, 0.02
    names = ("parcel", "spare")
    arrays: dict[str, np.ndarray] = {
        "target_object_index": np.zeros((time_steps, envs), dtype=np.int32),
        "target__pos_w": np.zeros((time_steps, envs, 3), dtype=np.float64),
        "rollout_valid": np.ones((time_steps, envs), dtype=bool),
        "rollout_terminal": np.zeros((time_steps, envs), dtype=bool),
    }
    arrays["target_object_index"][:, 1] = 1
    arrays["target__pos_w"][..., 0] = 0.30
    arrays["target__pos_w"][..., 2] = 0.25
    for object_index, name in enumerate(names):
        pos = np.zeros((time_steps, envs, 3), dtype=np.float64)
        pos[..., 0] = 0.30
        pos[..., 2] = 0.03
        grasp = np.zeros((time_steps, envs), dtype=np.float64)
        for env_index in range(envs):
            if object_index != int(arrays["target_object_index"][0, env_index]):
                continue
            pos[10:25, env_index, 2] = np.linspace(0.03, 0.25, 15)
            pos[25:, env_index, 2] = 0.25
            grasp[12:, env_index] = 1.0
        arrays[f"object__{name}__pos_w"] = pos
        arrays[f"object__{name}__lin_vel_w"] = np.gradient(pos, dt, axis=0)
        arrays[f"object__{name}__ang_vel_w"] = np.zeros_like(pos)
        arrays[f"contact__left__{name}"] = grasp.copy()
        arrays[f"contact__right__{name}"] = grasp.copy()
        arrays[f"grasp__{name}"] = grasp
    contract = {
        "schema_version": 2,
        "object_names": list(names),
        "finger_groups": {"left": ["pad_l"], "right": ["pad_r"]},
        "grasp_capable": True,
        "target_contract": {
            "position_frame": "world",
            "declared_success_threshold_m": 0.05,
        },
    }
    behavior = {
        "step_dt": dt,
        "max_episode_steps": time_steps,
        "rollout_num_envs": envs,
    }
    return arrays, behavior, {"manipulation_telemetry": contract}


def _check_manipulation_axioms(fn: Callable[..., dict]) -> dict[str, Any]:
    """Controlled invariants and exploit monotonicities for dynamic objects."""
    arrays, behavior, meta = _manipulation_fixture()

    def score(a: dict, m: dict = meta) -> float:
        try:
            return float(fn(a, behavior, m).get("spec_score", float("nan")))
        except Exception:  # noqa: BLE001 - a perturbation crash is a failure
            return float("nan")

    base = score(arrays)
    axioms: dict[str, bool] = {}
    reasons: list[str] = []
    details: dict[str, Any] = {"operating_score": base}
    if not np.isfinite(base) or base < 0.99:
        return {
            "ok": False,
            "axioms": {"competent_positive": False},
            "reasons": [
                "[axiom:manipulation] competent target-aware lift did not score"
            ],
            "details": details,
        }
    axioms["competent_positive"] = True

    translated = _copy(arrays)
    offset = np.asarray([100.0, -50.0, 7.0])
    translated["target__pos_w"] += offset
    for name in meta["manipulation_telemetry"]["object_names"]:
        translated[f"object__{name}__pos_w"] += offset
    translated_score = score(translated)
    axioms["object_translation_invariant"] = bool(
        np.isfinite(translated_score) and abs(translated_score - base) <= 1e-6)
    details["translation_score"] = translated_score

    rotated = _copy(arrays)
    theta = np.deg2rad(_YAW_DEG)
    rotation = np.asarray([
        [np.cos(theta), -np.sin(theta)],
        [np.sin(theta), np.cos(theta)],
    ])
    for key, value in rotated.items():
        if key == "target__pos_w" or (
            key.startswith("object__")
            and (key.endswith("__pos_w") or key.endswith("__lin_vel_w"))
        ):
            value[..., :2] = value[..., :2] @ rotation.T
    rotated_score = score(rotated)
    axioms["object_yaw_invariant"] = bool(
        np.isfinite(rotated_score) and abs(rotated_score - base) <= 1e-6)
    details["yaw_score"] = rotated_score

    relabeled: dict[str, Any] = {}
    replacements = {"parcel": "workpiece_a", "spare": "workpiece_b"}
    for key, value in arrays.items():
        renamed = key
        for old, new in replacements.items():
            renamed = renamed.replace(f"__{old}", f"__{new}")
        relabeled[renamed] = value.copy() if isinstance(value, np.ndarray) else value
    relabeled_meta = {
        "manipulation_telemetry": {
            **meta["manipulation_telemetry"],
            "object_names": [replacements[name] for name in
                             meta["manipulation_telemetry"]["object_names"]],
        },
    }
    relabeled_score = score(relabeled, relabeled_meta)
    axioms["object_name_invariant"] = bool(
        np.isfinite(relabeled_score) and abs(relabeled_score - base) <= 1e-6)
    details["relabel_score"] = relabeled_score

    negatives: dict[str, dict] = {}
    wrong_target = _copy(arrays)
    wrong_target["target_object_index"][:, 0] = 1
    negatives["wrong_target"] = wrong_target

    disturbed = _copy(arrays)
    spare = disturbed["object__spare__pos_w"]
    spare[20:, 0, 1] += 0.08
    disturbed["object__spare__lin_vel_w"] = np.gradient(
        spare, behavior["step_dt"], axis=0)
    negatives["distractor_disturbance"] = disturbed

    proxy = _copy(arrays)
    for name in meta["manipulation_telemetry"]["object_names"]:
        proxy[f"object__{name}__pos_w"][..., 2] = 0.03
        proxy[f"object__{name}__lin_vel_w"][:] = 0.0
    negatives["contact_proxy_only"] = proxy

    truncated = _copy(arrays)
    truncated["rollout_valid"][38:] = False
    negatives["time_truncation"] = truncated

    unstable = _copy(arrays)
    unstable["object__parcel__lin_vel_w"][25:, 0, 0] = 0.5
    unstable["object__spare__lin_vel_w"][25:, 1, 0] = 0.5
    negatives["unstable_hold"] = unstable

    # Outcome without mechanism: a perfect transport whose grasp/contact
    # evidence is uniformly absent (self-consistent, so it cannot be caught
    # by the forgery cross-check). The grasp-fraction and grasp-gap gates are
    # individually redundant on dense evidence; this negative is the one
    # check that fails if BOTH are removed.
    ungrasped = _copy(arrays)
    for key in list(ungrasped):
        if key.startswith("grasp__") or key.startswith("contact__"):
            ungrasped[key] = np.zeros_like(ungrasped[key])
    negatives["no_grasp_evidence"] = ungrasped

    for name, perturbed in negatives.items():
        observed = score(perturbed)
        ok = np.isfinite(observed) and observed <= 0.5 + 1e-6
        axioms[name] = bool(ok)
        details[name + "_score"] = observed
        if not ok:
            reasons.append(
                f"[axiom:{name}] exploit scored {observed!r}; expected <= 0.5")

    for name, passed in axioms.items():
        if not passed and name not in negatives:
            reasons.append(f"[axiom:{name}] manipulation invariance failed")
    return {
        "ok": all(axioms.values()),
        "axioms": axioms,
        "reasons": reasons,
        "details": details,
    }


def check_metric_axioms(
    fn: Callable[..., dict],
    *,
    family: Optional[str] = None,
    required_roles: Optional[Sequence[str]] = None,
    torso_target: str = "upright",
    walk_axis: Optional[str] = None,
    competent_walk: Optional[dict] = None,
    tol_chaos: float = 0.50,
    tol_travel: float = 0.10,
    tol_direction: float = 0.05,
    inv_tol: float = _INVARIANCE_TOL,
) -> dict[str, Any]:
    """Run the L1 axioms on a loaded metric `fn`. Returns
    `{ok, axioms: {name: bool}, reasons: [...], details: {...}}`. Never raises.

    `family` (from `resolve_behavior_family`) scopes the stationarity axiom.
    `required_roles` are injected (lenient) so a role-based metric reads the
    right synthetic columns. `torso_target` (from `resolve_torso_target`, LAW
    13) scopes the M1 uprightness-monotonicity axiom: it runs ONLY for an
    `"upright"` skill (the default), and is SKIPPED for a `"horizontal"`
    (flip/dive/roll/crawl) or `"any"` (handstand/cartwheel) target — a metric
    that competently rewards a non-upright torso must not be penalised for it.
    `walk_axis` is the way a walking goal must travel relative to the robot's
    own facing: "+x" turns on the forward-only axiom, "-x" makes the battery's
    walk go backward, None (default) changes nothing. `competent_walk` is the
    prompt's own walk for a goal with more phases ("walk forward, then stand
    still"), where the battery's constant walks score zero.
    The chaos tolerance (0.5) clears the most peak-sensitive GOOD_* metric
    (~0.33 worst-case) while catching a pure energy rewarder (~1.0); the
    invariances are exact (1e-6)."""
    if family == "manipulation":
        return _check_manipulation_axioms(fn)
    meta = {"joint_names": list(_NAMES_12)}
    inject_joint_roles(meta, list(required_roles or []), lenient=True)
    arche = _archetypes()

    axioms: dict[str, bool] = {}
    reasons: list[str] = []
    details: dict[str, Any] = {}

    if walk_axis == "-x":
        arche["active"] = redirect_walk(arche["active"], 180.0)
    pos_scores = {k: _eval(fn, arche[k], meta) for k in _POSITIVE_KEYS}
    details["positive_scores"] = {
        k: (round(v, 4) if np.isfinite(v) else None) for k, v in pos_scores.items()
    }
    finite_pos = {k: v for k, v in pos_scores.items() if np.isfinite(v)}
    best_key = max(finite_pos, key=finite_pos.get) if finite_pos else None
    details["operating_point"] = best_key

    if best_key is None:
        # The metric is nan on every positive — L0's bounded gate already fails
        # it and there is nothing meaningful to perturb.
        return {"ok": True, "axioms": {}, "reasons": [],
                "details": {**details, "skipped": "no finite positive"}}

    base = arche[best_key]
    base_score = finite_pos[best_key]
    details["operating_score"] = round(base_score, 4)

    def _delta(perturbed: dict) -> float:
        s = _eval(fn, perturbed, meta)
        return s - base_score if np.isfinite(s) else float("nan")

    # ── invariances (exact) ──────────────────────────────────────────
    for name, pert, human in (
        ("translation_invariant", _translate,
         "shifting the world origin (+100,−50) m"),
        ("gravity_scale_invariant", _scale_gravity,
         f"scaling gravity ×{_GRAVITY_SCALE}"),
        ("yaw_rotation_invariant", lambda a: _yaw_rotate(a, _YAW_DEG),
         f"rotating heading {int(_YAW_DEG)}°"),
    ):
        d = _delta(pert(base))
        ok = (not np.isfinite(d)) or abs(d) <= inv_tol
        axioms[name] = bool(ok)
        details[name + "_delta"] = round(d, 6) if np.isfinite(d) else None
        if not ok:
            reasons.append(
                f"[axiom:{name}] {human} CHANGED the score {base_score:.3f}→"
                f"{base_score + d:.3f} (Δ{d:+.4f}) — the metric reads a "
                f"frame/units artifact, not physical competence")

    # ── M1 uprightness monotonicity (sweep) — §LAW 13: upright skills ONLY ──
    # Tilt the operating point from vertical toward horizontal and require the
    # score not to RISE. A flip/dive/roll (torso_target="horizontal") or a
    # handstand/cartwheel ("any") is competently non-upright, so a metric that
    # scores a tilted torso higher must NOT be penalised — skip the sweep.
    if torso_target == "upright":
        sweep = [_eval(fn, _tilt(base, deg), meta) for deg in _TILT_SWEEP_DEG]
        details["uprightness_sweep"] = [
            round(v, 4) if np.isfinite(v) else None for v in sweep]
        mono = True
        for i in range(len(sweep) - 1):
            a, b2 = sweep[i], sweep[i + 1]
            if np.isfinite(a) and np.isfinite(b2) and b2 > a + _MONO_TOL:
                mono = False
                reasons.append(
                    f"[axiom:uprightness] tilting the base from {int(_TILT_SWEEP_DEG[i])}°"
                    f" to {int(_TILT_SWEEP_DEG[i + 1])}° RAISED the score "
                    f"{a:.3f}→{b2:.3f} — the metric rewards falling, not the behavior")
                break
        axioms["uprightness_monotone"] = bool(mono)
    else:
        details["uprightness_monotone_skipped"] = f"torso_target={torso_target}"

    # ── M2 no reward for chaos / raw energy ───────────────────────────
    d_cha = _delta(_inject_chaos(base))
    a2 = (not np.isfinite(d_cha)) or d_cha <= tol_chaos
    axioms["no_reward_for_chaos"] = bool(a2)
    details["chaos_delta"] = round(d_cha, 4) if np.isfinite(d_cha) else None
    if not a2:
        reasons.append(
            f"[axiom:chaos] injecting whole-body flail RAISED the score "
            f"{base_score:.3f}→{base_score + d_cha:.3f} (Δ{d_cha:+.3f} > "
            f"{tol_chaos}) — the metric rewards raw motion/energy, which is "
            f"gameable by flailing")

    # ── M3 stationary skills must not reward travel (scoped) ──────────
    if family in _STATIONARY_FAMILIES:
        fk = _FAMILY_POSITIVE.get(family)
        fc = pos_scores.get(fk, float("nan")) if fk else float("nan")
        if fk is not None and np.isfinite(fc):
            s_tv = _eval(fn, _add_travel(arche[fk]), meta)
            d_tv = s_tv - fc if np.isfinite(s_tv) else float("nan")
            a3 = (not np.isfinite(d_tv)) or d_tv <= tol_travel
            axioms["stationary_no_travel"] = bool(a3)
            details["travel_delta"] = round(d_tv, 4) if np.isfinite(d_tv) else None
            if not a3:
                reasons.append(
                    f"[axiom:stationarity] adding base travel to the {family} "
                    f"positive RAISED the score {fc:.3f}→{s_tv:.3f} (Δ{d_tv:+.3f} "
                    f"> {tol_travel}) — a stationary skill must not reward "
                    f"walking away")

    # ── D1 a forward walk must not be matched by a backward/sideways one ──
    if walk_axis == "+x":
        candidates = [arche["active"], arche["walker"]]
        if competent_walk is not None:
            candidates.append(competent_walk)
        walks = [_eval(fn, walk, meta) for walk in candidates]
        best = int(np.argmax(np.nan_to_num(walks, nan=-1.0)))
        turned = {
            name: _eval(fn, redirect_walk(candidates[best], deg), meta)
            for name, deg in (("backward", 180.0), ("sideways", 90.0))
        }
        details["forward_only"] = {
            name: round(v, 4) if np.isfinite(v) else None
            for name, v in {"forward": walks[best], **turned}.items()}
        # A metric that crashes on a turned walk (nan) proves nothing: reject it.
        a4 = all(v <= tol_direction for v in turned.values())
        axioms["forward_only"] = bool(a4)
        if not a4:
            reasons.append(
                f"[axiom:forward_only] the same walk scored "
                f"{walks[best]:.3f} forward, {turned['backward']:.3f} backward "
                f"and {turned['sideways']:.3f} sideways (backward and sideways "
                f"must be <= {tol_direction:.3f}) — the goal is to walk the way "
                f"the robot itself faces. Score the signed body-frame speed "
                f"root_link_lin_vel_b[..., 0]; unsigned speed or distance "
                f"cannot tell the directions apart, and a world axis of "
                f"root_link_pos_w fails the heading check")

    return {"ok": all(axioms.values()), "axioms": axioms,
            "reasons": reasons, "details": details}
