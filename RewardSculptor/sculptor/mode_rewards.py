"""sculptor/mode_rewards.py — per-mode reward authoring over a ModeGraph.

`sculptor.modes` writes down an OGMP-inspired phase graph over one fixed,
composed reference. It is intentionally not paper-faithful OGMP: there is no
closed-loop oracle, rho-bound, learned mode latent, or mode-conditioned policy.
This module turns that narrower, validated
`ModeGraph` into a reward module in which **each mode owns its own terms, paid
only inside its own window**.

Why gating matters more than it sounds
--------------------------------------
The failure this fixes is not hypothetical. A single scalar reward summed over
a whole episode makes every term compete with every other term for the same
policy: a "keep the torso upright" term authored for the landing phase is still
being paid during a flight phase where the reference is deliberately pitched
over, so the policy is punished for tracking the motion it was asked to track.
Measured on this repo's own Tier-D path, an unscoped task reward left the
policy reproducing **28% of the reference's joint amplitude** — it had found
that standing still scored better than moving. Scoping the reward to hardware
safety alone took that to **85%**. Per-mode gating is the same fix applied one
level finer: within a single behavior rather than across the task.

Why a scaffold instead of asking for one module
-----------------------------------------------
The obvious approach — prompt an LLM for a reward that handles all the modes —
puts the gating logic itself inside generated code, where it is unverifiable
and silently wrong when the phase clock is off. Both real Tier-D failures in
this repo were clock bugs, not reward bugs (a phase clock driven by the
TRAINING BUDGET, then a control rate assumed rather than read). So the clock
and the gating are generated *here*, deterministically, from the graph; the LLM
only fills one function body per mode. That keeps the existing authoring path —
`sculptor.edit.apply_prompt_edit`, its KG grounding, its repair retries, and
the objective-metric gauntlet — working unchanged, one mode at a time.

The scaffold also emits `MODE_WINDOWS_S` and per-mode reward components, which
is what a per-mode metric needs to score a mode's own slice of a rollout
instead of averaging its degeneracy away across the episode.

Wall time, not step counts
--------------------------
Windows are seconds and the clock reads `info["step_dt"]`, published per-step
by the mjlab runner. `EPISODE_LEN_STEPS`-style step math has to assume a
control rate at BUILD time, and that assumption has been wrong twice here. See
`sculptor.refs.timing` for the rates and why they are stated rather than
inferred.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import re
from typing import Any, Mapping, Optional, Sequence

from sculptor.edit import SYSTEM_PROMPT_MAX_CHARS as _SYSTEM_PROMPT_MAX_CHARS
from sculptor.modes import (
    Mode,
    ModeError,
    ModeExecutionManifest,
    ModeGraph,
    build_mode_execution_manifest,
    mode_graph_sha256,
    validate_mode_execution_manifest,
    validate_phase_window_execution_graph,
)
from sculptor.reference_clock import reference_playback_duration_s

#: Identifier-safe form of a mode name, for the generated function names.
_IDENT_RE = re.compile(r"[^0-9a-zA-Z_]+")

#: Emitted per-mode function prefix. Kept explicit so `validate_mode_reward_source`
#: and the per-mode metric layer agree on one naming convention.
MODE_FN_PREFIX = "_mode_"

#: Component key a mode's contribution is reported under. Per-mode metrics key
#: off this, so it is part of the contract rather than a formatting detail.
MODE_COMPONENT_PREFIX = "mode_"


def normalized_behavior_goal(value: str) -> str:
    """Canonical researcher intent pinned by a mode-reward scaffold."""
    return " ".join(str(value or "").split())


def mode_authoring_intent_sha256(value: str) -> str:
    """Content identity for the goal an authoring chain is allowed to use."""
    return hashlib.sha256(
        normalized_behavior_goal(value).encode("utf-8")
    ).hexdigest()

#: Hard ceiling on an authoring prompt. This is a SYSTEM-composed prompt, not
#: the Rewards-tab text box, so it budgets against `SYSTEM_PROMPT_MAX_CHARS`
#: rather than the human bound — a mission brief naming the course and the
#: readable goal channels does not fit in 2000 chars, and authoring a mode
#: blind to the mission is what produced four modes of terms that a robot
#: standing in front of the platforms maximized. Stated here so
#: `mode_authoring_prompt` can budget for it instead of discovering it after
#: the KG query has already run. Imported rather than restated: two copies of a
#: limit is how the last one drifted.
MAX_PROMPT_CHARS = _SYSTEM_PROMPT_MAX_CHARS

#: Suffix of a mode's batched twin. mjlab dispatches to `compute_reward_batched`
#: and treats its absence as a contract violation (`adapters/mjlab.py:670`), so
#: the batched half is not optional for the Tier-D path — it IS the training
#: path. See `sculpt.py:3540`.
BATCHED_FN_SUFFIX = "_batched"

# The reward is one member of the atomic world selection, so it cannot bind
# itself without creating a circular digest.  Every other authored input that
# may affect phase-reward semantics is included.  Keep this list in core so
# the authoring API and the launch path cannot drift.
MODE_BINDING_CONTEXT_REFS = (
    "env_spec",
    "world",
    "task",
    "resolved_eval",
    "channel_catalog",
    "clarifications",
)


def mode_ident(name: str) -> str:
    """Function-name-safe form of a mode name.

    Mode names come from a composed reference's provenance and are free text
    ("running approach", "one-leg kick"). Collisions after sanitizing would
    silently make two modes share a function body, so `validate_mode_graph`'s
    uniqueness check is re-applied on the SANITIZED names in
    `generate_mode_reward_scaffold` rather than assumed.
    """
    ident = _IDENT_RE.sub("_", str(name)).strip("_").lower()
    if not ident:
        raise ModeError(f"mode name {name!r} has no identifier-safe characters")
    if ident[0].isdigit():
        ident = f"m_{ident}"
    return ident


def mode_windows_s(graph: ModeGraph) -> dict[str, tuple[float, float]]:
    """`{mode_name: (start_s, end_s)}` — the window each mode's terms are paid
    over. Thin wrapper over `modes.mode_phase_windows` so this module has one
    stated source for the windows it bakes into generated code."""
    from sculptor.modes import mode_phase_windows

    return mode_phase_windows(graph)


def mode_duration_qa(
    windows: Mapping[str, tuple[float, float]],
) -> dict[str, Any]:
    """Describe raw per-step reward exposure across execution windows.

    Mode rewards are summed once per control step; they are intentionally not
    divided by window duration.  A terminal hold can therefore give a weak,
    state-only term much more return mass than a short transition term.  This
    helper makes that fact inspectable without silently rewriting scientific
    semantics.  Warnings are advisory: empirical rollout evidence decides
    whether the imbalance is actually harmful.
    """
    rows: list[dict[str, Any]] = []
    bounds: list[tuple[float, float]] = []
    for name, raw_window in windows.items():
        try:
            lo, hi = float(raw_window[0]), float(raw_window[1])
        except (IndexError, TypeError, ValueError) as exc:
            raise ModeError(f"mode {name!r} has an invalid time window") from exc
        if not (math.isfinite(lo) and math.isfinite(hi) and hi > lo):
            raise ModeError(
                f"mode {name!r} has invalid time window {(lo, hi)!r}; "
                "bounds must be finite and increasing")
        bounds.append((lo, hi))
        rows.append({"name": str(name), "duration_s": hi - lo})

    if not rows:
        return {
            "schema": "mode-duration-qa-v1",
            "accumulation": "raw_per_step_not_duration_normalized",
            "episode_duration_s": 0.0,
            "modes": [],
            "warnings": [],
        }

    schedule_start = min(lo for lo, _ in bounds)
    schedule_end = max(hi for _, hi in bounds)
    episode_duration = schedule_end - schedule_start
    def _median(values: Sequence[float]) -> float:
        ordered = sorted(float(value) for value in values)
        middle = len(ordered) // 2
        if len(ordered) % 2:
            return ordered[middle]
        return (ordered[middle - 1] + ordered[middle]) / 2.0

    warnings: list[dict[str, Any]] = []
    for row in rows:
        duration = float(row["duration_s"])
        share = duration / episode_duration
        # Compare a mode with its peers, not with a median that includes the
        # candidate itself.  Including it hid the most extreme two-mode case:
        # [1s, 99s] has a global median of 50s and therefore used to report a
        # harmless-looking 1.98x ratio.  The peer median preserves the useful
        # interpretation: how much raw return exposure this mode has relative
        # to a typical *other* mode.
        peer_durations = [
            float(other["duration_s"])
            for other in rows
            if other is not row
        ]
        peer_median = _median(peer_durations) if peer_durations else duration
        ratio = duration / peer_median
        row.update({
            "duration_s": round(duration, 12),
            "episode_share": round(share, 12),
            "ratio_to_median": round(ratio, 12),
        })
        # Require both absolute dominance and relative imbalance.  This avoids
        # flagging a one-mode schedule or two equal halves while catching a
        # long terminal hold that can dominate raw accumulated return.
        if len(rows) > 1 and share >= 0.5 and ratio >= 2.0:
            warnings.append({
                "code": "long_window_raw_per_step_accumulation",
                "mode": row["name"],
                "duration_s": row["duration_s"],
                "episode_share": row["episode_share"],
                "ratio_to_median": row["ratio_to_median"],
            })

    return {
        "schema": "mode-duration-qa-v1",
        "accumulation": "raw_per_step_not_duration_normalized",
        "episode_duration_s": round(episode_duration, 12),
        "modes": rows,
        "warnings": warnings,
    }


def scale_windows(
    windows: Mapping[str, tuple[float, float]], time_scale: float,
) -> dict[str, tuple[float, float]]:
    """Legacy uniform window transform; never apply to a Tier-D artifact.

    Kept for reading and diagnosing older generated rewards. New generation
    preserves certified clip cadence and declares terminal holds. A caller
    that truly needs a retimed motion must materialize new clip bytes and
    obtain a new Tier-D tracking certificate for those new bytes.

    """
    if time_scale <= 0.0 or abs(time_scale - 1.0) < 1e-12:
        return {n: (float(lo), float(hi)) for n, (lo, hi) in windows.items()}
    return {
        n: (round(float(lo) * time_scale, 4), round(float(hi) * time_scale, 4))
        for n, (lo, hi) in windows.items()
    }


def clip_time_scale(
    windows: Mapping[str, tuple[float, float]], horizon_s: Optional[float],
) -> float:
    """Legacy diagnostic ratio of horizon to clip duration.

    This is not an admission to execute a certified reference at that ratio;
    new rewards always use a cadence of 1.0 and represent extra time as a
    terminal hold.

    1.0 keeps the historical clip-time behaviour byte-for-byte, so a caller
    that cannot determine an episode horizon (no authored world) is unchanged.
    """
    if not horizon_s or horizon_s <= 0.0:
        return 1.0
    clip_duration_s = max((float(hi) for _, hi in windows.values()),
                          default=0.0)
    if clip_duration_s <= 0.0:
        return 1.0
    return float(horizon_s) / clip_duration_s


def _format_windows_literal(windows: Mapping[str, tuple[float, float]],
                            idents: Mapping[str, str]) -> str:
    rows = [
        f"    {name!r}: ({lo!r}, {hi!r}),  # {MODE_FN_PREFIX}{idents[name]}"
        for name, (lo, hi) in windows.items()
    ]
    return "{\n" + "\n".join(rows) + "\n}"


def _stub_body(mode: Mode, goal: str) -> str:
    """The placeholder a mode's function starts as.

    Returns 0.0 rather than a plausible-looking guess: an unauthored mode must
    be visibly unauthored. `validate_mode_reward_source` reports which modes
    are still stubs, so a half-authored graph cannot reach training looking
    complete.
    """
    goal_line = goal.strip().replace("\n", " ") or "(no goal text supplied)"
    return (
        f'    """{mode.name}: {goal_line}\n\n'
        f"    Frames [{mode.frame_range[0]}, {mode.frame_range[1]}) of the "
        f"reference.\n"
        f"    UNAUTHORED STUB — returns no credit. Author this body via\n"
        f"    `sculptor.edit.apply_prompt_edit` against this file.\n"
        f'    """\n'
        f"    del state, action, next_state, info\n"
        f"    return 0.0, {{}}\n"
    )


def _stub_body_batched(mode: Mode) -> str:
    """The placeholder a mode's BATCHED function starts as.

    Returns `like` — the caller's zero tensor — so an unauthored mode pays
    nothing at the right shape and dtype without importing torch. Same
    `UNAUTHORED STUB` marker as the scalar half, because a mode whose scalar
    body is authored and whose batched body is not would evaluate correctly in
    replay and pay zero in training: the exact silent failure this marker
    exists to make loud.
    """
    return (
        f'    """{mode.name} (batched twin of '
        f"{MODE_FN_PREFIX}{mode_ident(mode.name)}).\n\n"
        f"    `like` is a zeros tensor of shape (num_envs,) — build terms from\n"
        f"    it so device and dtype follow the env rather than being assumed.\n"
        f"    UNAUTHORED STUB — returns no credit.\n"
        f'    """\n'
        f"    del state, action, next_state, info\n"
        f"    return like, {{}}\n"
    )


def _tracking_block(clip: Mapping[str, Any], n_phase: int,
                    clip_id: str = "",
                    robot: str = "",
                    placeholder: bool = False,
                    time_scale: float = 1.0,
                    tracking_weight: float = 1.0,
                    ) -> tuple[str, str, str, dict[str, Any]]:
    """Generated tracking code plus its immutable policy clock descriptor.

    This is the same two-Gaussian-plus-orientation formula
    `sculptor.refs.track` emits, deliberately reproduced rather than improved
    on: it is the version that took a Tier-D rollout from 28% of the
    reference's joint amplitude to 85%, and a per-mode reward is a worse place
    to try a new tracking formulation than a flat one.

    The tracking clock stays GLOBAL — phase over the whole composite — while
    the authored terms are mode-gated. Re-anchoring the phase at each mode
    boundary would be a different (and arguably better) design, but it would
    also mean the backbone is no longer the thing that has been measured, so
    it is left for after a per-mode clip certifies.

    `placeholder=True` emits the same code with the phase tables replaced by
    `np.zeros(...)` — see `authoring_twin_source` for why that exists and why
    the fake numbers are harmless.

    `tracking_weight` scales the whole backbone. It exists because the backbone
    is three exp kernels summed unweighted, so it pays up to 3.0/step, and all
    three are near-maximal for a robot standing upright at nominal height in a
    neutral pose. Measured on the platform-ascent-showcase run: the backbone
    paid 2.28/step while every authored mode term together paid 0.34 — a 7:1
    ratio in favour of the style prior. Standing still scored 2.62/step against
    roughly 2.5 for actually running the course, so the optimal policy was to
    stand in front of the first platform, which is exactly what it did for
    three iterations. On a task-grounded project the imitation clip is a style
    prior and the mission is the objective, so the caller passes a weight that
    caps the backbone at one mode's worth of reward. 1.0 (the default) leaves
    pure-imitation projects byte-for-byte as they were.
    """
    import numpy as np

    from sculptor.refs.track import (JOINT_ERR_WEIGHT, ORIENTATION_ERR_WEIGHT,
                                     REFERENCE_TARGET_SAMPLING,
                                     ROOT_ERR_WEIGHT, _format_array_literal,
                                     clip_root_frame,
                                     downsample_phase_targets,
                                     projected_gravity_from_quat)

    joint_names = list(clip.get("joint_names") or [])
    if not joint_names or clip.get("joint_pos") is None:
        raise ModeError(
            "clip has no joint_pos/joint_names — a tracking backbone needs a "
            "per-joint target. Scaffold without `clip` for stubs only.")

    fps = float(clip.get("fps") or 0.0) or 30.0
    n_frames = int(np.asarray(clip["root_pos_z"]).shape[0])
    # Scaled by the SAME factor as the mode windows. If only one of the two
    # were stretched, the mode gate and the phase clock would disagree and the
    # backbone would be tracking a different instant than the mode being paid.
    from sculptor.reference_clock import reference_playback_duration_s

    duration_s = reference_playback_duration_s(
        frame_count=n_frames, fps=fps,
    ) * float(time_scale)
    joint_pos = downsample_phase_targets(
        np.asarray(clip["joint_pos"], dtype=np.float64), n=n_phase)
    root_z = downsample_phase_targets(
        np.asarray(clip["root_pos_z"], dtype=np.float64), n=n_phase)

    quat = clip.get("root_quat_wxyz")
    gravity_literal = "None"
    orientation_weight = 0.0
    if quat is not None:
        gravity = downsample_phase_targets(
            projected_gravity_from_quat(np.asarray(quat, dtype=np.float64)),
            n=n_phase)
        norm = np.linalg.norm(gravity, axis=1, keepdims=True)
        gravity = gravity / np.where(norm > 0.0, norm, 1.0)
        gravity_literal = (
            f"np.asarray({_format_array_literal(gravity)}, dtype=np.float64)"
            f".reshape(N_PHASE, 3)")
        orientation_weight = ORIENTATION_ERR_WEIGHT

    from sculptor.reference_clock import (
        build_reference_clock,
        reference_target_sha256,
    )

    hash_joint_pos = (
        np.zeros_like(joint_pos) if placeholder else np.round(joint_pos, 5)
    )
    hash_root_z = (
        np.zeros_like(root_z) if placeholder else np.round(root_z, 5)
    )
    hash_gravity = None
    if quat is not None:
        hash_gravity = (
            np.tile(
                np.asarray([0.0, 0.0, -1.0], dtype=np.float64),
                (n_phase, 1),
            )
            if placeholder
            else np.round(gravity, 5)
        )
    root_frame = clip_root_frame(dict(clip))
    target_hash = reference_target_sha256({
        "joint_names": [str(name) for name in joint_names],
        "joint_pos": hash_joint_pos.tolist(),
        "root_z": hash_root_z.tolist(),
        "root_frame": root_frame,
        "gravity": hash_gravity.tolist() if hash_gravity is not None else None,
    })
    reference_clock = build_reference_clock(
        clip_id=clip_id,
        robot=robot,
        target_sha256=target_hash,
        phase_mode="hold",
        phase_duration_s=duration_s,
        n_phase_targets=n_phase,
    )

    joint_literal = (f"np.asarray({_format_array_literal(joint_pos)}, "
                     f"dtype=np.float64).reshape(N_PHASE, N_JOINTS)")
    root_literal = (f"np.asarray({_format_array_literal(root_z)}, "
                    f"dtype=np.float64)")
    banner = ("Paid in EVERY mode. The automaton decides which TASK terms "
              "apply; it does\n# not change what the robot is supposed to be "
              "tracking, so the backbone is\n# mode-independent by "
              "construction. Same formula as `sculptor.refs.track`.")
    if placeholder:
        joint_literal = "np.zeros((N_PHASE, N_JOINTS), dtype=np.float64)"
        root_literal = "np.zeros(N_PHASE, dtype=np.float64)"
        if quat is not None:
            gravity_literal = (
                "np.tile(np.array([0.0, 0.0, -1.0], dtype=np.float64), "
                "(N_PHASE, 1))")
        banner = ("PLACEHOLDER TARGETS — this module is an authoring "
                  "scaffold, not a\n# trainable reward. The real reference "
                  "tables live in the module these\n# authored bodies are "
                  "grafted into; only the mode functions are copied\n# "
                  "across, so these values are never used to train anything.")

    constants = f'''import numpy as np

# ── reference-tracking backbone ────────────────────────────────────────
# {banner}
JOINT_NAMES = {joint_names!r}
N_JOINTS = {len(joint_names)}
N_PHASE = {n_phase}
REFERENCE_DURATION_S = {duration_s!r}
REFERENCE_ROOT_FRAME = {root_frame!r}
REFERENCE_TARGET_SAMPLING = {REFERENCE_TARGET_SAMPLING!r}
JOINT_ERR_WEIGHT = {JOINT_ERR_WEIGHT!r}
ROOT_ERR_WEIGHT = {ROOT_ERR_WEIGHT!r}
# 0.0 when the clip carries no root orientation, making the term an exact
# no-op rather than a silently-wrong upright target.
ORIENTATION_ERR_WEIGHT = {orientation_weight!r}
# Scales the WHOLE backbone, components included, so what is reported is what
# is paid. The three kernels are each <= 1 and each is near-maximal for a robot
# standing upright at nominal height, so at 1.0 the backbone pays ~2.3/step for
# doing nothing — more than any authored mode could earn for doing the task.
TRACKING_W = {tracking_weight!r}

TARGET_JOINT_POS = {joint_literal}
TARGET_ROOT_Z = {root_literal}
TARGET_GRAVITY = {gravity_literal}
'''

    scalar = '''
def reference_clock_scalar(info) -> float:
    """Where in the WHOLE composite we are — not where in the mode.

    The tracking target is the reference's own frame at this instant, and the
    reference does not restart per mode.
    """
    t = _elapsed_s(info)
    phase = (t / REFERENCE_DURATION_S) if REFERENCE_DURATION_S > 0.0 else 0.0
    return min(max(phase, 0.0), 0.999999)


def _phase_index(info) -> int:
    return int(reference_clock_scalar(info) * N_PHASE)


def _tracking(next_state, info):
    """(value, components) for the reference-tracking backbone, scalar path.

    Handles BOTH qpos layouts, because both really occur:

      * a full MuJoCo vector (7 free-joint DOFs + N actuated), from replay
        against a raw MuJoCo state;
      * an mjlab per-env row of just the N actuated joints — which is what the
        G1 task's reward contract declares (`qpos: (29,)`), and what
        `sculptor.edit`'s pre-flight probe builds. Slicing `qpos[7:7+N]` here
        raised on that contract.

    Taking the TRAILING N_JOINTS is correct for both (they coincide when the
    vector is exactly 7+N long) and matches the batched path, so the two cannot
    drift apart on the joint term.
    """
    qpos = np.asarray(next_state["qpos"], dtype=np.float64).reshape(-1)
    if qpos.shape[0] < N_JOINTS:
        raise ValueError(
            f"qpos has {qpos.shape[0]} entries, fewer than the {N_JOINTS} "
            f"tracked joints")
    i = _phase_index(info)
    joint_err = qpos[-N_JOINTS:] - TARGET_JOINT_POS[i]
    joint_term = float(np.exp(-JOINT_ERR_WEIGHT * np.mean(joint_err ** 2)))
    # Root height: prefer what the runner publishes, since mjlab's
    # `base_height_delta` is measured from the ROBOT's own episode start and is
    # the only anchor that means anything for origin-relative retargeted clips.
    # Fall back to absolute `qpos[2]` only when qpos really is a full MuJoCo
    # vector; a joints-only row has no root at index 2 to read.
    root0 = float(TARGET_ROOT_Z[0])
    if "base_height_delta" in info or "base_height" in info:
        base_height = float(info.get("base_height", root0))
        if REFERENCE_ROOT_FRAME == "absolute":
            root_err = base_height - float(TARGET_ROOT_Z[i])
        else:
            actual_delta = float(info.get(
                "base_height_delta", base_height - root0))
            root_err = actual_delta - (float(TARGET_ROOT_Z[i]) - root0)
    elif qpos.shape[0] >= 7 + N_JOINTS:
        root_err = float(qpos[2]) - float(TARGET_ROOT_Z[i])
    else:
        root_err = 0.0
    root_term = float(np.exp(-ROOT_ERR_WEIGHT * root_err ** 2))
    components = {"joint_tracking": joint_term, "root_tracking": root_term}
    if TARGET_GRAVITY is not None:
        gravity = np.asarray(
            next_state["projected_gravity_b"], dtype=np.float64).reshape(-1)[-3:]
        components["orientation_tracking"] = float(
            np.exp(-ORIENTATION_ERR_WEIGHT * np.mean(
                (gravity - TARGET_GRAVITY[i]) ** 2)))
    # Weighted before anything is returned, so the reported components are the
    # amounts actually added to the reward. Scaling only the total would leave
    # the diagnosis loop comparing an unpaid backbone against paid mode terms.
    components = {k: v * TRACKING_W for k, v in components.items()}
    return float(sum(components.values())), components

'''

    batched = '''
def reference_clock_batched(info, like):
    import torch

    t = _elapsed_s_batched(like, info)
    phase = torch.clamp(t / REFERENCE_DURATION_S, 0.0, 0.999999) \\
        if REFERENCE_DURATION_S > 0.0 else torch.zeros_like(like)
    return (phase + torch.zeros_like(like))[:, None]


def reference_target_index_batched(info, like):
    import torch

    phase = reference_clock_batched(info, like)[:, 0]
    return torch.clamp((phase * N_PHASE).long(), 0, N_PHASE - 1)


def _tracking_batched(next_state, info, like):
    """The training path's backbone.

    Joints are the TRAILING N_JOINTS of a per-env `qpos` row — the G1 task's
    contract declares `qpos: (29,)`, actuated joints only. Root height arrives
    as `info["base_height"]` and is compared as a DELTA from the reference's
    own first frame: retargeting zeroes root translation, so the clip's root_z
    sits near 0 while a standing G1 base is ~0.74 m, and an absolute comparison
    would saturate the kernel at zero for every frame no matter how well the
    motion tracked. `_tracking` follows both conventions, so the two paths
    agree wherever they can.
    """
    import torch

    qpos = next_state["qpos"]
    if qpos.shape[-1] < N_JOINTS:
        raise ValueError(
            f"batched qpos has {qpos.shape[-1]} columns, fewer than the "
            f"{N_JOINTS} tracked joints")
    i = reference_target_index_batched(info, like)

    target_joint = torch.as_tensor(
        TARGET_JOINT_POS, device=qpos.device, dtype=qpos.dtype)[i]
    joint_err = qpos[:, -N_JOINTS:] - target_joint
    joint_term = torch.exp(
        -JOINT_ERR_WEIGHT * torch.mean(joint_err ** 2, dim=-1))

    target_root = torch.as_tensor(
        TARGET_ROOT_Z, device=qpos.device, dtype=qpos.dtype)[i]
    root0 = float(TARGET_ROOT_Z[0])
    base_height = info.get("base_height", torch.zeros_like(like))
    if REFERENCE_ROOT_FRAME == "absolute":
        root_err = base_height - target_root
    else:
        actual_delta = info.get("base_height_delta", base_height - root0)
        root_err = actual_delta - (target_root - root0)
    root_term = torch.exp(-ROOT_ERR_WEIGHT * root_err ** 2)

    components = {"joint_tracking": joint_term, "root_tracking": root_term}
    if TARGET_GRAVITY is not None:
        target_gravity = torch.as_tensor(
            TARGET_GRAVITY, device=qpos.device, dtype=qpos.dtype)[i]
        gravity = next_state["projected_gravity_b"][:, -3:]
        components["orientation_tracking"] = torch.exp(
            -ORIENTATION_ERR_WEIGHT * torch.mean(
                (gravity - target_gravity) ** 2, dim=-1))
    # Same weighting as the scalar path, applied the same way, so replay and
    # training cannot disagree about how much the backbone is worth.
    components = {k: v * TRACKING_W for k, v in components.items()}
    total = torch.zeros_like(like)
    for v in components.values():
        total = total + v
    return total, components

'''
    return constants, scalar, batched, reference_clock


def generate_mode_reward_scaffold(
    graph: ModeGraph,
    *,
    behavior_goal: str = "",
    goal_by_mode: Optional[Mapping[str, str]] = None,
    clip_id: str = "",
    robot: str = "",
    clip: Optional[Mapping[str, Any]] = None,
    n_phase: int = 32,
    placeholder_targets: bool = False,
    horizon_s: Optional[float] = None,
    tracking_weight: float = 1.0,
) -> str:
    """Emit a reward module whose mode gating is correct by construction.

    Each mode gets a `_mode_<ident>(state, action, next_state, info)` returning
    `(float, dict)` and a `_mode_<ident>_batched(..., like)` returning
    `(tensor, dict)`. `compute_reward` pays ONLY the mode whose window contains
    the current wall-clock time; `compute_reward_batched` does the same PER ENV,
    which matters because mjlab's envs reset independently and are therefore in
    different modes at the same step. Both report `mode_<ident>` plus
    `active_mode_index`, so a per-mode metric can slice a rollout by mode
    without re-deriving the automaton.

    Pass `clip` (a loaded reference, `sculptor.reference.load_clip`) to include
    the reference-tracking backbone. Without it every mode is a stub paying
    zero, so the module only becomes trainable once every mode is authored —
    and even then it has nothing telling the policy to follow the reference.
    With it the scaffold is trainable IMMEDIATELY (it is the tracking reward
    that already works), and authoring adds mode-specific task terms on top.
    That layering is inspired by OGMP's separation between an oracle ansatz and
    task optimization, but the reference here is an open-loop clip sampled by
    episode time rather than an online receding-horizon oracle.

    Raises `ModeError` when the graph is structurally invalid, when two mode
    names collide once sanitized to identifiers, or when `clip` carries no
    per-joint target to track.
    """
    errors = validate_phase_window_execution_graph(graph)
    if errors:
        raise ModeError(
            "this reward has only an elapsed-time phase executor:\n  - "
            + "\n  - ".join(errors)
        )

    idents: dict[str, str] = {}
    for m in graph.modes:
        ident = mode_ident(m.name)
        if ident in idents.values():
            clash = next(k for k, v in idents.items() if v == ident)
            raise ModeError(
                f"modes {clash!r} and {m.name!r} both sanitize to {ident!r}; "
                "rename one — two modes sharing a function body is silent")
        idents[m.name] = ident

    windows = mode_windows_s(graph)
    # A Tier-D certificate covers this exact clip at its recorded cadence.
    # Stretching the windows to fill an episode creates an uncertified motion
    # while retaining the old content identity. Execute in clip time and make
    # any remaining budget an explicit terminal hold instead.
    graph_duration_s = max(
        (float(hi) for _, hi in windows.values()), default=0.0
    )
    clip_duration_s = graph_duration_s
    if clip is not None:
        try:
            clip_duration_s = reference_playback_duration_s(
                frame_count=len(clip["joint_pos"]),
                fps=float(clip["fps"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ModeError(
                "reference-tracking scaffold requires valid joint_pos/fps "
                "duration evidence"
            ) from exc
        if clip_duration_s > graph_duration_s + 1e-6:
            raise ModeError(
                f"exact reference duration {clip_duration_s:g}s exceeds the "
                f"mode graph duration {graph_duration_s:g}s"
            )
    horizon_s = float(horizon_s) if horizon_s and horizon_s > 0.0 else None
    if horizon_s is not None and horizon_s + 1e-6 < graph_duration_s:
        raise ModeError(
            f"episode horizon {horizon_s:g}s is shorter than the certified "
            f"motion schedule ({graph_duration_s:g}s); truncate/materialize "
            "the motion "
            "and obtain a new Tier-D certificate rather than silently "
            "retiming it"
        )
    time_scale = 1.0
    terminal_hold_s = max(
        0.0, (horizon_s or graph_duration_s) - clip_duration_s
    )
    execution_manifest = build_mode_execution_manifest(
        graph,
        terminal_hold_s=terminal_hold_s,
        certified_clip_duration_s=clip_duration_s,
    )
    execution_windows = execution_manifest.window_map
    goals = dict(goal_by_mode or {})
    order = [m.name for m in graph.modes]

    fns = "\n\n".join(
        f"def {MODE_FN_PREFIX}{idents[m.name]}(state, action, next_state, info):\n"
        + _stub_body(m, goals.get(m.name, ""))
        + f"\n\ndef {MODE_FN_PREFIX}{idents[m.name]}{BATCHED_FN_SUFFIX}"
          "(state, action, next_state, info, like):\n"
        + _stub_body_batched(m)
        for m in graph.modes
    )
    dispatch = ",\n".join(
        f"    {name!r}: {MODE_FN_PREFIX}{idents[name]}" for name in order)
    dispatch_b = ",\n".join(
        f"    {name!r}: {MODE_FN_PREFIX}{idents[name]}{BATCHED_FN_SUFFIX}"
        for name in order)

    has_track = clip is not None
    reference_clip_id = str(clip_id or (
        clip.get("clip_id") if isinstance(clip, Mapping) else "") or ""
    )
    reference_robot = str(robot or (
        clip.get("robot") if isinstance(clip, Mapping) else "") or ""
    )
    if has_track and (
        not reference_clip_id.strip() or not reference_robot.strip()
    ):
        raise ModeError(
            "reference-tracking scaffold requires non-empty clip_id and robot"
        )
    track_const, track_scalar, track_batched, reference_clock = (
        _tracking_block(
            clip, int(n_phase), clip_id=reference_clip_id,
            robot=reference_robot,
            placeholder=bool(placeholder_targets),
                        time_scale=time_scale,
                        tracking_weight=float(tracking_weight))
        if has_track else ("", "", "", {}))
    reference_clock_spec = (
        f'    "reference_clock": {reference_clock!r},\n'
        if has_track else ""
    )
    # The calls are spliced rather than always emitted-and-zeroed: a stubs-only
    # scaffold must not require `qpos` in the contract, since it does not read
    # the state at all.
    track_call = ("    track_value, track_components = _tracking(next_state, info)\n"
                  "    value = value + track_value\n"
                  "    out.update(track_components)\n") if has_track else ""
    track_call_b = (
        "    track_total, track_components = _tracking_batched(\n"
        "        next_state, info, like)\n"
        "    total = total + track_total\n"
        "    components.update(track_components)\n") if has_track else ""

    source = f'''"""Auto-generated per-mode reward scaffold{f" for clip {clip_id!r}" if clip_id else ""}.

Generated by `sculptor.mode_rewards.generate_mode_reward_scaffold` from a
validated `ModeGraph`. The mode gating below is DERIVED, not authored — both
Tier-D failures in this repo were phase-clock bugs, so the clock is not left to
generated code. Author the `{MODE_FN_PREFIX}*` bodies — TWO per mode, a scalar
one and a `{BATCHED_FN_SUFFIX}` twin, because mjlab only ever calls the batched
path — and leave the dispatch alone; regenerate from the graph rather than
hand-editing windows.

Behavior goal: {normalized_behavior_goal(behavior_goal) or "(unspecified)"}
"""
from __future__ import annotations

REWARD_SPEC: dict = {{
    "version": "mode-reward-v1",
    "description": "Per-mode reward over a {len(graph.modes)}-mode automaton.",
    "author": "sculptor",
    "parent_hash": None,
    "supports_batched": True,
    # Consumed by the per-mode metric layer: it slices a rollout by these
    # windows instead of scoring the episode as one undifferentiated blob.
    "mode_windows_s": {{{", ".join(f"{n!r}: {list(w)}" for n, w in execution_windows.items())}}},
    # Authoritative join between training and evaluation. Evaluators consume
    # these exact emitted windows instead of re-deriving raw clip time from the
    # graph. Certified clips are never fitted/retimed to an episode.
    "mode_execution_manifest": {execution_manifest.to_dict()!r},
    # Which composed clip this automaton came from. Load-bearing after
    # promotion: `promote_mode_reward` copies this module into the version
    # chain, and without the id the UI could not re-open the per-mode panel on
    # its own reward — it had to make the user search the clip library for it
    # by hand, twice.
    "reference_clip_id": {reference_clip_id!r},
    # The episode budget is provenance, not a retiming instruction. The
    # reference cadence remains 1.0 and any remainder is an explicit hold of
    # the terminal mode and final reference frame.
    "episode_horizon_s": {horizon_s!r},
    "clip_time_scale": {round(time_scale, 6)!r},
    "schedule_policy": "certified_clip_cadence_then_terminal_hold",
    "terminal_hold_s": {round(terminal_hold_s, 6)!r},
    # How much the imitation backbone is worth relative to the authored task
    # terms. Below 1.0 the clip is a style prior and the mission is the
    # objective; at 1.0 it is the other way round.
    "tracking_weight": {float(tracking_weight)!r},
    # Explicit capability bit for API/UI consumers. Inferring this by grepping
    # generated source made task-only scaffolds look like imitation rewards.
    "tracking_enabled": {has_track!r},
    # Authoring is a chain over one researcher intent. A later UI draft may
    # change independently; author_mode verifies this identity before making
    # an LLM call rather than quietly mixing terms from two objectives.
    "authoring_intent": {{
        "schema": 1,
        "behavior_goal": {normalized_behavior_goal(behavior_goal)!r},
        "sha256": {mode_authoring_intent_sha256(behavior_goal)!r},
    }},
{reference_clock_spec}    "reference_robot": {reference_robot!r},
    "hyperparameters": {{}},
    "references": [],
}}

#: Mode name -> (start_s, end_s), half-open. Seconds because the clock reads
#: `info["step_dt"]`; a step count would have to assume a control rate at build
#: time, which is exactly the assumption that broke Tier-D twice.
MODE_WINDOWS_S: dict = {_format_windows_literal(execution_windows, idents)}

#: Authoring order — also the order `active_mode_index` refers to.
MODE_ORDER: list = {order!r}

REFERENCE_FPS = {graph.fps!r}

#: Only used when the runner publishes no `step_dt`. The mjlab G1 tasks run
#: 0.005 s physics with decimation 4 (see `sculptor.refs.timing`), so this is
#: the real control rate rather than a round number.
DEFAULT_STEP_DT = 0.02

{track_const}

def _elapsed_s(info) -> float:
    """Wall time into the episode. `step_dt` is published per-step by the mjlab
    runner; falling back to a fixed rate would silently mis-gate every mode, so
    the fallback is the G1 task's real 0.02 s (50 Hz) rather than a guess."""
    step = float(info.get("episode_length", 0) or 0)
    step_dt = float(info.get("step_dt", 0.0) or 0.0) or DEFAULT_STEP_DT
    return step * step_dt


def active_mode(info) -> str:
    """Which mode owns the current instant.

    Time past the terminal window stays in the terminal mode: an episode
    running long is still *in* the last mode, not outside the automaton
    (matches `sculptor.modes.mode_at_frame`). Before the first window it is the
    entry mode, so there is never an instant with no owner.
    """
    t = _elapsed_s(info)
    for name in MODE_ORDER:
        lo, hi = MODE_WINDOWS_S[name]
        if lo <= t < hi:
            return name
    return MODE_ORDER[-1] if t >= MODE_WINDOWS_S[MODE_ORDER[-1]][0] \\
        else MODE_ORDER[0]


def _batch_like(action, next_state, info):
    """A zeros tensor of shape (num_envs,) to build every batched term from.

    Derived rather than assumed. `sculptor.edit`'s pre-flight probe builds
    `state`/`next_state` from the contract's state schema, so no single key is
    guaranteed present; `episode_length` is tried first because the mjlab runner
    publishes it PER ENV (`adapters/_mjlab_runner.py:649`), which is the fact
    that makes per-env mode masking meaningful at all.
    """
    import torch

    for v in (info.get("episode_length"), action,
              *tuple((next_state or {{}}).values())):
        if torch.is_tensor(v) and v.ndim >= 1 and v.shape[0] > 0:
            dtype = v.dtype if v.is_floating_point() else torch.float32
            return torch.zeros(v.shape[0], device=v.device, dtype=dtype)
    raise ValueError(
        "compute_reward_batched cannot determine the batch size: no tensor in "
        "info['episode_length'], action, or next_state")


def _elapsed_s_batched(like, info):
    """Per-env wall time into the episode — the batched twin of `_elapsed_s`.

    Envs reset independently, so at any given step they are at DIFFERENT points
    in the automaton. That is the whole reason this is a tensor: a scalar clock
    would put every env in the same mode and pay the wrong terms to most of
    them.
    """
    import torch

    step = info.get("episode_length", None)
    if not torch.is_tensor(step):
        step = torch.as_tensor(float(step or 0.0), device=like.device,
                               dtype=like.dtype)
    dt = info.get("step_dt", None)
    if not torch.is_tensor(dt):
        dt = torch.as_tensor(float(dt or 0.0), device=like.device,
                             dtype=like.dtype)
    dt = dt.to(like.dtype)
    dt = torch.where(dt > 0.0, dt, torch.full_like(dt, DEFAULT_STEP_DT))
    # `+ like` is a broadcast to (num_envs,), not arithmetic: `like` is zeros.
    return step.to(like.dtype) * dt + like


def _mode_masks(like, info):
    """One boolean mask per mode, in MODE_ORDER; exactly one True per env.

    Deliberately mirrors `active_mode` term for term — first matching window
    wins, leftovers go to the terminal mode when past its start and to the entry
    mode otherwise. A rollout scored by the scalar path and trained by this one
    must never disagree about which mode owns an instant.
    """
    import torch

    t = _elapsed_s_batched(like, info)
    matched = torch.zeros_like(t, dtype=torch.bool)
    masks = []
    for name in MODE_ORDER:
        lo, hi = MODE_WINDOWS_S[name]
        m = (t >= lo) & (t < hi) & (~matched)
        matched = matched | m
        masks.append(m)
    leftover = ~matched
    past_end = t >= MODE_WINDOWS_S[MODE_ORDER[-1]][0]
    masks[-1] = masks[-1] | (leftover & past_end)
    masks[0] = masks[0] | (leftover & (~past_end))
    return masks

{track_scalar}{track_batched}

{fns}


_MODE_FNS = {{
{dispatch},
}}

_MODE_FNS_BATCHED = {{
{dispatch_b},
}}


def compute_reward(state, action, next_state, info):
    """Tracking backbone (if any) plus ONLY the active mode's terms.

    Terms authored for one mode are not paid during another — that scoping is
    the entire point of the automaton. An episode-level sum would let a term
    written for landing punish the policy throughout a flight phase where the
    reference is deliberately pitched over. The backbone is exempt because it
    is not a task term: what the robot should be tracking does not change with
    the mode.
    """
    name = active_mode(info)
    value, components = _MODE_FNS[name](state, action, next_state, info)
    value = float(value)
    out = {{f"{MODE_COMPONENT_PREFIX}{{name}}": value,
           "active_mode_index": float(MODE_ORDER.index(name))}}
    for k, v in (components or {{}}).items():
        out[f"{{name}}.{{k}}"] = float(v)
{track_call}    return value, out


def compute_reward_batched(state, action, next_state, info):
    """The training path. Pay each env only the mode it is currently in.

    Every mode's function is evaluated for every env and then masked, which is
    what makes this vectorizable. The masking uses `torch.where` and NOT
    `mask * value` on purpose: a mode's terms are only defined inside its own
    window, and `0.0 * nan == nan`, so a multiply would let one out-of-window
    env poison the whole batch's reward. `where` discards the unselected branch
    outright, while a nan produced INSIDE the window still surfaces — which is
    the direction you want a numerical bug to fail in.
    """
    import torch

    like = _batch_like(action, next_state, info)
    masks = _mode_masks(like, info)
    zero = torch.zeros_like(like)

    total = zero.clone()
    index = zero.clone()
    components = {{}}
    for j, name in enumerate(MODE_ORDER):
        mask = masks[j]
        value, parts = _MODE_FNS_BATCHED[name](
            state, action, next_state, info, like)
        value = torch.as_tensor(
            value, device=like.device, dtype=like.dtype) + like
        paid = torch.where(mask, value, zero)
        total = total + paid
        index = index + torch.where(mask, torch.full_like(like, float(j)), zero)
        components[f"{MODE_COMPONENT_PREFIX}{{name}}"] = paid
        for k, v in (parts or {{}}).items():
            v = torch.as_tensor(v, device=like.device, dtype=like.dtype) + like
            components[f"{{name}}.{{k}}"] = torch.where(mask, v, zero)
    components["active_mode_index"] = index
{track_call_b}    return total, components
'''
    if has_track:
        spec = reward_spec_from_source(source)
        spec["tracking_backbone"] = mode_tracking_backbone_contract_from_source(
            source
        )
        source = _rewrite_reward_spec(source, spec)
    return source


def _fn_span(source: str, fn_name: str) -> Optional[tuple[int, int]]:
    """`(start, end)` character span of `fn_name`'s whole `def` block.

    Parsed rather than pattern-matched. The graft is load-bearing — it is how
    an authored mode reaches the trainable module — and a regex has to guess
    where a function ends from blank lines, which is a property of whatever
    formatting the model happened to emit. `ast` knows.

    Falls back to a regex only when the source does not parse, so a caller
    inspecting a half-written file still gets an answer instead of an
    exception.
    """
    import ast

    try:
        tree = ast.parse(source)
    except SyntaxError:
        m = re.search(
            rf"^def {re.escape(fn_name)}\(.*?\):\n.*?"
            rf"(?=\n+def |\n+_MODE_FNS|\Z)",
            source, re.M | re.S)
        return (m.start(), m.end()) if m else None

    lines = source.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == fn_name:
            # `lineno` is 1-based and excludes decorators, which the generated
            # module never uses; `end_lineno` is inclusive.
            return offsets[node.lineno - 1], offsets[node.end_lineno]
    return None


def _module_bindings(source: str) -> dict[str, tuple[int, int]]:
    """Module-level name -> character span of the statement that binds it.

    Only top-level statements count: a name bound inside a function is that
    function's business, not the module's.
    """
    import ast

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return {}
    lines = source.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    out: dict[str, tuple[int, int]] = {}
    for node in tree.body:
        span = (offsets[node.lineno - 1], offsets[node.end_lineno])
        names: list[str] = []
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names = [node.name]
        elif isinstance(node, ast.Assign):
            # Every name the statement binds, not just the bare-Name targets.
            # `_SETTLE_LO, _SETTLE_HI = 4.92, 6.92` is how a model naturally
            # writes a window pair, and skipping tuple targets meant
            # `_carry_helpers` did not know the module defined those names —
            # so the graft dropped the statement and the batched probe died on
            # `NameError: name '_SETTLE_HI' is not defined`.
            names = [n.id for t in node.targets
                     for n in ast.walk(t) if isinstance(n, ast.Name)]
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names = [node.target.id]
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.asname or a.name.split(".")[0] for a in node.names]
        for name in names:
            out.setdefault(name, span)
    return out


def _free_names(source: str, fn_name: str) -> set[str]:
    """Names `fn_name` reads that it does not itself bind.

    Approximate on purpose — a name that is both a parameter and a global read
    would be missed, which the generated code never does. What it has to catch
    is the case that matters: a call to a helper defined elsewhere.
    """
    import ast

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()
    fn = next((n for n in tree.body
               if isinstance(n, ast.FunctionDef) and n.name == fn_name), None)
    if fn is None:
        return set()
    bound = {a.arg for a in fn.args.args}
    bound |= {a.arg for a in fn.args.kwonlyargs}
    read: set[str] = set()
    for node in ast.walk(fn):
        if isinstance(node, ast.Name):
            (read if isinstance(node.ctx, ast.Load) else bound).add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node is not fn:
            bound.add(node.name)
        elif isinstance(node, ast.alias):
            bound.add(node.asname or node.name.split(".")[0])
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
    return read - bound


def _carry_helpers(base: str, authored: str, fn_names: Sequence[str]) -> str:
    """Append helpers the authored bodies call but `base` does not define.

    A model asked for one function often writes two — the first real authoring
    run came back with the mode calling an `_info_b` it had defined at module
    level, which the graft dropped, and the module then failed the batched
    probe with `NameError: name '_info_b' is not defined`. Prohibiting helpers
    in the prompt would be one answer; carrying them is the better one, since
    a helper shared by the scalar and batched halves is exactly how you keep
    the two from drifting.

    Only names that are (a) read by a grafted body, (b) undefined in `base`
    and (c) defined at module level in `authored` are carried, so nothing here
    can overwrite the dispatch, the windows or another mode. Transitive: a
    helper that calls a helper brings it along.
    """
    import builtins

    donor = _module_bindings(authored)
    have = set(_module_bindings(base)) | set(dir(builtins))
    wanted: list[str] = []
    queue = [n for fn in fn_names for n in sorted(_free_names(base, fn))]
    while queue:
        name = queue.pop(0)
        if name in have or name in wanted or name not in donor:
            continue
        wanted.append(name)
        queue.extend(sorted(_free_names(authored, name)))
    if not wanted:
        return base
    # Emit in the donor's own order so a helper that references another still
    # reads top-down, and so the result is stable across runs. Dedupe by span:
    # one statement can bind several names (`_LO, _HI = ...`), and emitting it
    # once per name would redefine it — harmless for a constant, a silent
    # double-definition for anything else.
    wanted.sort(key=lambda n: donor[n][0])
    spans = list(dict.fromkeys(donor[n] for n in wanted))
    blocks = [authored[lo:hi].rstrip("\n") for lo, hi in spans]
    return (base.rstrip("\n") + "\n\n\n"
            + "\n\n\n".join(blocks) + "\n")


def _body_after(source: str, fn_name: str) -> Optional[str]:
    """Source of `fn_name`'s body (everything after the `def` line), or None."""
    span = _fn_span(source, fn_name)
    if span is None:
        return None
    block = source[span[0]:span[1]]
    head, sep, body = block.partition(":\n")
    return body if sep else None


def _strip_prose(source: str, keep_prefix: str = MODE_FN_PREFIX) -> str:
    """Drop comments and docstrings, except from functions named `keep_prefix*`.

    Only used on the authoring twin. `apply_prompt_edit` rewrites the whole
    module, so every byte of prose in it is prose the model has to reproduce
    out of a bounded output budget — and the first two real runs both died on
    that budget. The per-mode docstrings are kept because they are the part the
    model is being asked to act on; the explanations of how the dispatch works
    are for humans reading the real module, and the real module still has them.

    Returns `source` unchanged if it does not parse, so this can never be the
    thing that breaks an authoring run.
    """
    import ast

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return source

    if (tree.body and isinstance(tree.body[0], ast.Expr)
            and isinstance(tree.body[0].value, ast.Constant)
            and isinstance(tree.body[0].value.value, str)):
        tree.body.pop(0)
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef) or node.name.startswith(keep_prefix):
            continue
        body = node.body
        if (body and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)):
            # A function whose only statement is its docstring would become an
            # empty body, which is a SyntaxError.
            node.body = body[1:] if len(body) > 1 else [ast.Pass()]
    return ast.unparse(ast.fix_missing_locations(tree)) + "\n"


def authoring_twin_source(
    graph: ModeGraph,
    *,
    clip: Optional[Mapping[str, Any]] = None,
    behavior_goal: str = "",
    clip_id: str = "",
    robot: str = "",
    n_phase: int = 4,
    horizon_s: Optional[float] = None,
    tracking_weight: float = 1.0,
) -> str:
    """A small, literal-free stand-in to run `apply_prompt_edit` against.

    Two measured problems make authoring against the real module unworkable,
    and this fixes both:

    1. `apply_prompt_edit` rewrites the WHOLE module. A backbone-carrying
       scaffold is ~27 KB of which most is a 32x29 table of float literals, and
       the model expands what it rewrites — the first real run truncated inside
       the table (`SyntaxError: '[' was never closed`). The tables here are
       `np.zeros(...)`, so there is nothing to mangle and nothing to spend
       output tokens on.
    2. `sculptor.edit` rejects a reward that returns the same value across its
       state probes — rightly, since a constant reward gives PPO no gradient.
       But a per-mode module is *deliberately* zero outside the active mode, so
       a stubs-only twin reads as constant-0 and is rejected for a property it
       is supposed to have. The placeholder backbone is state-dependent (it
       reads qpos, height and gravity), so the twin passes that gate on the
       same grounds the real module does.

    The fake numbers are harmless because only `_mode_*` functions are grafted
    back (`graft_mode_bodies`); no line written here reaches training. Pass the
    real `clip` so the twin has the right `N_JOINTS` and duration — an authored
    body that indexes joints must see the real joint count.
    """
    # `horizon_s` and `tracking_weight` must match the module the bodies are
    # grafted back into, or the twin gates on different windows — and reports a
    # different backbone magnitude — than the real thing.
    source = _strip_prose(generate_mode_reward_scaffold(
        graph, behavior_goal=behavior_goal, clip_id=clip_id, robot=robot,
        clip=clip,
        n_phase=n_phase, placeholder_targets=True, horizon_s=horizon_s,
        tracking_weight=tracking_weight))
    # `_strip_prose` removes function docstrings, which intentionally changes
    # the frozen AST digest even though this authoring twin is never executed.
    # Keep the twin internally self-consistent so validation can still prove
    # that the model only authored mode bodies before those bodies are grafted
    # into the real, target-bearing module.
    spec = reward_spec_from_source(source)
    if spec.get("tracking_enabled"):
        spec["tracking_backbone"] = mode_tracking_backbone_contract_from_source(
            source
        )
        source = _rewrite_reward_spec(source, spec)
    return source


def _horizon_of(source: str) -> Optional[float]:
    """The episode horizon a scaffold was fitted to, read back off its own
    windows. Recovering it from the source keeps the twin in step with the
    module even for scaffolds written before `episode_horizon_s` was recorded.
    """
    windows = windows_in_source(source)
    if not windows:
        return None
    span = max((hi for _, hi in windows.values()), default=0.0)
    return span if span > 0.0 else None


def _tracking_weight_of(source: str) -> float:
    """`TRACKING_W` as the module declares it; 1.0 for modules predating it.

    Read off the module rather than re-derived, for the same reason as
    `_horizon_of`: the twin has to describe the module that exists on disk, not
    the one today's generator would produce.
    """
    match = re.search(r"^TRACKING_W\s*=\s*([0-9.eE+-]+)\s*$", source, re.M)
    if not match:
        return 1.0
    try:
        return float(match.group(1))
    except ValueError:
        return 1.0


def graft_mode_bodies(base: str, authored: str,
                      mode_names: Sequence[str]) -> str:
    """Copy the named modes' functions out of `authored` into `base`.

    Why this exists: `apply_prompt_edit` rewrites the WHOLE module, and a
    scaffold carrying the tracking backbone is ~27 KB of which most is a
    32x29 table of float literals. Asking a model to reproduce those verbatim
    on every edit is a corruption waiting to happen — and it happened on the
    first real authoring run, which came back
    `SyntaxError: '[' was never closed`.

    So authoring runs against a stubs-only twin (small, no literals) and the
    result is transplanted here. That is the same division of labour the rest
    of this module already draws: the deterministic parts are generated, the
    model writes function bodies and nothing else. It also means a model that
    edits the dispatch, the windows or another mode's body simply has that
    edit dropped, rather than it having to be caught downstream.

    Raises `ModeError` when a named mode is missing from either side.
    """
    out = base
    grafted: list[str] = []
    for name in mode_names:
        ident = mode_ident(name)
        for fn in (MODE_FN_PREFIX + ident,
                   MODE_FN_PREFIX + ident + BATCHED_FN_SUFFIX):
            src_span = _fn_span(authored, fn)
            dst_span = _fn_span(out, fn)
            if src_span is None:
                raise ModeError(
                    f"authored module has no {fn} — nothing to graft for mode "
                    f"{name!r}")
            if dst_span is None:
                raise ModeError(f"target module has no {fn} to replace")
            out = (out[:dst_span[0]]
                   + authored[src_span[0]:src_span[1]]
                   + out[dst_span[1]:])
            grafted.append(fn)
    return _carry_helpers(out, authored, grafted)


def _component_names(source: str, fn_name: str) -> list[str]:
    """String keys of the dict literals inside `fn_name` — its components."""
    import ast

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    fn = next((n for n in tree.body
               if isinstance(n, ast.FunctionDef) and n.name == fn_name), None)
    if fn is None:
        return []
    names: list[str] = []
    for node in ast.walk(fn):
        if isinstance(node, ast.Dict):
            for k in node.keys:
                if isinstance(k, ast.Constant) and isinstance(k.value, str):
                    if k.value not in names:
                        names.append(k.value)
    return names


def summarize_authored_modes(twin: str, authored: str,
                             mode_names: Sequence[str]) -> str:
    """Note what the already-authored modes pay, without their bodies.

    Authoring is one mode per call, so by the third call the module carries two
    finished modes — and `apply_prompt_edit` makes the model reproduce all of
    it. Grafting the real neighbours in was the first attempt at telling the
    model what they own; it put the twin back over the output budget and both
    attempts at mode 'approach' came back truncated
    (`'(' was never closed`).

    What the model actually needs from a neighbour is which terms are already
    paid, so it does not pay them twice — not how they are computed. That is a
    line of component names. The summary never leaves the twin: the graft back
    into the real module copies one mode, this one.
    """
    out = twin
    for name in mode_names:
        ident = mode_ident(name)
        scalar = MODE_FN_PREFIX + ident
        batched = scalar + BATCHED_FN_SUFFIX
        comps = _component_names(authored, scalar) or ["(unnamed)"]
        listed = ", ".join(comps)
        pairs = ", ".join(f"{c!r}: 0.0" for c in comps if c != "(unnamed)")
        for fn, sig, ret in (
            (scalar, "(state, action, next_state, info)",
             f"    return 0.0, {{{pairs}}}\n"),
            (batched, "(state, action, next_state, info, like)",
             f"    return like, {{{', '.join(f'{c!r}: like' for c in comps if c != '(unnamed)')}}}\n"),
        ):
            span = _fn_span(out, fn)
            if span is None:
                continue
            block = (f"def {fn}{sig}:\n"
                     f"    \"\"\"ALREADY AUTHORED — pays {listed}. Shown so you do "
                     f"not pay these again; do not edit, it is discarded.\"\"\"\n"
                     f"    del state, action, next_state, info\n"
                     f"{ret}")
            out = out[:span[0]] + block + out[span[1]:]
    return out


def authored_modes(source: str, *, require_batched: bool = True) -> dict[str, bool]:
    """`{mode_name: is_authored}` for a scaffold's source.

    A stub is detected by its marker, not by comparing against a regenerated
    scaffold — an author may legitimately reformat a body, and re-deriving the
    scaffold to diff against it would call every such edit a stub.

    Both halves must be authored by default. A mode whose scalar body is written
    and whose batched body is still a stub *evaluates* correctly in replay and
    pays exactly zero in training, since mjlab only ever calls the batched path
    (`adapters/mjlab.py:670`) — a discrepancy that looks like a bad reward
    rather than a missing one. Pass `require_batched=False` only for adapters
    that call the scalar path (`sculpt.py:3485` decides which those are).
    """
    order_match = re.search(r"^MODE_ORDER: list = (\[.*?\])$", source, re.M | re.S)
    if not order_match:
        return {}
    try:
        names = eval(order_match.group(1), {"__builtins__": {}})  # noqa: S307
    except Exception:  # noqa: BLE001 — malformed scaffold, not a crash site
        return {}

    out: dict[str, bool] = {}
    for name in names:
        try:
            ident = mode_ident(name)
        except ModeError:
            continue
        scalar = _body_after(source, MODE_FN_PREFIX + ident)
        done = scalar is not None and "UNAUTHORED STUB" not in scalar
        if require_batched:
            batched = _body_after(
                source, MODE_FN_PREFIX + ident + BATCHED_FN_SUFFIX)
            done = done and batched is not None \
                and "UNAUTHORED STUB" not in batched
        out[name] = done
    return out


def validate_mode_reward_source(source: str, graph: ModeGraph) -> list[str]:
    """Every structural problem at once, mirroring `validate_mode_graph`.

    Checks that the module still matches the automaton it was generated from —
    a graph that gained or renamed a mode after the scaffold was written would
    otherwise train with a mode whose terms are never paid, which is precisely
    the silent dead end `validate_mode_graph`'s reachability check exists to
    prevent one level up.

    Unauthored stubs are reported but are NOT errors on their own: authoring is
    incremental by design (one mode per `apply_prompt_edit` call), so a
    partially authored scaffold is a normal intermediate state. Callers that
    require completeness should check `authored_modes` explicitly.
    """
    errors: list[str] = list(validate_phase_window_execution_graph(graph))
    if "def compute_reward(" not in source:
        errors.append("source defines no compute_reward")
    if "def compute_reward_batched(" not in source:
        errors.append(
            "source defines no compute_reward_batched — mjlab dispatches to "
            "it and treats its absence as a reward-contract violation, so the "
            "modes would never be paid during training")
    if "MODE_WINDOWS_S" not in source:
        errors.append("source has no MODE_WINDOWS_S — mode gating is missing")

    for m in graph.modes:
        try:
            ident = mode_ident(m.name)
        except ModeError as e:
            errors.append(str(e))
            continue
        if f"def {MODE_FN_PREFIX}{ident}(" not in source:
            errors.append(
                f"mode {m.name!r}: no {MODE_FN_PREFIX}{ident} function — its "
                "terms could never be paid")
        if f"def {MODE_FN_PREFIX}{ident}{BATCHED_FN_SUFFIX}(" not in source:
            errors.append(
                f"mode {m.name!r}: no "
                f"{MODE_FN_PREFIX}{ident}{BATCHED_FN_SUFFIX} function — its "
                "terms would be paid in replay and silently skipped in "
                "training")

    errors.extend(_window_agreement_errors(source, graph))
    # New scaffolds publish the authoritative train/eval schedule. Keep legacy
    # modules readable, but when the manifest exists it must agree with both the
    # graph and the literal the reward actually dispatches against.
    source_spec = reward_spec_from_source(source)
    raw_manifest = source_spec.get("mode_execution_manifest")
    if raw_manifest is not None:
        from sculptor.modes import (
            ModeExecutionManifest,
            validate_mode_execution_manifest,
        )

        try:
            manifest = ModeExecutionManifest.from_dict(raw_manifest)
        except ModeError as exc:
            errors.append(str(exc))
        else:
            errors.extend(validate_mode_execution_manifest(manifest, graph))
            if manifest.window_map != windows_in_source(source):
                errors.append(
                    "REWARD_SPEC mode_execution_manifest windows do not match "
                    "MODE_WINDOWS_S — training and evaluation would use "
                    "different schedules"
                )
    if source_spec.get("tracking_enabled"):
        stored_backbone = source_spec.get("tracking_backbone")
        try:
            observed_backbone = mode_tracking_backbone_contract_from_source(
                source
            )
        except (ModeError, ValueError) as exc:
            errors.append(f"tracking backbone is invalid: {exc}")
        else:
            if not isinstance(stored_backbone, Mapping):
                errors.append(
                    "REWARD_SPEC.tracking_backbone is missing"
                )
            elif dict(stored_backbone) != observed_backbone:
                errors.append(
                    "REWARD_SPEC.tracking_backbone is stale relative to "
                    "the immutable targets/schedule/dispatch/compute runtime"
                )
    return errors


def windows_in_source(source: str) -> dict[str, tuple[float, float]]:
    """`MODE_WINDOWS_S` as the module actually declares it, or {} if unreadable.

    Parsed, not string-matched: the literal is no longer predictable from the
    graph alone once the automaton has been fitted to an episode horizon.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return {}
    for node in tree.body:
        targets = (node.targets if isinstance(node, ast.Assign)
                   else [node.target] if isinstance(node, ast.AnnAssign)
                   else [])
        if not any(isinstance(t, ast.Name) and t.id == "MODE_WINDOWS_S"
                   for t in targets):
            continue
        try:
            raw = ast.literal_eval(node.value)
        except (ValueError, SyntaxError):
            return {}
        if not isinstance(raw, dict):
            return {}
        return {str(k): (float(v[0]), float(v[1])) for k, v in raw.items()}
    return {}


def _declared_time_scale(source: str) -> Optional[float]:
    """`REWARD_SPEC['clip_time_scale']`, or None if the module predates it."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    for node in tree.body:
        targets = (node.targets if isinstance(node, ast.Assign)
                   else [node.target] if isinstance(node, ast.AnnAssign)
                   else [])
        if not any(isinstance(t, ast.Name) and t.id == "REWARD_SPEC"
                   for t in targets):
            continue
        try:
            spec = ast.literal_eval(node.value)
        except (ValueError, SyntaxError):
            return None
        value = spec.get("clip_time_scale") if isinstance(spec, dict) else None
        return float(value) if isinstance(value, (int, float)) else None
    return None


def _window_agreement_errors(source: str, graph: ModeGraph) -> list[str]:
    """Do the module's windows still describe THIS graph?

    New scaffolds carry a validated execution manifest. Its non-terminal
    windows are the certified clip cadence and its terminal window may include
    one explicit post-clip hold. The literal the reward dispatches against
    must equal that manifest exactly. Legacy modules without a manifest retain
    exact raw graph-time validation; no proportional retiming is accepted.
    """
    got = windows_in_source(source)
    if not got:
        return ["source has an unreadable MODE_WINDOWS_S — mode gating cannot "
                "be verified against the automaton"]
    declared = _declared_time_scale(source)
    if declared is not None and abs(declared - 1.0) > 1e-6:
        return [
            f"clip_time_scale {declared:.4f} retimes a certified reference; "
            "materialize the transformed clip under a new identity and obtain "
            "a new Tier-D certificate before promotion"
        ]
    raw_manifest = reward_spec_from_source(source).get(
        "mode_execution_manifest"
    )
    if raw_manifest is None:
        want = mode_windows_s(graph)
    else:
        from sculptor.modes import (
            ModeExecutionManifest,
            validate_mode_execution_manifest,
        )

        try:
            manifest = ModeExecutionManifest.from_dict(raw_manifest)
        except ModeError as exc:
            return [str(exc)]
        manifest_errors = validate_mode_execution_manifest(manifest, graph)
        if manifest_errors:
            return [
                f"execution manifest is stale relative to the graph: {error}"
                for error in manifest_errors
            ]
        want = manifest.window_map

    missing = [n for n in want if n not in got]
    if missing:
        return [f"mode {n!r}: no window in MODE_WINDOWS_S — the scaffold is "
                f"stale relative to the graph; regenerate it" for n in missing]
    extras = [n for n in got if n not in want]
    if extras:
        return [
            "MODE_WINDOWS_S contains modes absent from the graph/manifest: "
            f"{extras!r}"
        ]
    errors: list[str] = []
    for name, (lo, hi) in want.items():
        glo, ghi = got[name]
        # 1 ms, comfortably above the 4-dp reference-window rounding.
        if abs(glo - lo) > 1e-3 or abs(ghi - hi) > 1e-3:
            errors.append(
                f"mode {name!r}: window {(round(glo, 4), round(ghi, 4))} is not "
                f"the admitted execution window {(lo, hi)} — the scaffold is "
                "stale relative to the graph/manifest, or a window was moved "
                "by hand; "
                f"regenerate it")
    return errors


def _render_authoring_prompt(graph: ModeGraph, mode_name: str,
                             goal_text: str, mode_text: str,
                             windows: Optional[
                                 Mapping[str, tuple[float, float]]] = None,
                             task_brief: str = "",
                             ) -> str:
    """The prompt body. Split out so `mode_authoring_prompt` can measure the
    fixed part before deciding how much free text fits.

    `windows` overrides the graph's clip-time windows. The prompt states the
    mode's window on purpose, so once a scaffold has been fitted to an episode
    horizon it must state the FITTED window — otherwise the model reasons about
    a 0.82 s approach while the module pays one lasting 2.37 s.

    `task_brief` is the world and goal the robot is being trained in, rendered
    by the caller (`sculptor.mode_rewards.task_brief`). It is empty for a pure
    imitation project. Without it the prompt describes a clip and nothing else,
    so a model can only write terms over proprioception — gait quality,
    uprightness, stillness — every one of which a robot standing in front of
    the course maximizes. On the platform-ascent-showcase run that produced
    four modes' worth of terms, none of which mentioned the platforms, and the
    policy stood still for three iterations. The goal channels were published
    by the runner the whole time; nothing told the author they existed.
    """
    mode = graph.mode(mode_name)
    windows = dict(windows) if windows else mode_windows_s(graph)
    lo, hi = windows[mode_name]
    duration_qa = mode_duration_qa(windows)
    duration_row = next(
        row for row in duration_qa["modes"] if row["name"] == mode_name)
    duration_warning = any(
        warning["mode"] == mode_name
        for warning in duration_qa["warnings"]
    )
    order = [m.name for m in graph.modes]
    i = order.index(mode_name)

    neighbours = []
    if i > 0:
        neighbours.append(
            f"after {order[i - 1]!r} (ends {windows[order[i - 1]][1]:g}s)")
    if i + 1 < len(order):
        neighbours.append(
            f"before {order[i + 1]!r} (starts {windows[order[i + 1]][0]:g}s)")
    neighbour_line = "; ".join(neighbours) if neighbours else "the only mode"
    duration_advisory = (
        "LONG-WINDOW ADVISORY: this mode dominates the execution schedule. "
        "Gate stationary bonuses on task progress and verify per-mode reward "
        "mass in rollout evidence.\n"
        if duration_warning else ""
    )

    ident = mode_ident(mode_name)
    return (
        f"Author `{MODE_FN_PREFIX}{ident}` and its batched twin "
        f"`{MODE_FN_PREFIX}{ident}{BATCHED_FN_SUFFIX}` — the reward for mode "
        f"{mode_name!r} ONLY. Both must compute the SAME quantity: the scalar "
        f"one is scored in replay, the batched one is what trains, and "
        f"authoring one without the other silently pays nothing where it "
        f"matters.\n\n"
        f"Overall behavior: {goal_text or '(unspecified)'}\n"
        f"This mode's job: {mode_text}\n"
        f"Window: {lo:g}s-{hi:g}s (reference frames "
        f"[{mode.frame_range[0]}, {mode.frame_range[1]}) at {graph.fps:g} fps); "
        f"{neighbour_line}.\n"
        f"Reward exposure: {duration_row['duration_s']:g}s of the "
        f"{duration_qa['episode_duration_s']:g}s execution schedule "
        f"({duration_row['episode_share']:.1%}). Per-step reward is summed "
        "raw and is NOT duration-normalized, so a constant or state-only "
        "term accumulates for this whole window.\n"
        f"{duration_advisory}\n"
        f"{task_brief}"
        "Scope:\n"
        "- Called ONLY inside that window. Do not re-detect the phase — the "
        "dispatch already did.\n"
        "- Do not reward or penalize what the neighbouring modes own. A term "
        "that is right here but reads as a global constraint is the main "
        "failure.\n"
        "- Return `(value, components)`; snake_case component names, the SAME "
        "ones in both halves. They are reported as `<mode>.<name>` and scored "
        "against this window's slice of the rollout.\n"
        "- Leave `compute_reward`, `compute_reward_batched`, `MODE_WINDOWS_S`, "
        "`MODE_ORDER`, `_mode_masks` and the other modes untouched.\n"
        f"- A shared helper is fine — define it at module level, name it "
        f"`_{ident}_<what>`, and both halves may call it. Anything you add "
        "elsewhere is discarded.\n"
        "\nBatched half — signature `(state, action, next_state, info, like)`:\n"
        "- `like` is zeros of shape (num_envs,); build terms from it "
        "(`torch.zeros_like(like)`, `torch.full_like(like, c)`) so device and "
        "dtype follow the env.\n"
        "- It runs for EVERY env and is masked afterwards, so it must be "
        "finite outside this window too: no unguarded div, log or index that "
        "assumes time is inside it.\n"
        "- Return tensors of shape (num_envs,), not floats.\n"
        "- Arithmetic on a bool tensor raises; use `mask.float()`."
    )


#: Cap on how many course elements the brief lists. A long course would eat the
#: prompt budget `_fit_free_text` divides up, and the shape of the first dozen
#: is what a mode's terms actually need.
MAX_BRIEF_ELEMENTS = 12


def _element_line(element: Mapping[str, Any]) -> str:
    """One course element as `kind id: k=v, k=v`, in the units the spec uses."""
    nominal = element.get("nominal") or {}
    dims = ", ".join(
        f"{k.removesuffix('_m')} {float(v):g} m"
        for k, v in sorted(nominal.items())
        if isinstance(v, (int, float)))
    kind = str(element.get("element") or "element")
    ident = str(element.get("id") or "")
    return f"  {kind} {ident}: {dims}" if dims else f"  {kind} {ident}"


def _number_vector(value: Any) -> Optional[str]:
    """Compact vector formatting for author-facing world geometry."""
    if (not isinstance(value, Sequence)
            or isinstance(value, (str, bytes))
            or not value
            or not all(isinstance(item, (int, float)) for item in value)):
        return None
    return "(" + ", ".join(f"{float(item):g}" for item in value) + ")"


def _world_object_line(
    name: str,
    item: Mapping[str, Any],
    zones: Mapping[str, Any],
) -> str:
    """One WorldSpec-v2 object with its admitted env-local geometry."""
    shape = str(item.get("shape") or "object")
    nominal = item.get("nominal")
    nominal = nominal if isinstance(nominal, Mapping) else {}
    pose = nominal.get("pose")
    pose = pose if isinstance(pose, Mapping) else {}
    details: list[str] = []
    position = _number_vector(pose.get("position_m"))
    if position:
        details.append(f"env-local center {position} m")
    placement = str(pose.get("placement") or "").strip()
    if placement:
        details.append(f"placement {placement}")
        if placement.startswith("zone:"):
            zone_id = placement.removeprefix("zone:")
            zone = zones.get(zone_id)
            zone = zone if isinstance(zone, Mapping) else {}
            center = zone.get("center_m")
            if (isinstance(center, Sequence)
                    and not isinstance(center, (str, bytes))
                    and len(center) == 2
                    and all(isinstance(v, (int, float)) for v in center)
                    and isinstance(pose.get("z_m"), (int, float))):
                resolved = _number_vector([
                    float(center[0]), float(center[1]), float(pose["z_m"]),
                ])
                details.append(f"env-local center {resolved} m")
    orientation = _number_vector(pose.get("quaternion_wxyz"))
    if orientation:
        details.append(f"quaternion wxyz {orientation}")
    size = _number_vector(nominal.get("size_m"))
    if size:
        details.append(f"size {size} m")
    for key, value in sorted(nominal.items()):
        if key in {"pose", "rgba", "size_m"} or not isinstance(
                value, (int, float)):
            continue
        label = str(key).removesuffix("_m").replace("_", " ")
        unit = " m" if str(key).endswith("_m") else ""
        details.append(f"{label} {float(value):g}{unit}")
    details.append("fixed" if item.get("fixed") is True else "movable")
    route = str(item.get("route_semantics") or "").strip()
    if route:
        details.append(f"route {route}")
    suffix = ", ".join(details)
    return f"  {shape} {name}: {suffix}" if suffix else f"  {shape} {name}"


def _zone_line(name: str, item: Mapping[str, Any]) -> str:
    """One WorldSpec-v2 goal/spawn zone in the declared env-local frame."""
    kind = str(item.get("kind") or "zone")
    details: list[str] = []
    center = _number_vector(item.get("center_m"))
    if center:
        details.append(f"env-local center {center} m")
    for key, value in sorted(item.items()):
        if key in {"kind", "center_m"} or not isinstance(value, (int, float)):
            continue
        label = str(key).removesuffix("_m").replace("_", " ")
        unit = " m" if str(key).endswith("_m") else ""
        details.append(f"{label} {float(value):g}{unit}")
    suffix = ", ".join(details)
    return f"  {kind} {name}: {suffix}" if suffix else f"  {kind} {name}"


#: Catalog `access` value that means "a reward term may read this". Everything
#: else is published for metrics only and is NOT in the contract's
#: `expected_info_keys`, so `sculptor.edit`'s grounding check rejects any term
#: that reads it. Naming them in the brief anyway — as off-limits — is
#: deliberate: a model told only about the distance channel invents a
#: `waypoint_index` read on its own, and fails validation after the model call.
SHAPING_ACCESS = "shared_shaping"


def task_brief(task: Optional[Mapping[str, Any]],
               world: Optional[Mapping[str, Any]],
               channels: Optional[Sequence[Mapping[str, Any]]] = None) -> str:
    """The mission section of an authoring prompt, or "" when there is none.

    Renders three things the author cannot otherwise know: the course geometry,
    the relevant goal/region/object/contact channels the runner publishes into
    `info` (by exact key and split by whether a reward may read them), and the
    magnitude discipline that keeps a stand-still policy from out-earning a
    working one.

    `channels` is the project's channel catalog (`channel_catalog["channels"]`).
    Without it the brief still describes the course and the goal, but names no
    channel — better than naming one the contract does not ground.

    Empty for a project with no goal — a pure imitation reward should not be
    told to chase a course that does not exist.
    """
    shared = dict((task or {}).get("shared") or task or {})
    goal = dict(shared.get("goal") or {})
    goal_id = str(goal.get("id") or "").strip()
    goal_type = str(goal.get("type") or "").strip()
    if not goal_id or not goal_type:
        return ""

    lines = ["MISSION — what this reward is FOR. The reference clip is a style",
             "prior; the world below is the objective."]

    shared_world = dict((world or {}).get("shared") or world or {})
    obstacles = dict(shared_world.get("obstacles") or {})
    course = [item for item in (obstacles.get("course") or [])
              if isinstance(item, Mapping)]
    objects_raw = shared_world.get("objects") or {}
    objects = (dict(objects_raw)
               if isinstance(objects_raw, Mapping) else {})
    zones_raw = shared_world.get("zones") or {}
    zones = dict(zones_raw) if isinstance(zones_raw, Mapping) else {}
    rendered_elements = 0
    if course and rendered_elements < MAX_BRIEF_ELEMENTS:
        start = obstacles.get("start_offset_m")
        head = f"Course ({obstacles.get('layout') or 'linear'})"
        if isinstance(start, (int, float)):
            head += f", robot starts {float(start):g} m before it"
        lines.append(head + ", in order:")
        selected = course[:MAX_BRIEF_ELEMENTS]
        lines.extend(_element_line(item) for item in selected)
        rendered_elements += len(selected)

    if objects and rendered_elements < MAX_BRIEF_ELEMENTS:
        selected_names = sorted(objects)[:MAX_BRIEF_ELEMENTS - rendered_elements]
        lines.append("World objects:")
        lines.extend(
            _world_object_line(name, objects[name], zones)
            for name in selected_names
            if isinstance(objects[name], Mapping)
        )
        rendered_elements += len(selected_names)

    if zones and rendered_elements < MAX_BRIEF_ELEMENTS:
        selected_names = sorted(zones)[:MAX_BRIEF_ELEMENTS - rendered_elements]
        lines.append("Goal and route zones:")
        lines.extend(
            _zone_line(name, zones[name])
            for name in selected_names
            if isinstance(zones[name], Mapping)
        )
        rendered_elements += len(selected_names)

    total_elements = len(course) + len(objects) + len(zones)
    if total_elements > rendered_elements:
        lines.append(f"  … and {total_elements - rendered_elements} more")

    success = dict(goal.get("success") or {})
    goal_line = f"Goal: {goal_type} {goal_id!r}"
    if success.get("predicate"):
        goal_line += f" — {success['predicate']}"
    if isinstance(success.get("hold_s"), (int, float)):
        goal_line += f", held {float(success['hold_s']):g}s"
    lines.append(goal_line + ".")

    event_sequence = shared.get("event_sequence")
    event_sequence = (
        event_sequence if isinstance(event_sequence, Mapping) else {}
    )
    event_id = str(event_sequence.get("id") or "").strip()
    event_phases = [
        phase for phase in (event_sequence.get("phases") or [])
        if isinstance(phase, Mapping)
    ]
    if event_id and event_phases:
        phase_ids = [
            str(phase.get("id") or "unnamed") for phase in event_phases
        ]
        lines.append(
            f"Event program {event_id!r}, in order: "
            + " -> ".join(phase_ids)
            + "."
        )
        for index, phase in enumerate(event_phases):
            phase_id = phase_ids[index]
            until = phase.get("until")
            if isinstance(until, Mapping):
                fields = ", ".join(
                    f"{str(key).replace('_', ' ')}={value}"
                    for key, value in until.items()
                    if key != "support_contacts"
                )
                if fields:
                    lines.append(f"  {phase_id} advances when {fields}")
            hold = phase.get("minimum_hold_s")
            if isinstance(hold, (int, float)):
                lines.append(f"  {phase_id} requires {float(hold):g}s hold")

    raw_waypoints = goal.get("waypoints") or []
    relevant_regions = {
        str(name) for name in raw_waypoints
        if isinstance(name, str) and name
    } if (isinstance(raw_waypoints, Sequence)
          and not isinstance(raw_waypoints, (str, bytes))) else set()
    if isinstance(goal.get("region"), str) and goal.get("region"):
        relevant_regions.add(str(goal["region"]))
    relevant_entities = set(objects)
    if isinstance(goal.get("subject"), str) and goal.get("subject"):
        relevant_entities.add(str(goal["subject"]))
    contacts = shared.get("contacts") or {}
    relevant_contact_groups = {
        group for group in ("desired", "forbidden", "terminate_on")
        if isinstance(contacts, Mapping) and contacts.get(group)
    }

    def _is_relevant(channel: Mapping[str, Any]) -> bool:
        source = channel.get("source") or {}
        if not isinstance(source, Mapping):
            return False
        return any((
            str(source.get("goal") or "") == goal_id,
            str(source.get("region") or "") in relevant_regions,
            str(source.get("entity") or "") in relevant_entities,
            str(source.get("object") or "") in relevant_entities,
            str(source.get("group") or "") in relevant_contact_groups,
            str(source.get("event_sequence") or "") == event_id
            and bool(event_id),
        ))

    mine = [c for c in (channels or [])
            if isinstance(c, Mapping) and _is_relevant(c)]
    readable = [c for c in mine if c.get("access") == SHAPING_ACCESS]
    metric_only = [c for c in mine if c.get("access") != SHAPING_ACCESS]

    if readable:
        lines += [
            "",
            "Task channels your terms MAY read. They are in `info` every step;",
            "use `info.get(<key>)` and give both halves the same fallback:",
        ]
        lines += [f"  {c.get('name')} — {c.get('metric_role') or 'task signal'}"
                  for c in readable]
    if metric_only:
        lines += [
            "",
            "Published for METRICS ONLY — reading one is rejected as ungrounded,",
            "because it is not in the reward contract's info keys:",
        ]
        lines += [f"  {c.get('name')}" for c in metric_only]

    progress = next((c.get("name") for c in readable
                     if (c.get("metric_role") == "progress"
                         and str((c.get("source") or {}).get("goal") or "")
                         == goal_id)), None)
    if not progress:
        progress = next((c.get("name") for c in readable
                         if c.get("metric_role") == "progress"), None)
    if progress:
        lines += [
            "",
            f"REQUIRED: include a dense progress term built on `{progress}`,",
            "and make it the LARGEST term in this mode. Dense means it pays for",
            "the first centimetre closed, not on arrival — an arrival-gated",
            "bonus is unreachable from a policy that has never arrived.",
        ]
    lines += [
        "",
        "Anything a MOTIONLESS robot can max out (upright, stillness, pose,",
        "gait shape) must be gated on progress or kept small: standing still",
        "already collects ~2/step from the tracking backbone and the base",
        "locomotion terms, so an ungated stationary term competes with the",
        "mission instead of serving it.",
        "",
    ]
    return "\n".join(lines) + "\n"


def _fit_free_text(behavior_goal: str, mode_goal: str, *,
                   fixed: int) -> tuple[str, str]:
    """Squeeze the two caller-supplied strings into what's left of the budget.

    `apply_prompt_edit` hard-rejects a prompt over `MAX_PROMPT_CHARS`
    (`edit.py:2042`), and a behavior goal is free text a user typed — so
    without this, a long goal fails at the *end* of the authoring call, after
    the KG query, with an error about a character count rather than about the
    goal. Truncating here is deterministic and visible in `--print-prompt`.
    """
    goal = " ".join(str(behavior_goal or "").split())
    mode = " ".join(str(mode_goal or "").split())
    room = MAX_PROMPT_CHARS - fixed
    if len(goal) + len(mode) <= room:
        return goal, mode
    # The mode's own job is the more specific of the two, so it keeps its half
    # of the budget outright and the overall goal absorbs the truncation.
    half = max(0, room // 2)
    if len(mode) > half:
        mode = mode[:max(0, half - 1)].rstrip() + "…"
    goal_room = max(0, room - len(mode))
    if len(goal) > goal_room:
        goal = goal[:max(0, goal_room - 1)].rstrip() + "…"
    return goal, mode


def mode_authoring_prompt(
    graph: ModeGraph,
    mode_name: str,
    *,
    behavior_goal: str = "",
    mode_goal: str = "",
    windows: Optional[Mapping[str, tuple[float, float]]] = None,
    task_brief: str = "",
) -> str:
    """The per-mode authoring instruction for `apply_prompt_edit`.

    Deliberately states the mode's window and its neighbours: the most common
    way per-mode authoring goes wrong is a term that is correct for its mode but
    written as though it applied to the whole episode (e.g. "keep both feet on
    the ground" authored for an approach mode, which then reads as a global
    constraint to anyone editing later). Naming the neighbours makes the scope
    explicit in the prompt rather than implicit in the gating.

    The result is guaranteed to fit `MAX_PROMPT_CHARS`; see `_fit_free_text`
    for why that is enforced here rather than left to the caller.
    """
    mode = graph.mode(mode_name)          # KeyError here is a caller bug
    goal_text, mode_text = _fit_free_text(
        behavior_goal, mode_goal or mode.name,
        fixed=len(_render_authoring_prompt(graph, mode_name, "", "", windows,
                                           task_brief)))
    return _render_authoring_prompt(graph, mode_name, goal_text, mode_text,
                                    windows, task_brief)


__all__ = [
    "AUTHOR_MAX_TOKENS",
    "BATCHED_FN_SUFFIX",
    "MAX_PROMPT_CHARS",
    "MODE_BINDING_CONTEXT_REFS",
    "MODE_COMPONENT_PREFIX",
    "MODE_FN_PREFIX",
    "ModeAuthorError",
    "authored_modes",
    "author_mode",
    "author_modes",
    "authoring_twin_source",
    "generate_mode_reward_scaffold",
    "graft_mode_bodies",
    "mode_authoring_prompt",
    "mode_duration_qa",
    "mode_ident",
    "mode_windows_s",
    "probe_info_keys",
    "probe_reward_module",
    "promote_mode_reward",
    "summarize_authored_modes",
    "task_brief",
    "validate_mode_reward_source",
]


# ── the authoring call itself ─────────────────────────────────────────────
#
# Lives here rather than in `cli.py` because there are two callers — the CLI
# and the UI's mode-author job — and the sequence below is not a formality.
# Every step of it was added because a real run failed without it: the twin
# because a model mangled a 32x29 float table, the summary because carrying
# finished neighbours blew the output budget, the helper carry because a model
# asked for one function wrote two, the info-key gate because a reward reading
# a key the env never sends pays a constant and passes everything else.
class ModeAuthorError(ModeError):
    """An authoring attempt that produced nothing usable."""


class _RecordingInfo(dict):
    """A dict that remembers which keys were actually read."""

    def __init__(self, data):
        super().__init__(data)
        self.seen: set = set()

    def __getitem__(self, key):
        self.seen.add(key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        self.seen.add(key)
        return super().get(key, default)


def probe_reward_module(path, contract) -> Optional[str]:
    """Run `sculptor.edit`'s own reward probes on a file, or say why not.

    Needed because authoring runs against a twin: `apply_prompt_edit` validated
    THAT, and the grafted module is what trains. Re-probing is what makes the
    graft safe rather than merely convenient.
    """
    import importlib.util
    from pathlib import Path as _Path

    from sculptor.edit import (EditValidationError, _call_compute_reward,
                               _call_compute_reward_batched)

    path = _Path(path)
    try:
        spec = importlib.util.spec_from_file_location(f"_probe_{path.stem}", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    except Exception as e:  # noqa: BLE001 — surfaced as a message, not a crash
        return f"module does not import: {type(e).__name__}: {e}"
    for probe in (_call_compute_reward, _call_compute_reward_batched):
        try:
            probe(mod, contract)
        except EditValidationError as e:
            return str(e)
        except Exception as e:  # noqa: BLE001
            return f"{type(e).__name__}: {e}"
    return None


def probe_info_keys(path, contract, mode_name: str) -> Optional[str]:
    """Reject a mode that reads an `info` key the env never publishes.

    This is the failure the other probes cannot see. The first real authoring
    run reached for ten info keys through a helper doing `info.get(key, 0.0)` —
    every one happened to be real, but had one not been, that term would have
    paid a constant 0.0 for the whole of training while the module imported,
    ran and validated perfectly. A reward whose terms silently evaluate to a
    constant is the exact shape of a gameable reward.

    Recorded at runtime rather than read off the source, so a key reached
    through a helper, a loop or an f-string is caught the same as a literal.
    """
    import importlib.util
    from pathlib import Path as _Path

    from sculptor.edit import _build_dummy_inputs

    path = _Path(path)
    spec = importlib.util.spec_from_file_location(f"_keyprobe_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    declared = set(contract.expected_info_keys or [])
    seen: set = set()
    ident = mode_ident(mode_name)

    s, a, ns, info = _build_dummy_inputs(contract)
    rec = _RecordingInfo(info)
    fn = getattr(mod, MODE_FN_PREFIX + ident, None)
    if fn is not None:
        try:
            fn(s, a, ns, rec)
        except Exception:  # noqa: BLE001 — crashes are the other probes' job
            pass
        seen |= rec.seen

    if bool(getattr(contract, "supports_batched", False)):
        # The batched dispatch runs EVERY mode and masks afterwards, so one
        # call covers this mode whatever the dummy elapsed time says.
        import torch

        schema = dict(contract.state_schema or {})
        n = 2
        state = {k: torch.zeros((n, *sh), dtype=torch.float32)
                 for k, sh in schema.items()}
        action = torch.zeros((n, int(schema.get("actuator_force", (1,))[0])),
                             dtype=torch.float32)
        ischema = getattr(contract, "info_schema", None) or {}
        brec = _RecordingInfo({
            k: torch.zeros((n, *tuple(ischema.get(k, ()))), dtype=torch.float32)
            for k in declared})
        bfn = getattr(mod, MODE_FN_PREFIX + ident + BATCHED_FN_SUFFIX, None)
        if bfn is not None:
            try:
                bfn(state, action, state, brec, torch.zeros(n))
            except Exception:  # noqa: BLE001
                pass
            seen |= brec.seen

    unknown = sorted(k for k in seen if k not in declared)
    if not unknown:
        return None
    return (f"reads info keys this env does not publish: {', '.join(unknown)}. "
            f"Every such read returns the fallback forever, so the term is a "
            f"constant. Available keys: {', '.join(sorted(declared))}")


#: Token ceiling for a mode-authoring call. The `edit.MAX_TOKENS` default of
#: 16000 truncated attempt 1 of EVERY real authoring run — adaptive thinking on
#: "write a single-leg-takeoff reward" is expensive and what is left has to
#: carry the whole module back. Raised here rather than there, because
#: `edit.MAX_TOKENS` has a 240s HTTP timeout calibrated against it for the
#: training-mission path, which is not what needed more room.
AUTHOR_MAX_TOKENS = 32000


def author_mode(*, source: str, graph: ModeGraph, mode: str, contract,
                clip: Optional[Mapping[str, Any]] = None,
                clip_id: str = "", behavior_goal: str = "",
                mode_goal: str = "", kg_store=None,
                mission: str = "",
                max_tokens: int = AUTHOR_MAX_TOKENS,
                on_event=None) -> dict:
    """Author one mode's bodies into `source`, leaving every other mode alone.

    One mode per call on purpose: the scaffold's gating is already correct, so
    the only thing a model can get wrong is the terms of a single mode. That
    keeps the blast radius of a bad edit to one window rather than the whole
    behavior, and lets each mode clear the metric gauntlet separately.

    `mission` is the rendered `task_brief` for the project's world and goal, or
    "" for pure imitation. It is what makes an authored term able to mention
    the course at all.

    Returns `{"source", "prompt", "authored", "pending"}`. Raises
    `ModeAuthorError` with a caller-presentable message on any rejection;
    `sculptor.edit.EditValidationError` propagates unchanged.
    """
    import tempfile
    from pathlib import Path as _Path

    from sculptor.edit import apply_prompt_edit

    try:
        graph.mode(mode)
    except KeyError:
        names = ", ".join(m.name for m in graph.modes)
        raise ModeAuthorError(
            f"no mode {mode!r} in this automaton; have: {names}") from None

    stale = validate_mode_reward_source(source, graph)
    if stale:
        # Authoring into a scaffold that no longer matches the automaton would
        # write terms for a window that has since moved. Regenerate instead.
        raise ModeAuthorError(
            "scaffold no longer matches the automaton: " + "; ".join(stale))

    source_spec = reward_spec_from_source(source)
    intent = source_spec.get("authoring_intent")
    if not isinstance(intent, Mapping):
        raise ModeAuthorError(
            "scaffold predates pinned authoring intent; re-scaffold before "
            "authoring so one reward chain cannot mix behavior goals"
        )
    pinned_goal = str(intent.get("behavior_goal") or "")
    pinned_sha = str(intent.get("sha256") or "")
    expected_sha = mode_authoring_intent_sha256(pinned_goal)
    requested_sha = mode_authoring_intent_sha256(behavior_goal)
    if pinned_sha != expected_sha or requested_sha != pinned_sha:
        raise ModeAuthorError(
            "behavior goal changed since this scaffold was created; "
            "re-scaffold to start a new authoring chain"
        )

    # State the module's OWN windows, not the graph's. They differ whenever the
    # scaffold was fitted to an episode horizon, and the prompt's whole job is
    # to tell the model which slice of the episode its terms are paid over.
    prompt = mode_authoring_prompt(
        graph, mode, behavior_goal=behavior_goal, mode_goal=mode_goal,
        windows=windows_in_source(source) or None, task_brief=mission)

    twin_source = authoring_twin_source(
        graph, clip=clip, behavior_goal=behavior_goal, clip_id=clip_id,
        robot=str(source_spec.get("reference_robot") or ""),
        horizon_s=_horizon_of(source),
        tracking_weight=_tracking_weight_of(source))
    already = [n for n, ok in authored_modes(source).items() if ok]
    if already:
        twin_source = summarize_authored_modes(twin_source, source, already)

    with tempfile.TemporaryDirectory(prefix="rs_mode_author_") as tmp:
        twin = _Path(tmp) / "v0.py"
        twin.write_text(twin_source, encoding="utf-8")
        edited = apply_prompt_edit(
            current_reward_path=twin, user_prompt=prompt, new_iter_id="v1",
            reward_contract=contract, kg_store=kg_store,
            max_tokens=max_tokens, max_prompt_chars=MAX_PROMPT_CHARS,
            on_event=on_event)
        edited_source = _Path(edited).read_text(encoding="utf-8")

    grafted = graft_mode_bodies(source, edited_source, [mode])

    stale = validate_mode_reward_source(grafted, graph)
    if stale:
        raise ModeAuthorError("grafted module invalid: " + "; ".join(stale))

    with tempfile.TemporaryDirectory(prefix="rs_mode_probe_") as tmp:
        probe_path = _Path(tmp) / "probe.py"
        probe_path.write_text(grafted, encoding="utf-8")
        err = probe_reward_module(probe_path, contract)
        if err:
            # The twin cleared the probes; the grafted module is what trains.
            raise ModeAuthorError(
                f"grafted module failed the reward contract probe: {err}")
        err = probe_info_keys(probe_path, contract, mode)
        if err:
            raise ModeAuthorError(err)

    authored = authored_modes(grafted)
    if not authored.get(mode):
        # Accepted by the reward gates but the bodies were not actually
        # filled — a silent no-op, worse than a rejection because the next
        # call would move on to the following mode.
        raise ModeAuthorError(
            f"{mode} still reads as an unauthored stub — the edit was accepted "
            f"but did not fill its bodies. Re-run, or check the prompt reached "
            f"the right function.")
    return {"source": grafted, "prompt": prompt, "authored": authored,
            "pending": [n for n, ok in authored.items() if not ok]}


#: How many modes `author_modes` writes at the same moment.
AUTHOR_MODES_AT_ONCE = 6


def _mode_helpers(source: str, mode: str) -> dict[str, str]:
    """Every module-level name `mode`'s two functions reach, with the
    statement that binds it."""
    spans = _module_bindings(source)
    own = [MODE_FN_PREFIX + mode_ident(mode) + half
           for half in ("", BATCHED_FN_SUFFIX)]
    found: dict[str, str] = {}
    queue = list(own)
    while queue:
        name = queue.pop()
        if name in found or name not in spans:
            continue
        lo, hi = spans[name]
        found[name] = source[lo:hi]
        queue += [n.id for n in ast.walk(ast.parse(found[name]))
                  if isinstance(n, ast.Name)]
    return {n: text for n, text in found.items() if n not in own}


def author_modes(*, source: str, graph: ModeGraph, goals: Mapping[str, str],
                 contract, clip: Mapping[str, Any] | None = None,
                 kg_store=None, on_event=None, **same_for_all) -> dict:
    """Author several modes at the same time and merge them into one module.

    The modes do not need each other: each is paid only inside its own window.
    So every mode in `goals` (`{mode: mode_goal}`) gets its own `author_mode`
    call on the same `source`, and the accepted ones are grafted together in
    mode order. What a call cannot be told is what the others written with it
    pay; authored one after another, each is told what the earlier ones pay.

    Two modes can pick the same name for different helpers. The graft keeps
    the name it already has, so the second mode would silently run on the
    first one's helper. Such a mode is written again, on its own, on the
    merged module, and refused if its names still clash.

    A refused mode does not cost the others. Returns `{"source", "authored",
    "pending", "refused"}`, `refused` being `{mode: reason}`. Raises only when
    no mode was accepted or the merged module fails its checks.
    """
    import contextlib
    import tempfile
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path as _Path

    from sculptor.kg.cases import query_cases
    from sculptor.kg.query import query_semantic
    from sculptor.kg.store import SculptorKG

    order = sorted(goals, key=[m.name for m in graph.modes].index)
    refused: dict[str, str] = {}
    errors: list[Exception] = []

    def say(mode: str, text: str) -> None:
        if on_event is not None:
            on_event({"type": "log_line", "text": f"[{mode}] {text}"})

    def refuse(mode: str, error: Exception) -> None:
        errors.append(error)
        refused[mode] = str(error) or type(error).__name__
        say(mode, f"refused: {refused[mode]}")

    def write(mode: str, base: str, note: str = "") -> str | None:
        try:
            # A graph connection belongs to the thread that opened it.
            with (SculptorKG(kg_store.db_path) if kg_store is not None
                  else contextlib.nullcontext()) as kg:
                done = author_mode(
                    source=base, graph=graph, mode=mode, contract=contract,
                    clip=clip, mode_goal=note + (goals[mode] or mode),
                    kg_store=kg,
                    on_event=lambda ev: say(mode, ev.get("text", "")),
                    **same_for_all)["source"]
        except Exception as e:  # noqa: BLE001 - one mode must not cost the rest
            refuse(mode, e)
            return None
        say(mode, "written")
        return done

    # What the model is shown of the module. It never sees the helpers of
    # modes that are already in it.
    spec = reward_spec_from_source(source)
    shown = set(_module_bindings(authoring_twin_source(
        graph, clip=clip, clip_id=str(spec.get("reference_clip_id") or ""),
        robot=str(spec.get("reference_robot") or ""))))

    def taken(mode: str, done: str, base: str) -> list[str]:
        unseen = set(_module_bindings(base)) - shown
        spans = _module_bindings(merged)
        return sorted(
            name for name, text in _mode_helpers(done, mode).items()
            if name in unseen or (
                name not in shown and name in spans
                and merged[slice(*spans[name])] != text))

    if kg_store is not None:
        # The first question to a graph stores the text vectors it misses. Six
        # threads doing that together lock the database, and a call that
        # cannot read the graph carries on without its papers.
        with contextlib.suppress(Exception):
            query_semantic(order[0], store=kg_store)
            query_cases(order[0], store=kg_store)

    with ThreadPoolExecutor(AUTHOR_MODES_AT_ONCE) as pool:
        written = dict(zip(order, pool.map(lambda m: write(m, source), order)))

    merged = source
    again: dict[str, list[str]] = {}
    for mode, done in written.items():
        if done is None:
            continue
        names = taken(mode, done, source)
        if names:
            again[mode] = names
        else:
            merged = graft_mode_bodies(merged, done, [mode])
    for mode, names in again.items():
        listed = ", ".join(names)
        say(mode, f"the file already has {listed}; writing it again")
        done = write(mode, merged, f"These helper names are taken, use "
                                   f"others: {listed}. ")
        if done is None:
            continue
        names = taken(mode, done, merged)
        if names:
            refuse(mode, ModeAuthorError(
                f"the file already has a helper named {', '.join(names)}"))
        else:
            merged = done

    accepted = [m for m in order if m not in refused]
    if not accepted:
        if len(set(refused.values())) == 1:
            raise errors[0]
        raise ModeAuthorError("no mode was accepted. " + "; ".join(
            f"{m}: {refused[m]}" for m in order))

    stale = validate_mode_reward_source(merged, graph)
    if stale:
        raise ModeAuthorError("merged module invalid: " + "; ".join(stale))
    with tempfile.TemporaryDirectory(prefix="rs_mode_probe_") as tmp:
        probe_path = _Path(tmp) / "probe.py"
        probe_path.write_text(merged, encoding="utf-8")
        err = probe_reward_module(probe_path, contract)
        for mode in accepted:
            err = err or probe_info_keys(probe_path, contract, mode)
    if err:
        raise ModeAuthorError(f"merged module failed its checks: {err}")
    authored = authored_modes(merged)
    missing = [m for m in accepted if not authored.get(m)]
    if missing:
        raise ModeAuthorError(
            f"merged module lost {', '.join(missing)}")
    return {"source": merged, "authored": authored,
            "pending": [n for n, ok in authored.items() if not ok],
            "refused": {m: refused[m] for m in order if m in refused}}


def _canonical_json_sha256(value: Any) -> str:
    """Digest a JSON value exactly as persisted across UI/core processes."""
    try:
        payload = json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ModeError(
            "mode provenance is not canonical JSON: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    return hashlib.sha256(payload).hexdigest()


_TRACKING_BACKBONE_ASSIGNMENTS = frozenset({
    # Schedule and dispatch are execution authority, not authorable reward
    # content. If any of these drift, training no longer executes the admitted
    # ModeExecutionManifest even when every reference target stays unchanged.
    "MODE_WINDOWS_S",
    "MODE_ORDER",
    "_MODE_FNS",
    "_MODE_FNS_BATCHED",
    "JOINT_NAMES",
    "N_JOINTS",
    "N_PHASE",
    "REFERENCE_DURATION_S",
    "REFERENCE_ROOT_FRAME",
    "REFERENCE_TARGET_SAMPLING",
    "JOINT_ERR_WEIGHT",
    "ROOT_ERR_WEIGHT",
    "ORIENTATION_ERR_WEIGHT",
    "TRACKING_W",
    "TARGET_JOINT_POS",
    "TARGET_ROOT_Z",
    "TARGET_GRAVITY",
    "DEFAULT_STEP_DT",
})
_TRACKING_BACKBONE_FUNCTIONS = frozenset({
    "_elapsed_s",
    "_elapsed_s_batched",
    "active_mode",
    "_batch_like",
    "_mode_masks",
    "reference_clock_scalar",
    "_phase_index",
    "reference_clock_batched",
    "reference_target_index_batched",
    "_tracking",
    "_tracking_batched",
    "compute_reward",
    "compute_reward_batched",
})


def _assignment_name(node: ast.AST) -> Optional[str]:
    if isinstance(node, ast.Assign) and len(node.targets) == 1:
        target = node.targets[0]
    elif isinstance(node, ast.AnnAssign):
        target = node.target
    else:
        return None
    return target.id if isinstance(target, ast.Name) else None


def _literal_array_payload(
    node: ast.AST,
    *,
    n_phase: int,
    n_joints: int,
    kind: str,
) -> Any:
    """Read an emitted numpy literal without importing the reward module."""
    current = node
    while (
        isinstance(current, ast.Call)
        and isinstance(current.func, ast.Attribute)
        and current.func.attr == "reshape"
    ):
        current = current.func.value
    if isinstance(current, ast.Constant) and current.value is None:
        return None
    if (
        isinstance(current, ast.Call)
        and isinstance(current.func, ast.Attribute)
        and current.func.attr in {"asarray", "array"}
        and current.args
    ):
        try:
            return ast.literal_eval(current.args[0])
        except (TypeError, ValueError) as exc:
            raise ModeError(
                "tracking target table is not immutable literal data"
            ) from exc
    if (
        isinstance(current, ast.Call)
        and isinstance(current.func, ast.Attribute)
        and current.func.attr == "zeros"
    ):
        if kind == "joint_pos":
            return [[0.0] * n_joints for _ in range(n_phase)]
        if kind == "root_z":
            return [0.0] * n_phase
    if (
        isinstance(current, ast.Call)
        and isinstance(current.func, ast.Attribute)
        and current.func.attr == "tile"
        and kind == "gravity"
    ):
        return [[0.0, 0.0, -1.0] for _ in range(n_phase)]
    raise ModeError("tracking target table is not a supported immutable literal")


def mode_tracking_backbone_contract_from_source(
    source: str,
) -> Optional[dict[str, Any]]:
    """Re-derive the complete immutable tracking authority from source.

    Mode bodies are deliberately excluded so researchers can author them.
    Every target table, kernel scalar, schedule/mask/dispatch function, and
    scalar or batched compute entry point is included. A promoted reward
    therefore cannot alter its motion prior *or bypass when/how it executes*
    while retaining the old clip/mode binding. Only ``_mode_*`` authoring
    bodies and their tightly scoped helpers remain outside this authority.
    """
    from sculptor.reference_clock import (
        reference_clock_from_reward_source,
        reference_target_sha256,
    )
    from sculptor.refs.track import REFERENCE_TARGET_SAMPLING

    clock = reference_clock_from_reward_source(source)
    if clock is None:
        return None
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise ModeError("tracking reward source is not valid Python") from exc
    assignments: dict[str, ast.AST] = {}
    frozen_nodes: list[ast.AST] = []
    seen_functions: set[str] = set()
    for node in tree.body:
        name = _assignment_name(node)
        if name in _TRACKING_BACKBONE_ASSIGNMENTS:
            value = node.value if isinstance(node, (ast.Assign, ast.AnnAssign)) else None
            assert value is not None
            assignments[name] = value
            frozen_nodes.append(node)
        elif (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name in _TRACKING_BACKBONE_FUNCTIONS
        ):
            seen_functions.add(node.name)
            frozen_nodes.append(node)
    missing_assignments = sorted(
        _TRACKING_BACKBONE_ASSIGNMENTS - set(assignments)
    )
    missing_functions = sorted(
        _TRACKING_BACKBONE_FUNCTIONS - seen_functions
    )
    if missing_assignments or missing_functions:
        raise ModeError(
            "tracking backbone is incomplete: "
            f"missing assignments={missing_assignments}, "
            f"missing functions={missing_functions}"
        )
    try:
        joint_names = ast.literal_eval(assignments["JOINT_NAMES"])
        n_joints = int(ast.literal_eval(assignments["N_JOINTS"]))
        n_phase = int(ast.literal_eval(assignments["N_PHASE"]))
        duration_s = float(ast.literal_eval(assignments["REFERENCE_DURATION_S"]))
        root_frame = str(ast.literal_eval(assignments["REFERENCE_ROOT_FRAME"]))
        target_sampling = str(ast.literal_eval(
            assignments["REFERENCE_TARGET_SAMPLING"]
        ))
        kernel = {
            key: float(ast.literal_eval(assignments[key]))
            for key in (
                "JOINT_ERR_WEIGHT",
                "ROOT_ERR_WEIGHT",
                "ORIENTATION_ERR_WEIGHT",
                "TRACKING_W",
            )
        }
        target_joint_pos = _literal_array_payload(
            assignments["TARGET_JOINT_POS"],
            n_phase=n_phase,
            n_joints=n_joints,
            kind="joint_pos",
        )
        target_root_z = _literal_array_payload(
            assignments["TARGET_ROOT_Z"],
            n_phase=n_phase,
            n_joints=n_joints,
            kind="root_z",
        )
        target_gravity = _literal_array_payload(
            assignments["TARGET_GRAVITY"],
            n_phase=n_phase,
            n_joints=n_joints,
            kind="gravity",
        )
    except (TypeError, ValueError) as exc:
        raise ModeError(
            "tracking backbone constants are not immutable literal data"
        ) from exc
    if (
        not isinstance(joint_names, list)
        or len(joint_names) != n_joints
        or not all(isinstance(name, str) and name for name in joint_names)
        or n_phase != clock["n_phase_targets"]
        or not math.isclose(duration_s, clock["phase_duration_s"], abs_tol=1e-12)
        or root_frame not in {"absolute", "origin_relative"}
        or target_sampling != REFERENCE_TARGET_SAMPLING
    ):
        raise ModeError(
            "tracking backbone dimensions/duration/sampling disagree with "
            "reference clock"
        )
    target_payload = {
        "joint_names": joint_names,
        "joint_pos": target_joint_pos,
        "root_z": target_root_z,
        "root_frame": root_frame,
        "gravity": target_gravity,
    }
    target_sha = reference_target_sha256(target_payload)
    if target_sha != clock["reference_target_sha256"]:
        raise ModeError(
            "tracking TARGET_* tables disagree with reference clock target hash"
        )
    frozen_module = ast.Module(body=frozen_nodes, type_ignores=[])
    frozen_ast_sha = hashlib.sha256(
        ast.dump(
            frozen_module,
            annotate_fields=True,
            include_attributes=False,
        ).encode("utf-8")
    ).hexdigest()
    return {
        "schema": 3,
        "target_sampling": target_sampling,
        "reference_clock": clock,
        "target_sha256": target_sha,
        "kernel": kernel,
        "frozen_ast_sha256": frozen_ast_sha,
    }


def mode_execution_manifest_digest(value: Mapping[str, Any]) -> str:
    """Strict digest of the authoritative schedule stored in REWARD_SPEC."""
    manifest = ModeExecutionManifest.from_dict(value)
    # Digest the normalized form, not an input mapping with extra fields or a
    # different numeric spelling.  This makes every process attest one object.
    return _canonical_json_sha256(manifest.to_dict())


def build_mode_reward_binding(
    *,
    clip_id: str,
    robot: str,
    clip_sha256: str,
    graph_sha256: str,
    context_refs: Mapping[str, str],
    execution_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Build the non-circular, content-addressed phase-reward reuse key.

    This function is deliberately data-only.  Routes resolve the current clip
    and selection bytes; the core launch path resolves them independently and
    compares the same normalized object before it may reuse a promoted reward.
    """
    manifest = ModeExecutionManifest.from_dict(execution_manifest)
    if manifest.graph_sha256 != graph_sha256:
        raise ModeError(
            "mode binding graph does not match its execution manifest: "
            f"{graph_sha256} != {manifest.graph_sha256}"
        )
    if not clip_id or not robot:
        raise ModeError("mode binding requires non-empty clip_id and robot")
    if len(clip_sha256) != 64:
        raise ModeError("mode binding requires the exact reference SHA-256")

    normalized_refs: dict[str, str] = {}
    unknown = sorted(set(context_refs) - set(MODE_BINDING_CONTEXT_REFS))
    if unknown:
        raise ModeError(f"mode binding contains unknown context refs: {unknown}")
    for kind in MODE_BINDING_CONTEXT_REFS:
        digest = context_refs.get(kind)
        if digest is None:
            continue
        if not isinstance(digest, str) or len(digest) != 64:
            raise ModeError(
                f"mode binding context ref {kind!r} is not a SHA-256"
            )
        normalized_refs[kind] = digest

    return {
        "schema": 1,
        "clip_id": clip_id,
        "robot": robot,
        "clip_sha256": clip_sha256,
        "graph_sha256": graph_sha256,
        "context_refs": normalized_refs,
        "execution_manifest_digest": mode_execution_manifest_digest(
            execution_manifest
        ),
    }


def mode_reward_binding_errors(
    spec: Mapping[str, Any],
    *,
    clip_id: str,
    robot: str,
    clip_sha256: str,
    context_refs: Mapping[str, str],
    graph_sha256: Optional[str] = None,
    graph: Optional[ModeGraph] = None,
    reward_source: Optional[str] = None,
) -> list[str]:
    """Explain why a promoted phase reward is not reusable for this run."""
    if spec.get("tracking_enabled"):
        if reward_source is None:
            return [
                "active reward source is required to verify the frozen "
                "tracking backbone"
            ]
        try:
            observed_backbone = mode_tracking_backbone_contract_from_source(
                reward_source
            )
        except (ModeError, ValueError) as exc:
            return [f"active tracking backbone is invalid: {exc}"]
        stored_backbone = spec.get("tracking_backbone")
        if not isinstance(stored_backbone, Mapping):
            return ["REWARD_SPEC.tracking_backbone is missing"]
        if dict(stored_backbone) != observed_backbone:
            return [
                "active reward targets/schedule/dispatch/compute runtime "
                "differs from the frozen tracking backbone"
            ]
    binding = spec.get("mode_binding")
    manifest = spec.get("mode_execution_manifest")
    if not isinstance(binding, Mapping):
        return ["REWARD_SPEC.mode_binding is missing"]
    if not isinstance(manifest, Mapping):
        return ["REWARD_SPEC.mode_execution_manifest is missing"]
    if graph is not None:
        independently_derived_graph_sha256 = mode_graph_sha256(graph)
        if (
            graph_sha256 is not None
            and graph_sha256 != independently_derived_graph_sha256
        ):
            return [
                "independently derived mode graph disagrees with the supplied "
                f"graph_sha256: {independently_derived_graph_sha256} != "
                f"{graph_sha256}"
            ]
        try:
            parsed_manifest = ModeExecutionManifest.from_dict(manifest)
        except ModeError as exc:
            return [str(exc)]
        manifest_errors = validate_mode_execution_manifest(
            parsed_manifest, graph
        )
        if manifest_errors:
            return [
                "execution manifest is stale relative to the independently "
                f"derived clip graph: {error}"
                for error in manifest_errors
            ]
        claimed_graph = independently_derived_graph_sha256
    else:
        claimed_graph = graph_sha256 or binding.get("graph_sha256")
    if not isinstance(claimed_graph, str) or len(claimed_graph) != 64:
        return ["mode binding graph_sha256 is missing or invalid"]
    try:
        expected = build_mode_reward_binding(
            clip_id=clip_id,
            robot=robot,
            clip_sha256=clip_sha256,
            graph_sha256=claimed_graph,
            context_refs=context_refs,
            execution_manifest=manifest,
        )
    except ModeError as exc:
        return [str(exc)]
    actual = dict(binding)
    if actual == expected:
        return []

    errors: list[str] = []
    for key in (
        "schema",
        "clip_id",
        "robot",
        "clip_sha256",
        "graph_sha256",
        "context_refs",
        "execution_manifest_digest",
    ):
        if actual.get(key) != expected.get(key):
            errors.append(
                f"mode binding {key} is stale: expected "
                f"{expected.get(key)!r}, got {actual.get(key)!r}"
            )
    return errors or ["mode binding contains unsupported fields"]


def reward_spec_from_source(source: str) -> dict:
    """`REWARD_SPEC` read out of a reward module without importing it.

    Read rather than imported because a per-mode module builds its numpy
    target tables at import time, and every caller here only wants a couple of
    scalars out of the header.

    Regex is not an option: the scaffold writes the dict across many lines with
    double-quoted keys, and `_rewrite_reward_spec` — which every promotion runs
    — replaces it with a single-line `repr`, so the same key appears as
    `"reference_clip_id":` before promotion and `'reference_clip_id':` after.
    Matching one shape silently returned nothing for the other.
    """
    import ast

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return {}
    for node in tree.body:
        named = (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "REWARD_SPEC"
                    for t in node.targets)
        ) or (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "REWARD_SPEC"
        )
        if not named or node.value is None:
            continue
        try:
            spec = ast.literal_eval(node.value)
        except (ValueError, SyntaxError):
            return {}
        return spec if isinstance(spec, dict) else {}
    return {}


def _rewrite_reward_spec(source: str, updates: Mapping[str, Any]) -> str:
    """Return `source` with `REWARD_SPEC`'s keys updated in the literal.

    Rewritten in place rather than mutated at import: readers of a reward
    module (`reward_store._extract_reward_spec`, the version list, the diff
    view) `ast.literal_eval` the dict literal and never execute the module, so
    a `REWARD_SPEC[...] = ...` line appended at the bottom would be invisible
    to every one of them.
    """
    import ast

    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    for node in tree.body:
        target = None
        if isinstance(node, ast.Assign):
            target = next((t for t in node.targets
                           if isinstance(t, ast.Name) and t.id == "REWARD_SPEC"),
                          None)
        elif (isinstance(node, ast.AnnAssign)
                and isinstance(node.target, ast.Name)
                and node.target.id == "REWARD_SPEC"):
            target = node.target
        if target is None or node.value is None:
            continue
        spec = ast.literal_eval(node.value)
        if not isinstance(spec, dict):
            raise ModeAuthorError("REWARD_SPEC is not a dict literal")
        spec.update(updates)
        start, end = offsets[node.lineno - 1], offsets[node.end_lineno]
        # `repr` of a dict of literals stays literal-evaluable, which is the
        # only property the readers need.
        return (source[:start] + f"REWARD_SPEC: dict = {spec!r}\n"
                + source[end:])
    raise ModeAuthorError("no module-level REWARD_SPEC assignment to update")


def promote_mode_reward(path, *, contract=None, allow_unauthored: bool = False,
                        author: str = "sculptor") -> dict:
    """Copy a mode-reward module into the project's reward version chain.

    Without this the feature does nothing. Authoring writes
    `rewards/mode_reward_v<n>.py`, but only `v<n>.py` is a version: it is what
    `reward_store.list_versions` matches, what the Rewards tab lists, and
    `rewards/current.py` — the module every adapter actually imports — points
    at one. Author a per-mode reward and press Run without this step and the
    run trains whatever `current.py` pointed at before, silently.

    Refuses a module with unauthored stubs unless `allow_unauthored`. A stub
    pays nothing, so promoting a half-authored module trains a reward that is
    blank across part of the episode — the same silent-underpay failure the
    `UNAUTHORED STUB` marker exists to make loud. Scaffolds are legitimately
    trainable on their tracking backbone alone, which is why this is a flag
    rather than a hard refusal.
    """
    import hashlib
    import re as _re
    from pathlib import Path as _Path

    from sculptor.edit import _write_current_reexport

    path = _Path(path)
    rewards_dir = path.parent
    source = path.read_text(encoding="utf-8")

    authored = authored_modes(source)
    unauthored = [n for n, ok in authored.items() if not ok]
    if unauthored and not allow_unauthored:
        raise ModeAuthorError(
            f"{path.name} has {len(unauthored)} unauthored stub(s): "
            f"{', '.join(unauthored)}. Each pays nothing, so promoting this "
            f"trains a reward that is blank for that part of the episode. "
            f"Author them, or pass allow_unauthored to train the tracking "
            f"backbone alone.")

    if contract is not None:
        err = probe_reward_module(path, contract)
        if err:
            raise ModeAuthorError(f"{path.name} fails the reward contract: {err}")

    versions = sorted(
        int(m.group(1))
        for p in rewards_dir.iterdir()
        for m in [_re.fullmatch(r"v(\d+)\.py", p.name)] if m)
    n = (versions[-1] + 1) if versions else 0
    parent_hash = ""
    if versions:
        parent_hash = hashlib.sha256(
            (rewards_dir / f"v{versions[-1]}.py").read_text(encoding="utf-8")
            .encode("utf-8")).hexdigest()[:16]

    # Which mode-reward file this version came from, and its exact bytes.
    # Promotion rewrites REWARD_SPEC, so the copy never digests equal to its
    # source and "is the promoted version still this file?" cannot be answered
    # by comparing them. Without an answer the UI could only assume, and it
    # assumed "yes" — so after re-authoring, the button that promotes was
    # disabled behind a reward two versions stale, with no way to advance it.
    source_sha256 = hashlib.sha256(source.encode("utf-8")).hexdigest()
    promoted = _rewrite_reward_spec(source, {
        "version": f"v{n}", "parent_hash": parent_hash, "author": author,
        "source_filename": path.name, "source_sha256": source_sha256})
    dest = rewards_dir / f"v{n}.py"
    dest.write_text(promoted, encoding="utf-8")
    _write_current_reexport(rewards_dir, dest)
    return {"version": n, "path": str(dest), "filename": dest.name,
            "unauthored": unauthored, "parent_hash": parent_hash,
            "source_filename": path.name, "source_sha256": source_sha256}
