"""tests/test_refs_compose.py — composing novel motions from solved clips.

`sculptor.refs.compose` is the module that lifts the library from
"retrieve one clip" to "build a motion nobody recorded out of spans that were
each solved separately". Its failure modes are quiet ones — a teleporting
root, silently swapped limbs, velocities inherited from the wrong source —
so these tests pin the continuity guarantees rather than just the happy path.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

from sculptor.reference import validate_clip
from sculptor.refs.compose import (
    ComposeError,
    ComposeGateError,
    MAX_COMPOSE_OUTPUT_FRAMES,
    MAX_COMPOSE_SEGMENTS,
    _quat_yaw,
    compose_reference,
    seam_report,
)

FPS = 60.0
J = 4
JOINTS = [f"joint_{i}" for i in range(J)]
# `_rename_directory_noreplace` refuses to run on other POSIX systems (macOS).
needs_noreplace_rename = pytest.mark.skipif(
    os.name == "posix" and not sys.platform.startswith("linux"),
    reason="atomic no-replace directory publication needs Linux or Windows",
)


def _clip(
    n: int = 120,
    *,
    fps: float = FPS,
    z0: float = 0.70,
    joint_offset: float = 0.0,
    yaw: float = 0.0,
    xy0: tuple[float, float] = (0.0, 0.0),
    names: list[str] | None = None,
) -> dict:
    """A valid, smooth synthetic clip: gentle sinusoidal joints, steady
    forward travel, constant heading."""
    t = np.arange(n, dtype=np.float64) / fps
    z = z0 + 0.02 * np.sin(2 * np.pi * 0.5 * t)
    jp = (joint_offset
          + 0.10 * np.sin(2 * np.pi * 0.5 * t)[:, None]
          + 0.01 * np.arange(J)[None, :])
    xy = np.stack([xy0[0] + 0.5 * t * np.cos(yaw),
                   xy0[1] + 0.5 * t * np.sin(yaw)], axis=1)
    quat = np.tile(
        np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]), (n, 1))
    return {
        "fps": fps,
        "joint_names": list(names or JOINTS),
        "root_pos_z": z,
        "root_vel_z": np.gradient(z, 1.0 / fps),
        "root_pos_xy": xy,
        "root_quat_wxyz": quat,
        "joint_pos": jp,
        "joint_vel": np.gradient(jp, 1.0 / fps, axis=0),
        "contact_left_foot": (np.sin(2 * np.pi * t) > 0).astype(np.float64),
        "contact_right_foot": (np.sin(2 * np.pi * t) <= 0).astype(np.float64),
        "root_frame": "absolute",
        "meta": {"clip_id": "synthetic"},
    }


# ── core composition ────────────────────────────────────────────────────
def test_composes_two_clips_into_a_valid_clip():
    out = compose_reference([
        {"clip": _clip(), "label": "a", "source_id": "clip_a"},
        {"clip": _clip(joint_offset=0.05), "label": "b", "source_id": "clip_b"},
    ])
    assert validate_clip(out) == []
    comp = out["meta"]["composition"]
    assert [s["label"] for s in comp["segments"]] == ["a", "b"]
    assert [s["source_id"] for s in comp["segments"]] == ["clip_a", "clip_b"]
    # Blend consumes frames from both sides, so the result is shorter than
    # the naive concatenation.
    assert out["root_pos_z"].shape[0] == 240 - comp["blend_frames"]
    # A composite is a candidate, never a certified motion.
    assert comp["certified"] is False


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"target_fps": 241.0}, "target_fps"),
        ({"target_fps": float("inf")}, "target_fps"),
        ({"blend_s": 10.1}, "blend_s"),
        ({"blend_s": float("nan")}, "blend_s"),
    ],
)
def test_composition_rejects_unbounded_numeric_controls(kwargs, message):
    with pytest.raises(ComposeError, match=message):
        compose_reference(
            [{"clip": _clip()}, {"clip": _clip()}],
            **kwargs,
        )


def test_composition_caps_materialized_output_before_resampling():
    n = MAX_COMPOSE_OUTPUT_FRAMES // 2 + 1
    with pytest.raises(ComposeError, match="bounded.*frame limit"):
        compose_reference([
            {"clip": _clip(n=n, fps=240.0)},
            {"clip": _clip(n=n, fps=240.0)},
        ], target_fps=240.0)


@pytest.mark.parametrize("bound", [float("nan"), float("inf"), "not-a-number"])
def test_composition_rejects_nonfinite_trim_bounds_contextually(bound):
    with pytest.raises(
        ComposeError,
        match=r"segment 0 \('clip_a'\) trim bounds must be finite numbers",
    ):
        compose_reference([
            {
                "clip": _clip(),
                "source_id": "clip_a",
                "t_start_s": bound,
                "t_end_s": 1.0,
            },
            {"clip": _clip(), "source_id": "clip_b"},
        ])


def test_composition_preserves_a_shared_root_frame_contract():
    first = _clip()
    second = _clip(joint_offset=0.05)
    first["root_frame"] = "origin_relative"
    second["root_frame"] = "origin_relative"

    out = compose_reference([
        {"clip": first, "label": "prepare"},
        {"clip": second, "label": "hop"},
    ])

    assert out["root_frame"] == "origin_relative"
    assert validate_clip(out) == []


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("origin_relative", None),
        ("origin_relative", "absolute"),
    ],
)
def test_composition_refuses_mixed_root_frame_contracts(left, right):
    first = _clip()
    second = _clip(joint_offset=0.05)
    first["root_frame"] = left
    if right is not None:
        second["root_frame"] = right
    else:
        second.pop("root_frame")

    with pytest.raises(ComposeError, match="incompatible root_frame"):
        compose_reference([{"clip": first}, {"clip": second}])


def test_composition_refuses_when_every_root_frame_contract_is_missing():
    first = _clip()
    second = _clip(joint_offset=0.05)
    first.pop("root_frame")
    second.pop("root_frame")

    with pytest.raises(ComposeError, match="incompatible root_frame"):
        compose_reference([{"clip": first}, {"clip": second}])


def test_requires_at_least_two_segments():
    with pytest.raises(ComposeError, match=">= 2 segments"):
        compose_reference([{"clip": _clip()}])


def test_segment_cap_fails_before_any_source_array_is_loaded():
    unreadable = object()
    consumed = 0

    def unbounded_segments():
        nonlocal consumed
        while True:
            consumed += 1
            yield {"clip": unreadable}

    with pytest.raises(ComposeError, match=f"at most {MAX_COMPOSE_SEGMENTS}"):
        compose_reference(unbounded_segments())
    assert consumed == MAX_COMPOSE_SEGMENTS + 1


def test_rejects_invalid_source_clip():
    bad = _clip()
    bad["root_pos_z"] = bad["root_pos_z"] * -1.0  # violates strictly-positive
    with pytest.raises(ComposeError, match="source clip is invalid"):
        compose_reference([{"clip": bad}, {"clip": _clip()}])


def test_invalid_crop_is_a_contextual_compose_error():
    """A bad user-authored span is a composition error, not a raw helper
    exception.  The message must identify the phase, parent, requested range,
    and valid duration so the researcher can correct the right row.

    An end beyond the clip also locks the negative path that the former
    directional `needs crop` check silently treated as the whole clip.
    """
    with pytest.raises(
        ComposeError,
        match=(
            r"segment 0 \('clip_a'\) cannot crop requested span "
            r"\[0, 2\.5\] s from source duration 2 s: span"
        ),
    ) as caught:
        compose_reference([
            {
                "clip": _clip(),
                "source_id": "clip_a",
                "t_start_s": 0.0,
                "t_end_s": 2.5,
            },
            {"clip": _clip(), "source_id": "clip_b"},
        ])

    assert type(caught.value.__cause__) is ValueError


# ── continuity: the guarantees that make a composite trackable ──────────
def test_se2_alignment_removes_the_root_teleport():
    """Segment 2 starts 10 m away and 90 deg off. Without SE(2) alignment the
    root jumps at the seam; with it, position and heading stay continuous."""
    out = compose_reference([
        {"clip": _clip(yaw=0.0, xy0=(0.0, 0.0))},
        {"clip": _clip(yaw=np.pi / 2, xy0=(10.0, -4.0))},
    ], blend_s=0.0)
    xy = out["root_pos_xy"]
    step = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    # No frame-to-frame jump anywhere near the 10 m raw offset.
    assert step.max() < 0.1, f"root teleported {step.max():.3f} m at a seam"
    yaw = np.unwrap(_quat_yaw(out["root_quat_wxyz"]))
    assert np.abs(np.diff(yaw)).max() < 0.1


def test_velocities_are_recomputed_from_composed_positions():
    """Inherited velocities are wrong after blending/resampling. The output's
    joint_vel must be the finite difference of its OWN joint_pos."""
    out = compose_reference([
        {"clip": _clip()}, {"clip": _clip(joint_offset=0.05)},
    ])
    expected = np.gradient(out["joint_pos"], 1.0 / float(out["fps"]), axis=0)
    assert np.allclose(out["joint_vel"], expected)
    expected_z = np.gradient(out["root_pos_z"], 1.0 / float(out["fps"]))
    assert np.allclose(out["root_vel_z"], expected_z)


def test_blend_does_not_inject_a_velocity_spike():
    """The smoothstep window exists so the blend is C1. A linear ramp would
    step the velocity at both ends of the window; assert we do not."""
    out = compose_reference([
        {"clip": _clip()}, {"clip": _clip(joint_offset=0.6)},
    ], blend_s=0.5)
    jv = np.abs(out["joint_vel"])
    # No isolated frame carries a wildly larger velocity than its neighbours.
    assert jv.max() < 12.0, f"velocity spike {jv.max():.2f} rad/s at the blend"


def test_contacts_are_never_averaged():
    """A 0.5 foot contact is not a physical state."""
    out = compose_reference([{"clip": _clip()}, {"clip": _clip()}])
    for key in ("contact_left_foot", "contact_right_foot"):
        assert set(np.unique(out[key])) <= {0.0, 1.0}


# ── joint-set handling ──────────────────────────────────────────────────
def test_reorders_joints_by_name():
    """Same joint SET, different ORDER. Composing positionally would swap
    limbs — a corruption that still validates cleanly."""
    shuffled = list(reversed(JOINTS))
    b = _clip(names=shuffled)
    b["joint_pos"] = b["joint_pos"][:, ::-1].copy()
    b["joint_vel"] = b["joint_vel"][:, ::-1].copy()
    out = compose_reference([{"clip": _clip()}, {"clip": b}], blend_s=0.0)
    assert out["joint_names"] == JOINTS
    # Segment 1's per-joint offsets now match segment 0's ordering, so the
    # seam is smooth rather than a limb-swap discontinuity.
    seam = out["meta"]["composition"]["seam_frames"][0]
    jump = np.abs(out["joint_pos"][seam] - out["joint_pos"][seam - 1]).max()
    assert jump < 0.05, f"limb swap at seam: {jump:.3f} rad"


def test_mismatched_joint_sets_are_rejected_loudly():
    other = _clip(names=["a", "b", "c", "d"])
    with pytest.raises(ComposeError, match="joint set does not match"):
        compose_reference([{"clip": _clip()}, {"clip": other}])


# ── resampling ──────────────────────────────────────────────────────────
def test_harmonizes_mixed_frame_rates():
    """Real library clips are a mix of 60 and 120 fps."""
    out = compose_reference([
        {"clip": _clip(n=120, fps=60.0)},
        {"clip": _clip(n=240, fps=120.0)},
    ])
    assert float(out["fps"]) == 120.0
    assert validate_clip(out) == []
    # Both segments contribute ~2 s at the common rate.
    assert out["root_pos_z"].shape[0] == pytest.approx(480, abs=40)


def test_explicit_target_fps_is_honored():
    out = compose_reference(
        [{"clip": _clip()}, {"clip": _clip()}], target_fps=30.0)
    assert float(out["fps"]) == 30.0
    assert validate_clip(out) == []


# ── strict QC: refuse composites that would waste a Tier-D run ──────────
def test_rejects_a_seam_that_does_not_meet():
    """Spans whose boundary poses are far apart cannot be blended into a
    plausible motion; failing here is far cheaper than failing in physics."""
    with pytest.raises(ComposeGateError, match="seam discontinuity"):
        compose_reference([
            {"clip": _clip(joint_offset=0.0)},
            {"clip": _clip(joint_offset=5.0)},
        ], blend_s=0.0, max_seam_joint_jump_rad=0.35)


def test_strict_false_returns_the_composite_with_its_measurements():
    """Non-strict still MEASURES the damage — it just does not refuse."""
    out = compose_reference([
        {"clip": _clip(joint_offset=0.0)},
        {"clip": _clip(joint_offset=5.0)},
    ], blend_s=0.0, strict=False)
    worst = max(s["max_joint_jump_rad"]
                for s in out["meta"]["composition"]["seam_report"]["seams"])
    assert worst > 0.35


def test_rejects_excessive_joint_velocity():
    with pytest.raises(ComposeGateError, match="peak joint velocity"):
        compose_reference([
            {"clip": _clip()}, {"clip": _clip(joint_offset=1.0)},
        ], blend_s=0.05, max_seam_joint_jump_rad=99.0,
            max_joint_vel_rad_s=1.0)


# ── provenance ──────────────────────────────────────────────────────────
def test_provenance_traces_every_frame_to_real_source_data():
    out = compose_reference([
        {"clip": _clip(), "t_start_s": 0.5, "t_end_s": 1.5,
         "label": "approach", "source_id": "clip_a"},
        {"clip": _clip(), "t_start_s": 0.2, "t_end_s": 1.2,
         "label": "strike", "source_id": "clip_b"},
    ])
    segments = out["meta"]["composition"]["segments"]
    assert segments[0]["source_span_s"] == [0.5, 1.5]
    assert segments[1]["source_span_s"] == [0.2, 1.2]
    assert segments[0]["source_frames"] == [30, 90]
    for seg in segments:
        assert "se2" in seg and "d_yaw_rad" in seg["se2"]
    # The honesty note must survive into the artifact.
    assert "UNVERIFIED" in out["meta"]["composition"]["note"]


def test_seam_report_measures_rather_than_asserts():
    out = compose_reference([{"clip": _clip()}, {"clip": _clip()}])
    report = seam_report(out, out["meta"]["composition"]["seam_frames"])
    assert report["peak_joint_vel_rad_s"] is not None
    assert report["duration_s"] > 0
    assert len(report["seams"]) == 1


# ── library registration ────────────────────────────────────────────────
def _register_source(root, robot, clip_id, clip, *, license_="cc-by-4.0",
                     attribution="Dataset A"):
    from sculptor.reference import save_clip
    from sculptor.refs import library

    d = library.clip_dir(robot, clip_id, root=root)
    clip_path = save_clip(d / library.CLIP_FILENAME, clip)
    prov = library.make_provenance(
        clip_id=clip_id, robot=robot,
        source={"kind": "test"}, license=license_, attribution=attribution,
        content_sha256_=library.content_sha256(clip_path.read_bytes()))
    library.write_provenance(robot, clip_id, prov, root=root)


def test_registration_segment_cap_precedes_library_array_loading(
    tmp_path, monkeypatch,
):
    import sculptor.reference as reference

    from sculptor.refs.compose import compose_and_register

    loaded = False

    def should_not_load(*args, **kwargs):
        nonlocal loaded
        loaded = True
        raise AssertionError("source arrays must not load")

    monkeypatch.setattr(reference, "load_clip", should_not_load)
    with pytest.raises(ComposeError, match=f"at most {MAX_COMPOSE_SEGMENTS}"):
        compose_and_register(
            "g1",
            [{"clip_id": "source"} for _ in range(MAX_COMPOSE_SEGMENTS + 1)],
            clip_id="too-many--g1",
            root=tmp_path,
        )
    assert loaded is False


def test_registration_refuses_all_missing_root_frame_authority(tmp_path):
    from sculptor.refs.compose import compose_and_register

    first = _clip()
    second = _clip(joint_offset=0.05)
    first.pop("root_frame")
    second.pop("root_frame")
    _register_source(tmp_path, "g1", "missing_a", first)
    _register_source(tmp_path, "g1", "missing_b", second)

    with pytest.raises(ComposeError, match="incompatible root_frame"):
        compose_and_register(
            "g1",
            [{"clip_id": "missing_a"}, {"clip_id": "missing_b"}],
            clip_id="missing-root--g1",
            root=tmp_path,
        )


def test_compose_and_register_records_every_parent(tmp_path):
    from sculptor.reference import load_clip
    from sculptor.refs import library
    from sculptor.refs.compose import compose_and_register

    _register_source(tmp_path, "g1", "src_a", _clip())
    _register_source(tmp_path, "g1", "src_b", _clip(joint_offset=0.05))

    lc = compose_and_register(
        "g1",
        [{"clip_id": "src_a", "label": "approach"},
         {"clip_id": "src_b", "label": "strike"}],
        clip_id="novel--g1", text="a novel motion", labels=["novel"],
        root=tmp_path)

    prov = lc.provenance
    # A composite is kinematics-only until refs.track certifies it.
    assert prov["tier"] == "K"
    assert prov["source"]["kind"] == "compose"
    assert prov["source"]["parent_clip_ids"] == ["src_a", "src_b"]
    assert prov["source"]["parent_artifacts"] == [
        {
            "robot": "g1",
            "clip_id": source_id,
            "content_sha256": library.read_provenance(
                "g1", source_id, root=tmp_path)["content_sha256"],
        }
        for source_id in ("src_a", "src_b")
    ]
    assert prov["content_sha256"] == library.content_sha256(
        lc.clip_path.read_bytes())
    assert "composed" in prov["labels"]
    assert prov["qc"]["n_sources"] == 2
    # The saved clip round-trips with its composition provenance intact.
    rt = load_clip(lc.clip_path)
    assert validate_clip(rt) == []
    assert [s["label"] for s in rt["meta"]["composition"]["segments"]] == [
        "approach", "strike"]


def test_registered_composite_binds_ordered_root_frame_authority(tmp_path):
    from sculptor.reference import save_clip
    from sculptor.refs import library
    from sculptor.refs.compose import compose_and_register

    first = _clip()
    second = _clip(joint_offset=0.05)
    first["root_frame"] = "origin_relative"
    second["root_frame"] = "origin_relative"
    _register_source(tmp_path, "g1", "src_a", first)
    _register_source(tmp_path, "g1", "src_b", second)

    composed = compose_and_register(
        "g1",
        [{"clip_id": "src_a"}, {"clip_id": "src_b"}],
        clip_id="root-authority--g1",
        root=tmp_path,
    )
    receipt = composed.provenance["source"]["root_frame_inheritance"]
    assert receipt["schema"] == library.ROOT_FRAME_INHERITANCE_SCHEMA
    assert receipt["method"] == library.ROOT_FRAME_INHERITANCE_METHOD
    assert receipt["asserted_root_frame"] == "origin_relative"
    assert [parent["clip_id"] for parent in receipt["parents"]] == [
        "src_a", "src_b"
    ]
    assert all(
        len(parent["root_frame_evidence_sha256"]) == 64
        and parent["root_frame"] == "origin_relative"
        for parent in receipt["parents"]
    )
    observed, issues = library.root_frame_inheritance_from_provenance(
        composed.provenance,
        root=tmp_path,
        expected_root_frame="origin_relative",
    )
    assert issues == []
    assert observed == receipt

    # Parent bytes are authority, not the cached JSON receipt.
    source_path = (
        library.clip_dir("g1", "src_b", root=tmp_path)
        / library.CLIP_FILENAME
    )
    changed = _clip(joint_offset=0.10)
    changed["root_frame"] = "origin_relative"
    save_clip(source_path, changed)
    observed, issues = library.root_frame_inheritance_from_provenance(
        composed.provenance,
        root=tmp_path,
        expected_root_frame="origin_relative",
    )
    assert observed is None
    assert any("content hash differs" in issue for issue in issues)


def test_registration_reverifies_ordered_root_authority_before_save(
    tmp_path, monkeypatch,
):
    from sculptor.reference import save_clip
    from sculptor.refs import library
    from sculptor.refs.compose import compose_and_register

    _register_source(tmp_path, "g1", "src_a", _clip())
    _register_source(tmp_path, "g1", "src_b", _clip(joint_offset=0.05))
    original = library.root_frame_parent_receipt
    calls = 0

    def mutate_between_checks(robot, clip_id, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 3:
            changed_path = (
                library.clip_dir("g1", "src_b", root=tmp_path)
                / library.CLIP_FILENAME
            )
            save_clip(changed_path, _clip(joint_offset=0.25))
        return original(robot, clip_id, **kwargs)

    monkeypatch.setattr(
        library, "root_frame_parent_receipt", mutate_between_checks,
    )
    with pytest.raises(
        ComposeError,
        match="root-frame authority changed before registration",
    ):
        compose_and_register(
            "g1",
            [{"clip_id": "src_a"}, {"clip_id": "src_b"}],
            clip_id="stale-before-save--g1",
            root=tmp_path,
        )
    assert calls == 4
    assert not (
        library.clip_dir("g1", "stale-before-save--g1", root=tmp_path)
        / library.CLIP_FILENAME
    ).exists()


@needs_noreplace_rename
def test_root_frame_inheritance_rejects_missing_and_weak_evidence(tmp_path):
    from copy import deepcopy

    from sculptor.refs import library
    from sculptor.refs.compose import compose_and_register

    legacy = _clip()
    legacy.pop("root_frame", None)
    _register_source(tmp_path, "g1", "legacy", legacy)
    weak = library.materialize_root_frame_declaration(
        robot="g1",
        source_clip_id="legacy",
        output_clip_id="weak-declaration",
        root_frame="absolute",
        rationale="A free-text assertion is deliberately not authority.",
        root=tmp_path,
    )
    native = _clip(joint_offset=0.05)
    native["root_frame"] = "absolute"
    _register_source(tmp_path, "g1", "native", native)

    with pytest.raises(ComposeError, match="weak root-frame evidence"):
        compose_and_register(
            "g1",
            [{"clip_id": weak.clip_id}, {"clip_id": "native"}],
            clip_id="weak-composite",
            root=tmp_path,
        )

    strong_a = _clip()
    strong_b = _clip(joint_offset=0.05)
    strong_a["root_frame"] = strong_b["root_frame"] = "absolute"
    _register_source(tmp_path, "g1", "strong_a", strong_a)
    _register_source(tmp_path, "g1", "strong_b", strong_b)
    composed = compose_and_register(
        "g1",
        [{"clip_id": "strong_a"}, {"clip_id": "strong_b"}],
        clip_id="missing-receipt",
        root=tmp_path,
    )
    missing = deepcopy(composed.provenance)
    missing["source"].pop("root_frame_inheritance")
    observed, issues = library.root_frame_inheritance_from_provenance(
        missing,
        root=tmp_path,
        expected_root_frame="absolute",
    )
    assert observed is None
    assert any("receipt is missing" in issue for issue in issues)


def test_compose_and_register_rejects_mutated_parent_bytes(tmp_path):
    from sculptor.reference import save_clip
    from sculptor.refs import library
    from sculptor.refs.compose import compose_and_register

    _register_source(tmp_path, "g1", "src_a", _clip())
    _register_source(tmp_path, "g1", "src_b", _clip(joint_offset=0.05))
    mutated_path = library.clip_dir(
        "g1", "src_b", root=tmp_path) / library.CLIP_FILENAME
    save_clip(mutated_path, _clip(joint_offset=0.25))

    with pytest.raises(
        ComposeError,
        match=(
            "parent 'src_b' provenance content_sha256 does not match its "
            "exact clip.npz bytes"
        ),
    ):
        compose_and_register(
            "g1",
            [{"clip_id": "src_a"}, {"clip_id": "src_b"}],
            clip_id="mutated-parent-composite",
            root=tmp_path,
        )


def test_registration_inherits_a_single_shared_license(tmp_path):
    from sculptor.refs.compose import compose_and_register

    _register_source(tmp_path, "g1", "src_a", _clip())
    _register_source(tmp_path, "g1", "src_b", _clip(joint_offset=0.05))
    lc = compose_and_register(
        "g1", [{"clip_id": "src_a"}, {"clip_id": "src_b"}],
        clip_id="novel--g1", root=tmp_path)
    assert lc.provenance["license"] == "cc-by-4.0"


def test_registration_carries_every_license_when_sources_disagree(tmp_path):
    """A composite is a derivative of EVERY source it draws frames from.
    Stamping one dataset's terms onto another's frames is the provenance
    failure the library's license guard exists to prevent."""
    from sculptor.refs.compose import compose_and_register

    _register_source(tmp_path, "g1", "src_a", _clip(),
                     license_="cc-by-4.0", attribution="Dataset A")
    _register_source(tmp_path, "g1", "src_b", _clip(joint_offset=0.05),
                     license_="cc-by-nc-4.0", attribution="Dataset B")
    lc = compose_and_register(
        "g1", [{"clip_id": "src_a"}, {"clip_id": "src_b"}],
        clip_id="novel--g1", root=tmp_path)

    license_ = lc.provenance["license"]
    assert license_.startswith("composite:")
    assert "cc-by-4.0" in license_ and "cc-by-nc-4.0" in license_
    assert "Dataset A" in lc.provenance["attribution"]
    assert "Dataset B" in lc.provenance["attribution"]


def test_registration_rejects_a_missing_source_clip(tmp_path):
    from sculptor.refs.compose import compose_and_register

    _register_source(tmp_path, "g1", "src_a", _clip())
    with pytest.raises(ComposeError, match="not in the g1 library"):
        compose_and_register(
            "g1", [{"clip_id": "src_a"}, {"clip_id": "nope"}],
            clip_id="novel--g1", root=tmp_path)


def test_registration_refuses_unlicensed_sources(tmp_path):
    from sculptor.reference import save_clip
    from sculptor.refs import library
    from sculptor.refs.compose import compose_and_register

    for cid in ("src_a", "src_b"):
        d = library.clip_dir("g1", cid, root=tmp_path)
        save_clip(d / library.CLIP_FILENAME, _clip())  # no provenance written
    with pytest.raises(ComposeError, match="license"):
        compose_and_register(
            "g1", [{"clip_id": "src_a"}, {"clip_id": "src_b"}],
            clip_id="novel--g1", root=tmp_path)


# ── dataset motion tokens ───────────────────────────────────────────────
# `sculptor.reference._archetype` classifies origin-relative dataset clips
# using their advisory motion words. A composite that carried only its FIRST
# segment's words described itself wrongly — a running+jump+kick composite
# read as "running on spot", classified `other`, and `derive_rsi_train_keys`
# refused it, which blocked Tier-D certification of exactly the composites
# most worth certifying.
def _dataset_clip(tokens: str, **kw) -> dict:
    c = _clip(**kw)
    c["meta"] = {"source": "dataset", "tokens": tokens}
    return c


def test_composite_carries_motion_tokens_from_every_source():
    out = compose_reference([
        {"clip": _dataset_clip("running on spot"), "label": "approach"},
        {"clip": _dataset_clip("one leg jump", joint_offset=0.05), "label": "launch"},
        {"clip": _dataset_clip("kicking1", joint_offset=0.02), "label": "strike"},
    ])
    from sculptor.reference import _dataset_motion_tokens

    tokens = _dataset_motion_tokens(out)
    # The composite genuinely contains a jump; its words must say so.
    assert "jump" in tokens
    assert "running" in tokens
    assert "kicking" in tokens
    assert out["meta"]["source"] == "dataset"


def test_composite_of_dataset_clips_is_archetype_classifiable():
    """The end this serves: a composite containing a jump must reach the
    airborne branch so RSI/eval-reset derivation (and therefore Tier-D
    certification) can run on it at all."""
    from sculptor.reference import _archetype

    out = compose_reference([
        {"clip": _dataset_clip("running on spot"), "label": "approach"},
        {"clip": _dataset_clip("one leg jump", joint_offset=0.05), "label": "launch"},
    ])
    # Make the composite genuinely rise, as a real jump composite does.
    out["root_pos_z"][len(out["root_pos_z"]) // 2:] += 0.05
    assert _archetype(out) == "airborne"


def test_non_dataset_sources_do_not_fabricate_a_dataset_marker():
    """Only real dataset provenance may set meta.source='dataset' — the
    archetype classifier trusts that marker."""
    out = compose_reference([
        {"clip": _clip()}, {"clip": _clip(joint_offset=0.05)},
    ])
    assert (out.get("meta") or {}).get("source") != "dataset"


def test_token_merge_is_order_stable_and_deduped():
    out = compose_reference([
        {"clip": _dataset_clip("jump twist")},
        {"clip": _dataset_clip("jump land", joint_offset=0.05)},
    ])
    tokens = str(out["meta"]["tokens"])
    assert tokens.count("jump") == 1, tokens
