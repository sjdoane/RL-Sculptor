"""Compiled trajectory/reward tensor contract for authored worlds."""

from __future__ import annotations

import dataclasses
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping, Sequence

from sculptor.world.artifacts import canonical_json_bytes, sha256_bytes

ChannelAccess = Literal["base", "shared_shaping", "metric_only"]
_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*(?:__[a-z0-9_]+)*$")
_DTYPES = {"float32", "float64", "int32", "int64", "bool"}
_SHAPE_SYMBOLS = {"T", "N", "J"}
_HASH_RE = re.compile(r"^[0-9a-f]{64}$")

# Keep the existing metric surface as a stable compatibility layer.  An
# authored ChannelCatalog extends this tuple; it never replaces or broadens it
# implicitly.  This lives here (rather than importing generated_metric) so the
# world compiler and the metric runtime share one source without an import
# cycle.
BASE_METRIC_ARRAYS = (
    # Official per-lane support for the first episode. Generated temporal
    # metrics use this rather than treating frozen/reset padding as evidence
    # for a phase, event, or hold.
    "first_episode_valid_mask",
    "joint_pos",
    "joint_vel",
    # Self-contained, ordered-joint RMS deviation from the instantiated
    # articulation's own default pose.  This proves terminal "default-like"
    # posture without reconstructing a potentially drifted environment config.
    "default_pose_rms",
    "projected_gravity_b",
    "root_link_pos_w",
    # Signed forward speed is `[..., 0]`: the robot's own facing, so it does
    # not depend on the heading a task spawns the robot with.
    "root_link_lin_vel_b",
    # Prefer the simulator-recorded physical channel for base-angular
    # predicates. Differentiating projected gravity loses yaw and amplifies
    # discretization noise, so it is not an equivalent substitute.
    "root_link_ang_vel_b",
    "left_foot_contact",
    "right_foot_contact",
    "left_foot_pos_b",
    "right_foot_pos_b",
    # World-space site positions are required for exact authored-region
    # containment.  Pelvis-frame positions cannot be rotated into world XY
    # without yaw, which projected gravity deliberately does not observe.
    "left_foot_pos_w",
    "right_foot_pos_w",
)

_CATALOG_KEYS = {
    "catalog_version", "world_hash", "task_hash", "channels", "catalog_hash",
}
_CHANNEL_KEYS = {
    "name", "dtype", "shape", "producer", "access", "metric_role",
    "max_bytes_per_rollout", "source",
}


@dataclass(frozen=True)
class ChannelSpec:
    name: str
    dtype: str
    shape: tuple[str | int, ...]
    producer: str
    access: ChannelAccess
    metric_role: str
    max_bytes_per_rollout: int
    source: dict[str, Any] = dataclasses.field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = dataclasses.asdict(self)
        data["shape"] = list(self.shape)
        return data


@dataclass(frozen=True)
class ChannelCatalog:
    catalog_version: int
    world_hash: str
    task_hash: str
    channels: tuple[ChannelSpec, ...]
    catalog_hash: str

    @classmethod
    def build(
        cls, *, world_hash: str, task_hash: str,
        channels: Iterable[ChannelSpec],
    ) -> "ChannelCatalog":
        ordered = tuple(sorted(channels, key=lambda item: item.name))
        payload = {
            "catalog_version": 1, "world_hash": world_hash,
            "task_hash": task_hash,
            "channels": [item.to_dict() for item in ordered],
        }
        return cls(
            catalog_version=1, world_hash=world_hash, task_hash=task_hash,
            channels=ordered,
            catalog_hash=sha256_bytes(canonical_json_bytes(payload)),
        )

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ChannelCatalog":
        unknown = set(value) - _CATALOG_KEYS
        missing = _CATALOG_KEYS - set(value)
        if unknown or missing:
            raise ValueError(
                "invalid channel catalog keys: "
                f"missing={sorted(missing)}, unknown={sorted(unknown)}")
        if value.get("catalog_version") != 1:
            raise ValueError(
                f"unsupported channel catalog version "
                f"{value.get('catalog_version')!r}")
        for key in ("world_hash", "task_hash", "catalog_hash"):
            if not isinstance(value.get(key), str):
                raise ValueError(f"channel catalog {key} must be a string")
        raw_channels = value.get("channels")
        if not isinstance(raw_channels, list):
            raise ValueError("channel catalog channels must be a list")
        for index, item in enumerate(raw_channels):
            if not isinstance(item, Mapping):
                raise ValueError(f"channels[{index}] must be an object")
            item_unknown = set(item) - _CHANNEL_KEYS
            item_missing = (_CHANNEL_KEYS - {"source"}) - set(item)
            if item_unknown or item_missing:
                raise ValueError(
                    f"invalid channels[{index}] keys: "
                    f"missing={sorted(item_missing)}, "
                    f"unknown={sorted(item_unknown)}")
            if not isinstance(item.get("shape"), list):
                raise ValueError(f"channels[{index}].shape must be a list")
            for key in ("name", "dtype", "producer", "access", "metric_role"):
                if not isinstance(item.get(key), str):
                    raise ValueError(f"channels[{index}].{key} must be a string")
            byte_budget = item.get("max_bytes_per_rollout")
            if (not isinstance(byte_budget, int)
                    or isinstance(byte_budget, bool)):
                raise ValueError(
                    f"channels[{index}].max_bytes_per_rollout must be an integer")
            if "source" in item and not isinstance(item["source"], Mapping):
                raise ValueError(f"channels[{index}].source must be an object")
        channels = tuple(ChannelSpec(
            name=item["name"], dtype=item["dtype"],
            shape=tuple(item["shape"]), producer=item["producer"],
            access=item["access"], metric_role=item["metric_role"],
            max_bytes_per_rollout=int(item["max_bytes_per_rollout"]),
            source=dict(item.get("source", {})),
        ) for item in value["channels"])
        catalog = cls.build(
            world_hash=str(value["world_hash"]),
            task_hash=str(value["task_hash"]), channels=channels)
        supplied = value["catalog_hash"]
        if not isinstance(supplied, str) or not _HASH_RE.fullmatch(supplied):
            raise ValueError("catalog_hash must be a lowercase sha256")
        if supplied != catalog.catalog_hash:
            raise ValueError(
                f"channel catalog hash mismatch: {supplied} != "
                f"{catalog.catalog_hash}")
        return catalog

    def to_dict(self) -> dict[str, Any]:
        return {
            "catalog_version": self.catalog_version,
            "world_hash": self.world_hash, "task_hash": self.task_hash,
            "channels": [item.to_dict() for item in self.channels],
            "catalog_hash": self.catalog_hash,
        }

    def names(self, *, reward: bool = False) -> set[str]:
        if reward:
            return {c.name for c in self.channels
                    if c.access in {"base", "shared_shaping"}}
        return {c.name for c in self.channels}

    def allowed_metric_arrays(self) -> tuple[str, ...]:
        """The exact metric array allowlist for this project.

        Base arrays remain available for legacy/body-state metrics.  Project
        arrays include both shared-shaping and metric-only signals because the
        objective metric is the held-out consumer of the latter.
        """
        return tuple(dict.fromkeys((*BASE_METRIC_ARRAYS, *sorted(self.names()))))

    def by_name(self) -> dict[str, ChannelSpec]:
        return {c.name: c for c in self.channels}


def validate_channel_catalog(
    catalog: ChannelCatalog, *, max_total_bytes: int = 128_000_000,
) -> list[str]:
    errors: list[str] = []
    if catalog.catalog_version != 1:
        errors.append(
            f"unsupported catalog_version {catalog.catalog_version!r}")
    for label, value in (
        ("world_hash", catalog.world_hash), ("task_hash", catalog.task_hash),
    ):
        if not _HASH_RE.fullmatch(value):
            errors.append(f"{label}: expected lowercase sha256")
    seen: set[str] = set()
    total = 0
    for channel in catalog.channels:
        path = f"channels.{channel.name}"
        if not _NAME_RE.fullmatch(channel.name):
            errors.append(f"{path}: invalid channel name")
        if channel.name in seen:
            errors.append(f"{path}: duplicate")
        seen.add(channel.name)
        if channel.dtype not in _DTYPES:
            errors.append(f"{path}.dtype: unsupported {channel.dtype!r}")
        if not channel.shape or any(
                not (isinstance(x, int) and not isinstance(x, bool) and x > 0)
                and x not in _SHAPE_SYMBOLS
                for x in channel.shape):
            errors.append(f"{path}.shape: invalid dimensions {channel.shape}")
        if not isinstance(channel.producer, str) or not channel.producer:
            errors.append(f"{path}.producer: must be a non-empty string")
        if not isinstance(channel.metric_role, str) or not channel.metric_role:
            errors.append(f"{path}.metric_role: must be a non-empty string")
        if not isinstance(channel.source, dict):
            errors.append(f"{path}.source: must be an object")
        if channel.access not in {"base", "shared_shaping", "metric_only"}:
            errors.append(f"{path}.access: unsupported {channel.access!r}")
        if channel.name in BASE_METRIC_ARRAYS:
            errors.append(
                f"{path}: project catalog may not redeclare base metric array")
        if (isinstance(channel.max_bytes_per_rollout, bool)
                or channel.max_bytes_per_rollout <= 0):
            errors.append(f"{path}.max_bytes_per_rollout: must be > 0")
        total += max(0, channel.max_bytes_per_rollout)
    if total > max_total_bytes:
        errors.append(
            f"channel budget {total} exceeds max_total_bytes {max_total_bytes}")
    rebuilt = ChannelCatalog.build(
        world_hash=catalog.world_hash, task_hash=catalog.task_hash,
        channels=catalog.channels)
    if rebuilt.catalog_hash != catalog.catalog_hash:
        errors.append("catalog_hash does not match canonical content")
    return errors


def _channel(
    name: str, shape: tuple[str | int, ...], producer: str,
    access: ChannelAccess, role: str, source: dict[str, Any],
    *, bytes_: int = 2_400_000, dtype: str = "float32",
) -> ChannelSpec:
    return ChannelSpec(
        name=name, dtype=dtype, shape=shape, producer=producer,
        access=access, metric_role=role,
        max_bytes_per_rollout=bytes_, source=dict(source))


def _waypoint_count(world: Mapping[str, Any], goal: Mapping[str, Any]) -> int:
    """Cardinality of the runtime waypoint sequence.

    Mirrors the compiler's declarative course expansion without importing the
    compiler (which already imports this module).  Keeping the count in the
    channel source lets offline fixtures express ordered progress rather than a
    task-agnostic integer sentinel.
    """
    requested = goal.get("waypoints", "auto")
    if isinstance(requested, list):
        return len(requested)
    count = 0
    course = world.get("shared", {}).get("obstacles", {}).get("course", [])
    for entry in course if isinstance(course, list) else []:
        if not isinstance(entry, Mapping):
            continue
        kind = entry.get("element")
        nominal = entry.get("nominal") or {}
        if kind == "gap":
            continue
        if kind == "stairs":
            count += int(nominal.get("num_steps", 0))
        elif kind == "stepping_stones":
            count += int(nominal.get("count", 0))
        else:
            count += 1
    return count


def compile_channel_catalog(
    world: dict[str, Any], task: dict[str, Any],
) -> ChannelCatalog:
    world_hash = sha256_bytes(canonical_json_bytes(world))
    task_hash = sha256_bytes(canonical_json_bytes(task))
    channels: list[ChannelSpec] = []
    observations = task.get("shared", {}).get("observations", {})
    objects = world.get("shared", {}).get("objects", {})
    zones = world.get("shared", {}).get("zones", {})
    goal = task.get("shared", {}).get("goal", {})
    raw_waypoints = goal.get("waypoints", [])
    waypoint_order = (
        {
            str(name): index
            for index, name in enumerate(raw_waypoints)
            if isinstance(name, str)
        }
        if isinstance(raw_waypoints, list)
        else {}
    )
    for name in sorted(objects):
        source = {"entity": name}
        channels.extend([
            _channel(f"object__{name}__pos_w", ("T", "N", 3),
                     "entity_state", "shared_shaping", "state", source),
            _channel(f"object__{name}__quat_w", ("T", "N", 4),
                     "entity_state", "shared_shaping", "state", source),
            _channel(f"object__{name}__lin_vel_w", ("T", "N", 3),
                     "entity_state", "shared_shaping", "state", source),
            _channel(f"object__{name}__ang_vel_w", ("T", "N", 3),
                     "entity_state", "shared_shaping", "state", source),
        ])
    for zone_name in sorted(zones):
        if zone_name in observations.get("region_relative", []):
            source: dict[str, Any] = {"region": zone_name}
            if zone_name in waypoint_order:
                source.update({
                    "sequence_index": waypoint_order[zone_name],
                    "sequence_count": len(waypoint_order),
                })
            channels.append(_channel(
                f"region__{zone_name}__relative", ("T", "N", 3),
                "region_relative", "shared_shaping", "progress",
                source))
    goal_id = str(goal.get("id", "goal"))
    if goal.get("type") == "object_to_region":
        subject = str(goal["subject"])
        region = str(goal["region"])
        source = {"object": subject, "region": region, "goal": goal_id}
        channels.extend([
            _channel(
                f"object__{subject}__to_region__{region}__distance",
                ("T", "N"), "object_region_distance", "shared_shaping",
                "progress", source),
            _channel(
                f"goal__{goal_id}__inside", ("T", "N"),
                "object_region_predicate", "metric_only", "completion",
                source, dtype="bool"),
            _channel(
                f"goal__{goal_id}__success", ("T", "N"),
                "success_hold", "metric_only", "completion", source,
                dtype="bool"),
        ])
    elif goal.get("type") == "object_velocity":
        subject = str(goal["subject"])
        source = {"object": subject, "goal": goal_id}
        channels.extend([
            _channel(
                f"goal__{goal_id}__velocity_error", ("T", "N"),
                "object_velocity_error", "shared_shaping", "progress", source),
            _channel(
                f"goal__{goal_id}__success", ("T", "N"),
                "success_hold", "metric_only", "completion", source,
                dtype="bool"),
        ])
    elif goal.get("type") == "robot_to_region":
        region = str(goal["region"])
        source = {"region": region, "goal": goal_id}
        channels.extend([
            _channel(
                f"robot__to_region__{region}__distance", ("T", "N"),
                "robot_region_distance", "shared_shaping", "progress", source),
            _channel(
                f"goal__{goal_id}__inside", ("T", "N"),
                "robot_region_predicate", "metric_only", "completion", source,
                dtype="bool"),
            _channel(
                f"goal__{goal_id}__success", ("T", "N"),
                "success_hold", "metric_only", "completion", source,
                dtype="bool"),
        ])
    elif goal.get("type") == "waypoint_sequence":
        source = {
            "goal": goal_id,
            "waypoint_count": _waypoint_count(world, goal),
        }
        channels.extend([
            _channel(
                f"goal__{goal_id}__waypoint_distance", ("T", "N"),
                "waypoint_distance", "shared_shaping", "progress", source),
            _channel(
                f"goal__{goal_id}__waypoint_index", ("T", "N"),
                "waypoint_state", "metric_only", "progress", source,
                dtype="int32"),
            _channel(
                f"goal__{goal_id}__success", ("T", "N"),
                "success_hold", "metric_only", "completion", source,
                dtype="bool"),
        ])
    elif goal.get("type") == "configuration_distribution":
        source = {"goal": goal_id}
        channels.extend([
            _channel(
                f"goal__{goal_id}__configuration_error", ("T", "N"),
                "configuration_error", "shared_shaping", "progress", source),
            _channel(
                f"goal__{goal_id}__success", ("T", "N"),
                "success_hold", "metric_only", "completion", source,
                dtype="bool"),
        ])
    event_sequence = task.get("shared", {}).get("event_sequence")
    if isinstance(event_sequence, Mapping):
        event_id = str(event_sequence["id"])
        source = {
            "event_sequence": event_id,
            # Preserve the complete admitted automaton (including flight and
            # apex thresholds) in each channel receipt.  Runtime lookup still
            # keys on the immutable id; this copy is evidence, not authority.
            "event_program": json.loads(json.dumps(event_sequence)),
            "phase_ids": [
                str(phase["id"])
                for phase in event_sequence.get("phases", ())
            ],
        }
        channels.extend([
            _channel(
                f"event__{event_id}__phase", ("T", "N"),
                "event_phase_state", "shared_shaping", "state", source,
                dtype="int32"),
            _channel(
                f"event__{event_id}__phase_height_delta", ("T", "N"),
                "event_phase_height_delta", "shared_shaping", "progress",
                source),
            _channel(
                f"event__{event_id}__base_vertical_velocity", ("T", "N"),
                "event_phase_vertical_velocity", "shared_shaping", "state",
                source),
            _channel(
                f"event__{event_id}__violation", ("T", "N"),
                "event_sequence_violation", "metric_only", "safety",
                source, dtype="bool"),
        ])
        jump_until = event_sequence["phases"][1]["until"]
        for index, selector in enumerate(jump_until["support_contacts"]):
            support_source = {
                **source,
                "support_index": index,
                "support_selector": json.loads(json.dumps(selector)),
            }
            channels.append(_channel(
                f"event__{event_id}__support__{index}", ("T", "N"),
                "event_support_contact", "metric_only", "state",
                support_source, dtype="bool",
            ))
    contacts = task.get("shared", {}).get("contacts", {})
    for group in ("desired", "forbidden", "terminate_on"):
        for index, pair in enumerate(contacts.get(group, [])):
            channels.append(_channel(
                f"contact__{group}__{index}", ("T", "N"),
                "contact_pair",
                "shared_shaping" if group == "desired" else "metric_only",
                "contact", {
                    "group": group, "index": index,
                    "selectors": list(pair),
                },
                dtype="bool"))
    catalog = ChannelCatalog.build(
        world_hash=world_hash, task_hash=task_hash, channels=channels)
    errors = validate_channel_catalog(catalog)
    if errors:
        raise ValueError("invalid ChannelCatalog:\n- " + "\n- ".join(errors))
    return catalog


def load_channel_catalog(path: Path | str) -> ChannelCatalog:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    catalog = ChannelCatalog.from_dict(raw)
    errors = validate_channel_catalog(catalog)
    if errors:
        raise ValueError("invalid ChannelCatalog:\n- " + "\n- ".join(errors))
    return catalog


def resolve_channel_catalog(
    value: ChannelCatalog | Mapping[str, Any] | Path | str | None,
) -> ChannelCatalog | None:
    """Normalize a public catalog argument and enforce its canonical hash."""
    if value is None:
        return None
    if isinstance(value, ChannelCatalog):
        errors = validate_channel_catalog(value)
        if errors:
            raise ValueError("invalid ChannelCatalog:\n- " + "\n- ".join(errors))
        return value
    if isinstance(value, Mapping):
        catalog = ChannelCatalog.from_dict(value)
        errors = validate_channel_catalog(catalog)
        if errors:
            raise ValueError("invalid ChannelCatalog:\n- " + "\n- ".join(errors))
        return catalog
    return load_channel_catalog(value)


def load_project_channel_catalog(
    project_dir: Path | str,
) -> ChannelCatalog | None:
    """Load the authoritative catalog for an authored project, if present.

    Absence keeps legacy projects on their historical metric surface.  Once a
    selection exists, malformed refs or hashes fail closed instead of silently
    widening the generated-metric allowlist.
    """
    from sculptor.world.artifacts import WorldArtifactStore

    project = Path(project_dir).expanduser().resolve()
    selection_path = project / "env" / "selection_current.json"
    if not selection_path.is_file():
        return None
    store = WorldArtifactStore(project)
    selection = store.read_selection(selection_path)
    if selection is None:
        raise ValueError(
            f"authored world selection is unreadable: {selection_path}")
    if "channel_catalog" not in selection.refs:
        raise ValueError(
            "authored world selection has no channel_catalog ref")
    return resolve_channel_catalog(
        store.load_json_ref(selection.refs["channel_catalog"]))


def validate_trajectory_channels(
    arrays: Mapping[str, Any], catalog: ChannelCatalog, *,
    catalog_hash: str | None = None, strict_unknown: bool = True,
    require_all: bool = True,
    max_total_bytes: int = 128_000_000,
) -> list[str]:
    """Validate an in-memory/NPZ mapping against the exact compiled catalog."""
    errors: list[str] = []
    if catalog_hash is not None and catalog_hash != catalog.catalog_hash:
        errors.append(
            f"trajectory catalog hash {catalog_hash} != {catalog.catalog_hash}")
    declared = catalog.by_name()
    symbol_sizes: dict[str, int] = {}
    actual_total_bytes = 0
    if strict_unknown:
        unknown = set(arrays) - set(declared) - {"channel_catalog_hash"}
        if unknown:
            errors.append(f"trajectory contains undeclared arrays {sorted(unknown)}")
    for name, spec in declared.items():
        if name not in arrays and require_all:
            errors.append(f"trajectory missing declared array {name!r}")
            continue
        if name not in arrays:
            continue
        array = arrays[name]
        actual_total_bytes += int(getattr(array, "nbytes", 0))
        dtype_name = str(getattr(array, "dtype", ""))
        if dtype_name and dtype_name != spec.dtype:
            errors.append(
                f"{name}: dtype {dtype_name} does not match {spec.dtype}")
        shape = tuple(getattr(array, "shape", ()))
        if len(shape) != len(spec.shape):
            errors.append(f"{name}: rank {len(shape)} != {len(spec.shape)}")
            continue
        for index, expected in enumerate(spec.shape):
            if isinstance(expected, int) and shape[index] != expected:
                errors.append(
                    f"{name}: shape[{index}]={shape[index]} != {expected}")
            elif isinstance(expected, str):
                actual = shape[index]
                if actual <= 0:
                    errors.append(
                        f"{name}: symbolic dimension {expected} must be > 0")
                elif expected in symbol_sizes and symbol_sizes[expected] != actual:
                    errors.append(
                        f"{name}: symbolic dimension {expected}={actual} does "
                        f"not match {symbol_sizes[expected]}")
                else:
                    symbol_sizes.setdefault(expected, actual)
        if int(getattr(array, "nbytes", 0)) > spec.max_bytes_per_rollout:
            errors.append(
                f"{name}: byte budget exceeded "
                f"({array.nbytes} > {spec.max_bytes_per_rollout})")
    if actual_total_bytes > max_total_bytes:
        errors.append(
            f"trajectory channel bytes {actual_total_bytes} exceed total budget "
            f"{max_total_bytes}")
    return errors


def catalog_fixture_arrays(
    catalog: ChannelCatalog,
    *,
    time_steps: int,
    num_envs: int,
    case: Literal[
        "far_idle", "edge_camping", "contact_flicker",
        "forbidden_contact", "event_violation", "competent",
    ],
    competent_route_start_step: int | None = None,
    competent_route_completion_step: int | None = None,
    competent_route_advance_steps: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Deterministic semantic fixtures for catalog-aware metric gates.

    These are deliberately task-channel fixtures, not physics rollouts.  They
    make the firewall test the important failure modes encoded by the catalog:
    distance-only edge camping, transient predicate/contact flicker, forbidden
    contact, and a held successful completion.  They are also used to populate
    task-derived calibration ladders with the exact declared array surface.
    ``competent_route_advance_steps`` is an optional exact alignment contract:
    one physical advance for every ordered nonterminal region.  When absent or
    structurally incompatible, the legacy route interpolation is unchanged.
    """
    import numpy as np

    if time_steps <= 0 or num_envs <= 0:
        raise ValueError("fixture dimensions must be positive")
    out: dict[str, Any] = {}
    competent_like = case in {"competent", "event_violation"}
    shape_values = {"T": time_steps, "N": num_envs, "J": 1}

    # Ordered route fixtures must be temporal traces, not a set of regions all
    # reported at zero distance from frame zero. Prefer compiler-authored
    # sequence indices. Older frozen catalogs predate that metadata, so infer
    # the conventional waypoint_N ordering and place a finish/goal region last.
    has_waypoint_sequence = any(
        spec.producer == "waypoint_state" for spec in catalog.channels)
    region_specs = [
        spec for spec in catalog.channels if spec.producer == "region_relative"
    ]

    def _region_order(spec: ChannelSpec) -> tuple[int, int, str]:
        explicit = spec.source.get("sequence_index")
        if isinstance(explicit, int) and not isinstance(explicit, bool):
            return (0, explicit, spec.name)
        region = str(spec.source.get("region", ""))
        match = re.search(r"(?:waypoint|checkpoint|gate)[_-]?(\d+)$", region)
        if match:
            return (1, int(match.group(1)), region)
        terminal = any(word in region.lower() for word in ("finish", "goal", "target"))
        return (3 if terminal else 2, 0, region)

    indexed_region_specs = [
        spec for spec in region_specs
        if isinstance(spec.source.get("sequence_index"), int)
        and not isinstance(spec.source.get("sequence_index"), bool)
    ]
    route_regions = (
        sorted(indexed_region_specs or region_specs, key=_region_order)
        if has_waypoint_sequence
        else []
    )
    route_region_index = {
        spec.name: index for index, spec in enumerate(route_regions)
    }
    # Reserve at least 60% of the standalone fixture for a terminal hold.  A
    # composed physical exemplar can instead provide the exact step where its
    # route phase ends.  This keeps catalog truth temporally aligned with the
    # independently generated motion (for example: navigate, then jump) rather
    # than claiming that the route completes after the post-route skill.
    default_terminal_step = int(round(0.40 * time_steps))
    requested_terminal_step = (
        default_terminal_step
        if competent_route_completion_step is None
        else int(competent_route_completion_step)
    )
    terminal_start = min(
        time_steps - 1,
        max(1, requested_terminal_step),
    )
    route_start = min(
        terminal_start - 1,
        max(0, int(competent_route_start_step or 0)),
    )
    nonterminal_count = max(0, len(route_regions) - 1)
    explicit_route_advances: list[int] | None = None
    if competent_route_advance_steps is not None:
        candidate_advances = [
            int(step) for step in competent_route_advance_steps
            if isinstance(step, int) and not isinstance(step, bool)
        ]
        # Exact cardinality is the scientific contract: one authored
        # nonterminal region per independently scheduled maneuver.  If a
        # caller cannot prove that correspondence, preserve the historical
        # interpolation instead of truncating, duplicating, or inventing an
        # alignment.
        if (
            len(candidate_advances) == nonterminal_count
            and len(candidate_advances) == len(competent_route_advance_steps)
            and candidate_advances == sorted(set(candidate_advances))
            and all(
                route_start <= step < terminal_start
                for step in candidate_advances
            )
        ):
            explicit_route_advances = candidate_advances
    if nonterminal_count:
        if explicit_route_advances is not None:
            route_centers = explicit_route_advances
        elif competent_route_start_step is None:
            first_center = min(
                terminal_start,
                max(0, int(round(0.08 * time_steps))),
            )
            last_center = max(
                first_center,
                terminal_start - max(1, int(round(0.05 * time_steps))),
            )
        else:
            # Put every nonterminal region strictly inside the physical route
            # window.  A zero-based fixture remains unchanged when no composed
            # schedule is supplied.
            center_margin = max(
                1,
                int(round(
                    (terminal_start - route_start)
                    / float(nonterminal_count + 1)
                )),
            )
            first_center = min(terminal_start, route_start + center_margin)
            last_center = max(first_center, terminal_start - center_margin)
        if explicit_route_advances is None:
            route_centers = np.linspace(
                first_center,
                last_center,
                nonterminal_count,
                dtype=int,
            ).tolist()
    else:
        route_centers = []
    if route_regions:
        route_centers.append(terminal_start)

    def _waypoint_progression(
        spec: ChannelSpec,
    ) -> tuple[int, int, int, np.ndarray]:
        raw_count = spec.source.get("waypoint_count", 4)
        waypoint_count = (
            int(raw_count)
            if isinstance(raw_count, int) and not isinstance(raw_count, bool)
            else 4
        )
        waypoint_count = max(
            1, min(waypoint_count, max(1, time_steps - 1)))
        progression_end = min(
            time_steps - 1,
            max(waypoint_count, terminal_start),
        )
        progression_start = min(
            route_start,
            max(0, progression_end - waypoint_count),
        )
        if (
            explicit_route_advances is not None
            and waypoint_count == len(route_centers)
        ):
            advance_steps = np.asarray(route_centers, dtype=int)
        else:
            bounds = np.linspace(
                progression_start,
                progression_end,
                waypoint_count + 1,
                dtype=int,
            )
            advance_steps = bounds[1:]
        return (
            waypoint_count,
            progression_start,
            progression_end,
            advance_steps,
        )

    for spec in catalog.channels:
        shape = tuple(shape_values.get(dim, dim) for dim in spec.shape)
        dtype = np.dtype(spec.dtype)
        arr = np.zeros(shape, dtype=dtype)
        producer = spec.producer
        role = spec.metric_role

        if producer == "entity_state":
            if spec.name.endswith("__quat_w") and arr.shape[-1:] == (4,):
                arr[..., 0] = 1.0
            elif spec.name.endswith("__pos_w") and arr.shape[-1:] == (3,):
                arr[..., 0] = 1.0 if case == "far_idle" else 0.0
            elif "vel" in spec.name and competent_like:
                # The object is settled after task completion; velocity is not
                # a proxy for success.
                arr[...] = 0
        elif producer == "region_relative" and spec.name in route_region_index:
            distance = {
                "far_idle": 1.0,
                "edge_camping": 0.005,
                "contact_flicker": 0.0,
                "forbidden_contact": 0.4,
            }.get(case)
            if distance is not None:
                arr[..., 0] = distance
            else:
                index = route_region_index[spec.name]
                center = route_centers[index]
                width = max(2, int(round(0.025 * time_steps)))
                trace = np.minimum(
                    1.0,
                    np.abs(np.arange(time_steps, dtype=np.float64) - center)
                    / float(width),
                )
                if index == len(route_regions) - 1:
                    trace[center:] = 0.0
                arr[..., 0] = trace[:, None]
        elif producer == "waypoint_distance" and competent_like:
            # Distance to the active waypoint falls to zero, then resets when
            # the ordered state advances.  This matches the waypoint-index
            # trace instead of claiming zero distance before route motion.
            (
                _, progression_start, progression_end, advance_steps,
            ) = _waypoint_progression(spec)
            arr[:progression_start, ...] = 1.0
            start = progression_start
            for end in advance_steps:
                length = end - start
                if length > 0:
                    trace = np.linspace(1.0, 0.0, length, endpoint=True)
                    arr[start:end, ...] = trace.reshape(
                        (length,) + (1,) * (arr.ndim - 1))
                start = int(end)
            arr[progression_end:, ...] = 0.0
        elif producer in {"region_relative", "object_region_distance",
                          "robot_region_distance", "waypoint_distance",
                          "object_velocity_error", "configuration_error"}:
            distance = {
                "far_idle": 1.0,
                "edge_camping": 0.005,
                "contact_flicker": 0.0,
                "forbidden_contact": 0.4,
                "event_violation": 0.0,
                "competent": 0.0,
            }[case]
            if arr.ndim >= 3:
                arr[..., 0] = distance
            else:
                arr[...] = distance
        elif producer in {"object_region_predicate", "robot_region_predicate"}:
            if competent_like:
                arr[...] = True
            elif case == "contact_flicker":
                arr[::2] = True
        elif producer == "success_hold":
            if competent_like:
                # Persisted success is the compiler's hold-qualified predicate.
                arr[...] = True
        elif producer == "contact_pair":
            group = str(spec.source.get("group", ""))
            if group == "desired":
                if competent_like:
                    arr[...] = True
                elif case == "contact_flicker":
                    arr[::2] = True
            elif group in {"forbidden", "terminate_on"}:
                if case == "forbidden_contact":
                    arr[...] = True
        elif producer == "waypoint_state" and competent_like:
            # A competent sequence is a TRACE, not a constant terminal marker.
            # Metrics are expected to reject teleportation/skipped waypoints and
            # commonly inspect ordered plateaus.  The old ``int.max`` at every
            # frame made all such honest metrics see zero transitions.
            (
                waypoint_count, progression_start, progression_end,
                advance_steps,
            ) = _waypoint_progression(spec)
            # Reach the terminal index on the same frame as the competent
            # finish-region trace.  Previously this progression was stretched
            # across the entire rollout even though the terminal region began
            # much earlier, producing an internally contradictory fixture.
            # Keep every ordered plateau observable when a caller requests a
            # very early completion step.
            start = progression_start
            for index, end in enumerate(advance_steps):
                arr[start:end, ...] = index
                start = int(end)
            arr[progression_end:, ...] = waypoint_count
        elif producer == "event_phase_state" and competent_like:
            jump_start = terminal_start
            hold_start = min(
                time_steps - 1,
                jump_start + max(4, int(round(0.10 * time_steps))),
            )
            arr[jump_start:hold_start, ...] = 1
            arr[hold_start:, ...] = 2
        elif producer == "event_phase_height_delta" and competent_like:
            jump_start = terminal_start
            hold_start = min(
                time_steps - 1,
                jump_start + max(4, int(round(0.10 * time_steps))),
            )
            jump_steps = max(1, hold_start - jump_start)
            phase = np.linspace(0.0, np.pi, jump_steps, endpoint=True)
            arr[jump_start:hold_start, ...] = (
                0.24 * np.sin(phase)
            ).reshape((jump_steps,) + (1,) * (arr.ndim - 1))
        elif producer == "event_phase_vertical_velocity" and competent_like:
            jump_start = terminal_start
            hold_start = min(
                time_steps - 1,
                jump_start + max(4, int(round(0.10 * time_steps))),
            )
            midpoint = jump_start + max(1, (hold_start - jump_start) // 2)
            arr[jump_start:midpoint, ...] = 1.0
            arr[midpoint:hold_start, ...] = -1.0
        elif producer == "event_sequence_violation":
            if case == "event_violation":
                arr[min(time_steps - 1, terminal_start + 1):, ...] = True
        elif producer == "event_support_contact" and competent_like:
            jump_start = terminal_start
            hold_start = min(
                time_steps - 1,
                jump_start + max(4, int(round(0.10 * time_steps))),
            )
            arr[...] = True
            air_start = min(hold_start, jump_start + 1)
            air_end = max(air_start, hold_start - 1)
            arr[air_start:air_end, ...] = False
        elif role == "completion" and competent_like:
            arr[...] = True
        out[spec.name] = arr
    return out
