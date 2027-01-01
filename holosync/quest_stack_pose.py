"""Per-exposure Quest registration for Stack9. No robot connection or static Unity origin."""
from __future__ import annotations

from bisect import bisect_left
from collections import deque
from dataclasses import dataclass
from functools import partial
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .calibration import change_basis, interpolate_transform
from .headset_local import finite
from .ots_calibration import UNITY_TO_PROTOCOL
from .rizon_geometry import compare_geometry
from .rizon_natnet import RizonNatNet
from .spatial import RigidTransform
from .station_headset import _context, _mount, _read, _text
from .world_reference import validate_ots_reference


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "artifacts/ots_registration/station01/quest_stack_pose.json"
DEFAULT_LAYOUT = ROOT / "configs/rgb_stack12.between_tags.reregistered.station01.json"


def _matrix(transform):
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat(transform.rotation).as_matrix()
    matrix[:3, 3] = transform.position
    return matrix


def _bracket(stamps, t, max_gap_s, name):
    i = bisect_left(stamps, t)
    if i < len(stamps) and stamps[i] == t:
        return i, i
    if not i or i == len(stamps) or not 0 < stamps[i] - stamps[i-1] <= max_gap_s:
        raise ValueError(f"No valid {name} bracket for Quest exposure")
    return i-1, i


def _eye(poses, stamps, t):
    # PoseTelemetryReporter samples the Unity center eye at query time.
    indices = _bracket(stamps, t, .100001, "Quest center-eye")
    pair = [(stamps[i], RigidTransform(poses[i][1], poses[i][2].as_quat())) for i in indices]
    return (change_basis(interpolate_transform(pair, t), UNITY_TO_PROTOCOL),
            stamps[indices[1]] - stamps[indices[0]])


class QuestNatNet(RizonNatNet):
    """Reuse the station's complete-packet NatNet decoder and same-PC QPC bridge."""

    def __init__(self, name, rigid_body_id, *, geometry=None, record=None):
        super().__init__(name=_text(name, "body_name"), rigid_body_id=rigid_body_id, multicast=True)
        self._expected = geometry
        self._record = record
        self._history = deque(maxlen=512)

    def _bind(self, bodies):
        super()._bind(bodies)
        if self._bound:
            observed = self._geometry[""]
            try:
                compare_geometry(observed if self._expected is None else self._expected, observed)
            except ValueError as exc:
                self._invalidate_model()
                self._publish(None, f"Quest rigid body geometry mismatch: {exc}")

    def _clear_model_rows(self):
        self._history.clear()

    def _frame_extras(self, row, data, captured):
        row.update(exposure_perf_s=None, marker_error=None)
        if row["pose"] is None:
            return
        if not row["exposure_ticks"] or captured is None or not math.isfinite(captured):
            row.update(pose=None, issue="Motive camera mid-exposure QPC unavailable")
            return
        body = next(b for b in data.rigid_body_data.rigid_body_list if b.id_num == row["rigid_body_id"])
        error = getattr(body, "error", None)
        if not finite(error) or not 0 <= error <= .003:
            row.update(pose=None, issue="Motive marker fit missing or over 3 mm")
            return
        row.update(exposure_perf_s=captured, marker_error=error)

    def _record_row(self, row, message):
        if row["pose"] is None:
            self._history.clear()
            return
        if self._history and (self._history[-1]["tracking_epoch"] != row["tracking_epoch"]
                              or row["exposure_perf_s"] - self._history[-1]["exposure_perf_s"] > .05):
            self._history.clear()
        self._history.append(row)
        if self._record is not None:
            self._record(row)

    def diagnostic(self):
        with self._lock:
            if self._row and self._row.get("issue"):
                return self._row["issue"]
        return super().diagnostic()

    def history(self, now):
        with self._lock:
            if not self._row or not self._history:
                raise ValueError((self._row or {}).get("issue", self._message))
            if not -.01 <= now - self._history[-1]["exposure_perf_s"] <= .2:
                raise ValueError("Stale Motive exposure or different host clock")
            # Immutable after publication. Never interpolate into a previous tracking epoch.
            return tuple(self._history)


@dataclass(frozen=True, eq=False)
class QuestFramePose:
    ots_from_world: np.ndarray
    workcell_from_world: np.ndarray
    rgb_host_s: float
    depth_host_s: float
    audit: dict
    depth_ots_from_world: np.ndarray | None = None


def _validated_mount(spec, directory, layout):
    context = _context(spec)
    if (spec.get("schema_version") != 1 or spec.get("kind") != "quest_stack_mount"
            or context["pose_frame_id"] != "unity_center_eye"
            or context["motive_axis_map"] != "x,y,z" or context["motive_unit_scale_to_m"] != 1.
            or layout["frame"] != "ots_world" or layout["position_units"] != "m"
            or spec.get("station_id") != layout["station_id"]
            or spec.get("ots_reference_id") != layout["world_reference_id"]
            or spec.get("workcell_calibration_id") != layout["calibration_id"]):
        raise ValueError("Quest mount and active station, OTS revision or coordinate conventions differ")
    mount = _mount(spec, context, directory)
    if (mount.get("calibration_id") != spec.get("calibration_id")
            or mount.get("ots_reference_id") != layout["world_reference_id"]
            or mount.get("pose_time_semantics") != "query_time_only"):
        raise ValueError("Quest calibration, OTS revision or sampling convention differs")
    return RigidTransform(**mount["device_from_marker"]), _registered_workcell(spec, directory, layout)


def _registered_workcell(spec, directory, layout):
    _text(spec.get("body_name"), "body_name")
    compare_geometry(spec.get("model_geometry"), spec.get("model_geometry"))
    ref = validate_ots_reference(dict(mode="ots", frame_id="ots_world",
                                      workcell_registration_report=spec.get("workcell_registration_report")), directory)
    if (not ref["transform_available"] or ref["calibration_id"] != layout["calibration_id"]
            or _read(Path(ref["workcell_registration_report"]))["source_measurements"].get("ots_reference_id")
            != layout["world_reference_id"]):
        raise ValueError("Workcell registration and Stack9 layout differ")
    return RigidTransform(**ref["ots_from_workcell"])


class QuestStackPose:
    """Resolve only matching, synchronized frames. All host times are perf_counter seconds."""

    def __init__(self, config_path, layout):
        path = Path(config_path)
        self.spec = _read(path)
        self._configure(*_validated_mount(self.spec, path.parent, layout))

    def _configure(self, mount, workcell):
        self.device_id = self.spec["device_id"]
        self._marker_from_device = mount.inverse()
        self._workcell_from_ots = _matrix(workcell.inverse())
        self.source = QuestNatNet(self.spec["body_name"], self.spec["rigid_body_id"],
                                  geometry=self.spec["model_geometry"])

    def __enter__(self):
        self.source.__enter__()
        return self

    def __exit__(self, *exc):
        self.source.__exit__(*exc)

    def diagnostic(self):
        return self.source.diagnostic()

    def validate(self, audit, now):
        """Recheck a pending result after image processing or before reusing an AR registration."""
        rows = self.source.history(now)
        if (not isinstance(audit, dict)
                or any(audit.get(key) != self.spec[key] for key in (
                    "calibration_id", "device_id", "ots_reference_id", "rigid_body_id", "body_name"))
                or audit.get("tracking_epoch") != rows[-1]["tracking_epoch"]):
            raise ValueError("Quest mount or Motive tracking epoch changed")
        for name in ("rgb", "depth"):
            stamp = audit.get(name)
            if (not isinstance(stamp, dict) or not finite(stamp.get("host_s"))
                    or not 0 <= now-stamp["host_s"] <= .5 or stamp["host_s"] < rows[0]["exposure_perf_s"]):
                raise ValueError("Quest registration expired")

    def view(self, telemetry, now, subscribed):
        """Register the UI independently of whether a camera packet was decoded.

        Use an actual head query that Motive brackets, never a predicted display time.
        No image or object is created by this path.
        """
        context = telemetry.context(now)
        mapper = telemetry.mapper(now)
        rows = self.source.history(now)
        for device_s, _, _ in reversed(telemetry.head_poses):
            host_s = mapper(device_s)
            if host_s < subscribed or now-host_s > .2:
                break
            if rows[0]["exposure_perf_s"] <= host_s <= min(now,rows[-1]["exposure_perf_s"]):
                pose = self.resolve(telemetry,context,device_s,device_s,now)
                self.validate(pose.audit,now)
                return pose.ots_from_world,context.world_id
        raise ValueError("Waiting for a current Quest and OTS pose pair")

    def resolve(self, telemetry, context, rgb_time, depth_time, received):
        """Call synchronously after capture_times on the Quest telemetry event loop."""
        return self.bind_exposures(telemetry, context, rgb_time, depth_time, received)()

    def bind_exposures(self, telemetry, context, rgb_time, depth_time, received):
        """Freeze input histories on the event loop. An archive may solve its own copy later."""
        if (context.device_id != self.device_id or telemetry.context(received) != context
                or telemetry.pose.get("pose_frame_id") != "unity_center_eye"
                or telemetry.pose.get("pose_time_semantics") != "query_time_only"):
            raise ValueError("Quest clock, session, device or world does not match this capture")
        mapper = telemetry.mapper(received)
        rgb, depth = mapper(rgb_time), mapper(depth_time)
        if (min(rgb_time, depth_time) < context.bound_device_time_s or abs(depth_time-rgb_time) > .15
                or not all(0 <= received-t <= .5 for t in (rgb, depth))):
            raise ValueError("Quest exposure outside current tracking or freshness window")
        rows = self.source.history(received)
        heads = tuple(telemetry.head_poses)
        audit = dict(device_id=self.device_id, session_id=telemetry.pose["session_id"], world_id=context.world_id,
                     calibration_id=self.spec["calibration_id"], ots_reference_id=self.spec["ots_reference_id"],
                     body_name=self.spec["body_name"], rigid_body_id=self.spec["rigid_body_id"],
                     pose_time_semantics="query_time_only", tracking_epoch=rows[-1]["tracking_epoch"],
                     clock_rms_s=telemetry.fit["residual_rms_seconds"])
        return partial(self._solve_exposures, tuple(rows), heads, audit, rgb_time, depth_time, rgb, depth)

    def _solve_exposures(self, rows, heads, audit, rgb_time, depth_time, rgb, depth):
        stamps = [row["exposure_perf_s"] for row in rows]
        queries = [pose[0] for pose in heads]
        transforms = {}
        for name, device_t, t in (("rgb", rgb_time, rgb), ("depth", depth_time, depth)):
            eye, eye_gap = _eye(heads, queries, device_t)
            i, j = _bracket(stamps, t, .05, "Motive exposure")
            pair = [(stamps[k], RigidTransform(**rows[k]["pose"])) for k in (i, j)]
            marker = interpolate_transform(pair, t)
            # T_O_M = T_O_W T_W_D T_D_M. W may change on every Quest recenter.
            transforms[name] = _matrix(marker.compose(self._marker_from_device).compose(eye.inverse()))
            audit[name] = dict(host_s=t, device_s=device_t, frames=[rows[i]["frame"], rows[j]["frame"]],
                               ots_gap_s=stamps[j]-stamps[i], eye_gap_s=eye_gap,
                               marker_error_m=max(rows[i]["marker_error"], rows[j]["marker_error"]))
        # quest_rgbd has already projected measured depth into the RGB camera frame.
        # Use the RGB world registration for that grid. Keep the second estimate for diagnostics.
        ots = transforms["rgb"]
        audit["depth_rgb_world_delta_m"] = float(np.linalg.norm(ots[:3, 3]-transforms["depth"][:3, 3]))
        audit["depth_rgb_world_delta_deg"] = math.degrees(Rotation.from_matrix(
            ots[:3, :3].T @ transforms["depth"][:3, :3]).magnitude())
        return QuestFramePose(ots, self._workcell_from_ots @ ots, rgb, depth, audit, transforms["depth"])
