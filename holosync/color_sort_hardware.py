"""Real RGB-D acquisition and observation-only hardware workflow service.

The physical robot is not controlled here. Hardware configuration must contain
measured workcell geometry and an explicit calibration for each camera.
"""
from __future__ import annotations

import asyncio
from collections import deque
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import time

import numpy as np
from scipy.spatial.transform import Rotation

from .color_sort import ColorSortBoard, ColorSortError
from .color_sort_rgb import detect_colored_cubes
from .server import CollaborationServer
from .spatial import RigidTransform
from .world_reference import validate_ots_reference, project_snapshot_to_ots


FRAME = "workcell_z_up"
CAMERA_FRAME = "realsense_depth_optical"
CANDIDATE_STATUS = "operator_selected_candidate"


def finite(value, name, minimum=None, maximum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"{name} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite measured number") from exc
    if not math.isfinite(number) or (minimum is not None and number < minimum) or (
            maximum is not None and number > maximum):
        raise ValueError(f"invalid {name}: {value}")
    return number


def validate_config(raw, base_dir=None, *, check_reports=True):
    """Reject placeholders, inconsistent frames and absent calibration evidence."""
    if not isinstance(raw, dict):
        raise ValueError("Hardware configuration must be a JSON object")
    config = deepcopy(raw)
    if config.setdefault("fusion_backend", "research") not in ("holosync", "research"):
        raise ValueError("Unknown fusion backend")
    if config.get("schema_version") != 1 or config.get("frame_id") != FRAME:
        raise ValueError("Hardware config requires schema_version=1 and frame_id=workcell_z_up")
    if config.get("geometry_measured") is not True:
        raise ValueError("Measure cube size and target geometry; geometry_measured must be true")
    if config.get("robot_mode") != "observer_only":
        raise ValueError("This runner supports only robot_mode=observer_only")
    finite(config.get("cube_size_m"), "cube_size_m", .01, .15)
    front = frontend_options(config)
    if front["mode"] == "rgb_multiview" and (
            config["fusion_backend"] != "research" or len(config.get("cameras", [])) < 2):
        raise ValueError("RGB triangulation requires research fusion and at least two calibrated cameras")
    if config.get("measurement_covariance") is not None:
        if config["fusion_backend"] != "research":
            raise ValueError("Measured covariance requires research fusion")
        from .measurement_covariance import CentroidCalibration
        path = Path(config["measurement_covariance"])
        config["measurement_covariance"] = str((Path(base_dir or ".") / path).resolve())
        CentroidCalibration(config, rotation_variance=1.)  # validate binding before opening devices
    if front["mode"] == "rgb_tabletop" and config.get("targets"):
        raise ValueError("rgb_tabletop assumes one layer and cannot verify stack success; use targets={}")
    if not isinstance(config.get("targets"), dict) or (
            set(config["targets"]) != set(ColorSortBoard.COLORS) and
            not (front["mode"] in ("rgb_tabletop", "rgb_multiview") and config["targets"] == {})):
        raise ValueError("All three measured color target stacks are required")
    for color, target in config["targets"].items():
        if not isinstance(target, dict):
            raise ValueError(f"{color} target must be an object")
        if len(target.get("center", [])) != 2:
            raise ValueError(f"{color} target center must contain workcell x/y")
        for val in target["center"]:
            finite(val, "target coordinate", -20, 20)
        finite(target.get("surface_z_m"), "table surface height", -20, 20)
        finite(target.get("xy_tolerance_m"), "target xy tolerance", .001, .05)
        finite(target.get("z_tolerance_m"), "target z tolerance", .001, .02)
        if target["z_tolerance_m"] >= config["cube_size_m"] / 2:
            raise ValueError("Target layer tolerance must be below half the measured cube size")
    target_list = list(config["targets"].values())
    for i, left in enumerate(target_list):
        for right in target_list[i + 1:]:
            if all(abs(left["center"][axis] - right["center"][axis]) <=
                   left["xy_tolerance_m"] + right["xy_tolerance_m"] for axis in (0, 1)):
                raise ValueError("Target classification regions overlap; measure distinct color stack centers")
    validate_camera_entries(config.get("cameras"), base_dir, check_reports=check_reports,
                            world_reference=config.get("world_reference"))
    options = config.setdefault("acquisition", {})
    if not isinstance(options, dict):
        raise ValueError("acquisition must be a configuration object")
    if config["fusion_backend"] == "research":
        options.setdefault("process_hz", 30.)
        options.setdefault("pipelined", True)
        options.setdefault("low_latency", front["mode"] in ("rgbd_robust", "rgbd_supported", "rgb_multiview"))
    for key in ("low_latency", "profile_stages", "shared_process"):
        if type(options.get(key,False)) is not bool:
            raise ValueError(f"acquisition.{key} must be boolean")
    for key, default, lower, upper in (
            ("process_hz", 5., .5, 30.), ("max_camera_skew_s", .035, .001, .1),
            ("max_rgb_depth_skew_s", .035, .001, .1), ("max_frame_age_s", .5, .05, .7),
            ("max_clock_offset_change_s", .02, .001, .1), ("warmup_s", 3., 1., 30.)):
        options[key] = finite(options.get(key, default), key, lower, upper)
    options["save_rgbd"] = options.get("save_rgbd", False)
    if type(options["save_rgbd"]) is not bool:
        raise ValueError("save_rgbd must be boolean")
    if type(options.get("pipelined", False)) is not bool:
        raise ValueError("acquisition.pipelined must be boolean")
    threads = options.get("opencv_threads", 1)
    if type(threads) is not int or not 1 <= threads <= 32:
        raise ValueError("acquisition.opencv_threads must be an integer in [1, 32]")
    config.setdefault("observer_device_ids", ["robot-shadow"])
    if not isinstance(config["observer_device_ids"], list) or any(not isinstance(v, str) for v in config["observer_device_ids"]):
        raise ValueError("observer_device_ids must be a list of strings")
    board_options(config)  # Constructor validates filter, support and time settings.
    config["world_reference"] = validate_ots_reference(config.get("world_reference"), base_dir)
    return config


def _check_selected_camera(camera, base_dir, world_reference):
    """Verify the selected report and its resulting optical-to-OTS chain without certifying it."""
    evidence = camera["calibration"]
    sensor = camera["sensor_id"]
    if evidence.get("validated") is not False:
        raise ValueError(f"{sensor}: an operator-selected candidate must be marked validated=false")
    name = evidence.get("report_path")
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{sensor}: selected candidate requires a report path")
    path = (Path(base_dir or ".") / name).resolve()
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != evidence.get("report_sha256"):
        raise ValueError(f"{sensor}: selected camera report hash mismatch")
    report = json.loads(content.decode("utf-8-sig"))
    reference = validate_ots_reference(world_reference, base_dir)
    if (not isinstance(report, dict) or report.get("schema_version") != 1
            or report.get("quality_status") != CANDIDATE_STATUS or report.get("validated") is not False
            or report.get("source_kind") != "measured_points"
            or report.get("sensor_id") != sensor or report.get("serial") != camera["serial"]
            or report.get("source_frame") != CAMERA_FRAME or report.get("target_frame") != "ots_world"
            or report.get("transform_units") != "m" or not reference["transform_available"]
            or report.get("workcell_calibration_id") != reference["calibration_id"]):
        raise ValueError(f"{sensor}: selected camera identity, frames or measured OTS reference mismatch")
    provenance = report.get("evidence_files")
    if not isinstance(provenance, dict) or not {"pose_measurement", "formal_check"}.issubset(provenance):
        raise ValueError(f"{sensor}: candidate needs its pose measurement and formal registration check")
    for role, source in provenance.items():
        if not isinstance(source, dict) or not isinstance(source.get("path"), str) or not source["path"].strip():
            raise ValueError(f"{sensor}: missing candidate evidence for {role}")
        source_bytes = (path.parent / source["path"]).read_bytes()
        if hashlib.sha256(source_bytes).hexdigest() != source.get("sha256"):
            raise ValueError(f"{sensor}: {role} evidence hash mismatch")
        if role == "pose_measurement":
            observed = json.loads(source_bytes.decode("utf-8-sig"))
            keys = source.get("matrix_keys", ["T_ots_from_depth"])
            if not isinstance(keys, list) or not keys or not all(isinstance(k, str) and k for k in keys):
                raise ValueError(f"{sensor}: invalid matrix path in measured camera report")
            for key in keys:
                observed = observed.get(key) if isinstance(observed, dict) else None
            if observed is None or observed != report.get("T_ots_from_depth"):
                raise ValueError(f"{sensor}: selected matrix differs from its source measurement")
        if role == "formal_check":
            check = json.loads(source_bytes.decode("utf-8-sig"))
            if (not isinstance(check, dict) or check.get("sensor_id", check.get("camera")) != sensor
                    or check.get("serial") != camera["serial"]):
                raise ValueError(f"{sensor}: formal check belongs to a different camera")
    workcell = RigidTransform(**reference["ots_from_workcell"])
    composed = workcell.compose(RigidTransform(**camera["T_workcell_camera"]))
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat(composed.rotation).as_matrix()
    matrix[:3, 3] = composed.position
    measured = np.asarray(report.get("T_ots_from_depth"), dtype=float)
    if measured.shape != (4, 4) or not np.allclose(matrix, measured, atol=1e-8, rtol=0):
        raise ValueError(f"{sensor}: configured pose differs from the selected depth-to-OTS transform")
    evidence["report_path"] = str(path)


def validate_camera_entries(cameras, base_dir=None, *, check_reports=True, world_reference=None):
    """Validate fixed cameras and populate the resolved evidence path on each entry."""
    if not isinstance(cameras, list) or not cameras:
        raise ValueError("Configure at least one actual RGB-D camera")
    sensor_ids, serials = set(), set()
    for camera in cameras:
        if not isinstance(camera, dict):
            raise ValueError("Each configured camera must be an object")
        sensor, serial = camera.get("sensor_id"), camera.get("serial")
        if not isinstance(sensor, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", sensor) or sensor in sensor_ids:
            raise ValueError("Camera sensor_id must be unique and use 1..64 letters, digits, underscores or hyphens")
        if not isinstance(serial, str) or not serial.isdigit() or serial in serials:
            raise ValueError("Fill each actual, unique RealSense serial number")
        if camera.get("driver") != "realsense" or camera.get("camera_frame") != CAMERA_FRAME:
            raise ValueError("This adapter expects driver=realsense and realsense_depth_optical")
        sensor_ids.add(sensor); serials.add(serial)
        for name in ("depth_profile", "color_profile"):
            profile = camera.get(name)
            if not isinstance(profile, list) or len(profile) != 3 or any(type(v) is not int or v <= 0 for v in profile):
                raise ValueError(f"{sensor}: {name} must be [width,height,fps]; exact support checked on device")
        transform = camera.get("T_workcell_camera") or {}
        if not isinstance(transform, dict):
            raise ValueError(f"{sensor}: T_workcell_camera must be an object")
        position = np.asarray(transform.get("position"), dtype=float)
        rotation = np.asarray(transform.get("rotation"), dtype=float)
        if (position.shape != (3,) or rotation.shape != (4,) or not np.isfinite(position).all()
                or not np.isfinite(rotation).all() or abs(np.linalg.norm(rotation) - 1) > .001):
            raise ValueError(f"{sensor}: measured T_workcell_camera with unit xyzw quaternion required")
        evidence = camera.get("calibration", {})
        if not isinstance(evidence, dict):
            raise ValueError(f"{sensor}: camera calibration evidence must be an object")
        if evidence.get("quality_status") == CANDIDATE_STATUS:
            _check_selected_camera(camera, base_dir, world_reference)
            continue
        if evidence.get("validated") is not True or evidence.get("quality_status") != "accepted":
            raise ValueError(f"{sensor}: accepted independent camera calibration required")
        if check_reports:
            if not isinstance(evidence.get("report_path"), str) or not evidence["report_path"].strip():
                raise ValueError(f"{sensor}: calibration report_path is required")
            report_path = Path(evidence["report_path"])
            if not report_path.is_absolute():
                report_path = Path(base_dir or ".") / report_path
            if not report_path.is_file():
                raise ValueError(f"{sensor}: calibration report is missing: {report_path}")
            report = json.loads(report_path.read_text(encoding="utf-8-sig"))
            if not isinstance(report, dict):
                raise ValueError(f"{sensor}: invalid calibration report")
            if report.get("calibration_method") == "apriltag_planar_pnp":
                from .color_sort_calibration import calibrate_camera
                measurements = report.get("source_measurements")
                if not isinstance(measurements, dict) or measurements.get("calibration_method") != "apriltag_planar_pnp":
                    raise ValueError(f"{sensor}: planar camera report lacks its measured optical rays and depth checks")
                checked = calibrate_camera(measurements)
                checked_pose = checked["T_workcell_camera"]
                if (checked["quality_status"] != "accepted" or checked["source_sha256"] != report.get("source_sha256")
                        or not np.allclose(checked_pose["position"], transform["position"], atol=1e-8, rtol=0)
                        or abs(np.dot(checked_pose["rotation"], transform["rotation"])) < 1-1e-9):
                    raise ValueError(f"{sensor}: planar camera pose differs from its independently checked measurements")
            patch = report.get("camera_config_patch", {})
            if (report.get("source_frame") != CAMERA_FRAME or report.get("target_frame") != FRAME
                    or report.get("quality_status") != "accepted" or report.get("source_kind") != "measured_points"
                    or report.get("T_workcell_camera") != transform
                    or evidence.get("source_sha256") != report.get("source_sha256")):
                raise ValueError(f"{sensor}: calibration source, frame, quality or source hash mismatch")
            if patch.get("sensor_id") != sensor or patch.get("serial") != serial:
                raise ValueError(f"{sensor}: calibration report sensor/serial mismatch")
            if patch.get("T_workcell_camera") != transform or patch.get("calibration", {}).get("validated") is not True:
                raise ValueError(f"{sensor}: transform does not match validated calibration report")
            camera["calibration"]["report_path"] = str(report_path.resolve())
            camera["calibration"]["report_sha256"] = hashlib.sha256(report_path.read_bytes()).hexdigest()


def board_options(config):
    allowed = {"quality_threshold", "fusion_radius_m", "association_radius_m", "lost_timeout_s",
               "success_hold_s", "operation_timeout_s", "manual_fail_threshold", "position_filter_captures",
               "scene_max_age_s", "support_history_window_s", "support_xy_tolerance_m"}
    tuning = config.get("fusion", {})
    if not isinstance(tuning, dict):
        raise ValueError("fusion must be a configuration object")
    if set(tuning) - allowed:
        raise ValueError("Unsupported hardware fusion keys: " + str(sorted(set(tuning) - allowed)))
    defaults = dict(quality_threshold=.55, fusion_radius_m=.018, association_radius_m=.12,
                    lost_timeout_s=.75, success_hold_s=.4, operation_timeout_s=60.,
                    manual_fail_threshold=.7, position_filter_captures=5, scene_max_age_s=.75)
    defaults.update(tuning)
    for key, value in defaults.items():
        finite(value, key, 0.)
    for key in ("quality_threshold", "manual_fail_threshold"):
        finite(defaults[key], key, .01, 1.)
    for key in ("fusion_radius_m", "association_radius_m", "lost_timeout_s", "scene_max_age_s",
                "success_hold_s", "operation_timeout_s"):
        finite(defaults[key], key, .0001)
    if defaults["fusion_radius_m"] >= config["cube_size_m"] / 2:
        raise ValueError("fusion_radius_m must be below half the measured cube size")
    result = dict(frame_id=FRAME, targets=config["targets"], cube_size=config["cube_size_m"],
                  expected_camera_ids=[item["sensor_id"] for item in config["cameras"]],
                  cohort_wait_s=.22, **defaults)
    ColorSortBoard(**result)
    return result


class JsonlRecorder:
    def __init__(self, folder, config, *, clock=time.monotonic):
        # Compare event/status times with captures on the acquisition clock.
        # On Windows/Python 3.12, perf_counter and monotonic can have different epochs.
        self.clock = clock
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=False)
        (self.folder / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
        self.stream = (self.folder / "events.jsonl").open("w", encoding="utf-8")
        self.count = 0
        self.status = {"accepted_cohorts": 0, "rejected_cohorts": 0, "last_rejection": None}

    def write(self, kind, **values):
        event_time = self.clock()
        self.stream.write(json.dumps({"event": kind, "host_monotonic_s": event_time, **values},
                                     ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
        self.stream.flush()
        self.count += 1
        if kind == "capture_rejected":
            self.status["rejected_cohorts"] += 1
            self.status["last_rejection"] = values
        elif kind in {"capture_cohort", "rgbd_pair", "rgb_size_estimate"}:
            self.status["accepted_cohorts"] += 1
            self.status["last_capture_monotonic_s"] = values["observed_at_s"]
        elif kind == "backend_snapshot":
            self.status["snapshot"] = values["snapshot"]
        elif kind == "session_stopped":
            self.status["running"] = False
            self.status["snapshot"] = values["final_snapshot"]
        elif kind == "session_started":
            self.status["running"] = True
        if kind in {"backend_snapshot", "session_stopped", "capture_rejected"}:
            self.status["updated_at_monotonic_s"] = event_time
            pending = self.folder / "status.pending.json"
            pending.write_text(json.dumps(self.status, ensure_ascii=False, indent=2), encoding="utf-8")
            # Windows readers briefly hold the destination without FILE_SHARE_DELETE.
            # Retry only the publication; the event has already been recorded once.
            status_path = self.folder / "status.json"
            for delay in (.005, .01, .02, .04, .08, None):
                try:
                    pending.replace(status_path)
                    break
                except OSError as error:
                    if delay is None or getattr(error, "winerror", None) not in {5, 32, 33}:
                        raise
                    time.sleep(delay)

    def close(self):
        self.stream.close()


class HardwareCollaborationServer(CollaborationServer):
    """Session fencing and local-sensor policy only in the hardware entrypoint."""
    def __init__(self, config, recorder):
        super().__init__(color_sort_config=board_options(config))
        self.hardware_config, self.recorder = config, recorder

    def authorize_color_command(self, device, command):
        self.recorder.write("client_command", device_id=device, command=command)
        action = command.get("type")
        if action == "color_sort_snapshot":
            return
        if action == "color_observations":
            raise ColorSortError("Hardware observations may only enter through the calibrated local camera adapter")
        if device in self.hardware_config["observer_device_ids"]:
            raise ColorSortError("This device is a read-only workflow observer")
        if command.get("color_sort_session_id") != self.color_sort.session_id:
            raise ColorSortError("color_sort_session_id is missing or stale; read a new snapshot")
        self.color_sort.poll()
        if action in {"color_operation_start", "color_recover", "color_manual_feedback"}:
            if not self.color_sort.snapshot()["scene_fresh"]:
                raise ColorSortError("Scene observations are unavailable or expired")
        if action == "color_operation_review" and command.get("decision") == "resume":
            if not self.color_sort.snapshot()["scene_fresh"]:
                raise ColorSortError("Cannot resume without fresh observations")

    async def send(self, socket, message):
        if message.get("type") == "color_sort_snapshot":
            message = project_snapshot_to_ots(message, self.hardware_config.get("world_reference"))
        if message.get("type") in {"color_ack", "error"}:
            self.recorder.write("server_message", message=message)
        await super().send(socket, message)

    async def broadcast_color_sort(self):
        self.recorder.write("backend_snapshot", snapshot=self.world_snapshot())
        await super().broadcast_color_sort()

    def world_snapshot(self):
        return project_snapshot_to_ots(self.color_sort.snapshot(), self.hardware_config.get("world_reference"))

    async def watch_tasks(self, interval=.1):
        while True:
            await asyncio.sleep(interval)
            await self.poll_tasks()
            async with self.lock:
                self.color_sort.poll()
                # A heartbeat carries current age even without a changed track.
                await self.broadcast_color_sort()


class ClockDiscontinuityError(RuntimeError):
    pass


class GlobalTimeMapper:
    """SDK global frame clock -> same-host monotonic time; no arrival fallback.

    SDK global time continuously estimates hardware-to-host-clock offset. It
    does not phase-lock cameras and is not itself a hardware synchronization
    accuracy guarantee. Host wall-clock steps invalidate this acquisition run.
    """
    def __init__(self, max_offset_change_s=.02, *, wall=None, monotonic=None):
        self.wall, self.monotonic = wall or time.time, monotonic or time.monotonic
        self.max_offset_change_s = max_offset_change_s
        before = self.monotonic(); epoch = self.wall(); after = self.monotonic()
        self.offset = (before + after) / 2 - epoch

    def map(self, timestamp_ms, domain):
        if domain != "global_time":
            raise ValueError("RealSense frame timestamp is not global_time; no receive-time fallback")
        return self._map_host_epoch_ms(timestamp_ms)

    def _map_host_epoch_ms(self, timestamp_ms):
        before = self.monotonic(); epoch = self.wall(); after = self.monotonic()
        offset = (before + after) / 2 - epoch
        if abs(offset - self.offset) > self.max_offset_change_s:
            raise ClockDiscontinuityError("Host wall-clock changed; restart acquisition to remap timestamps")
        return finite(timestamp_ms, "device timestamp_ms", 0.) / 1000. + self.offset


@dataclass
class CameraFrame:
    sensor_id: str
    observed_at_s: float
    received_at_s: float
    sequence: int
    rgb: np.ndarray | None
    depth: np.ndarray | None
    points_optical: np.ndarray | None
    focal_px: float
    metadata: dict
    native_color_rgb: np.ndarray | None = None


def _sdk_intrinsics(intr):
    return {"width": intr.width, "height": intr.height, "fx": intr.fx, "fy": intr.fy,
            "ppx": intr.ppx, "ppy": intr.ppy, "model": str(intr.model), "coeffs": list(intr.coeffs)}


def projected_rgb(color_rgb, texture_uv, depth_points, depth_to_color_rotation,
                  depth_to_color_translation, occlusion_tolerance_m=.003):
    """Texture depth samples using SDK projection, excluding visible z conflicts."""
    rgb = np.asarray(color_rgb)
    points = np.asarray(depth_points)
    uv = np.asarray(texture_uv)
    if points.ndim != 3 or points.shape[2] != 3 or uv.shape != (*points.shape[:2], 2):
        raise ValueError("Depth points and texture coordinates must be organized arrays")
    height, width = rgb.shape[:2]
    rotation = np.asarray(depth_to_color_rotation)
    translation = np.asarray(depth_to_color_translation)
    if (points.dtype == uv.dtype == np.float32 and rgb.dtype == np.uint8
            and rgb.shape == (height, width, 3) and rotation.shape == (3, 3)
            and translation.shape == (3,) and rotation.dtype == translation.dtype == np.float64
            and 0 < min(height, width, *points.shape[:2]) and max(height, width, *points.shape[:2]) < 32767):
        # SDK arrays. Only the transformed Z coordinate is needed for visibility.
        # The generic path below also handles non-OpenCV formats and larger arrays.
        import cv2
        z = np.einsum("ijk,k->ij", points, rotation[2])
        z += translation[2]
        # A nonfinite XYZ component also makes the dot product nonfinite.
        good = (points[..., 2] > .01) & (z > .01) & np.isfinite(z)
        # inRange includes its endpoints. Use the nearest interior floats to
        # keep the SDK's strict 0 < UV < 1 rule for both channels.
        lo = float(np.nextafter(np.float32(0), np.float32(1)))
        hi = float(np.nextafter(np.float32(1), np.float32(0)))
        good &= cv2.inRange(uv, (lo, lo), (hi, hi)).view(bool)
        xy = cv2.multiply(uv, (width, height, 0, 0))
        xy += .5
        with np.errstate(invalid="ignore"):
            xy = xy.astype(np.int16)
        np.clip(xy[..., 0], 0, width - 1, out=xy[..., 0])
        np.clip(xy[..., 1], 0, height - 1, out=xy[..., 1])
        pixel = np.multiply(xy[..., 1], width, dtype=np.intp)
        pixel += xy[..., 0]
        # Accumulate into a flat Z buffer without gathering two large masked arrays.
        np.copyto(z, np.inf, where=~good)
        nearest = np.full(height * width, np.inf)
        np.minimum.at(nearest, pixel.ravel(), z.ravel())
        good &= z <= nearest[pixel] + occlusion_tolerance_m
        # A negative source column selects OpenCV's zero border for invalid pixels.
        np.copyto(xy[..., 0], -1, where=~good)
        return cv2.remap(rgb, xy, None, cv2.INTER_NEAREST), good
    good = np.all(np.isfinite(uv), axis=2) & np.all(np.isfinite(points), axis=2) & (points[:, :, 2] > .01)
    good &= (uv[:, :, 0] > 0) & (uv[:, :, 0] < 1) & (uv[:, :, 1] > 0) & (uv[:, :, 1] < 1)
    safe_uv = np.where(np.isfinite(uv), uv, 0.)
    x = np.clip((safe_uv[:, :, 0] * width + .5).astype(int), 0, width - 1)
    y = np.clip((safe_uv[:, :, 1] * height + .5).astype(int), 0, height - 1)
    color_points = points @ np.asarray(depth_to_color_rotation).T + depth_to_color_translation
    good &= color_points[:, :, 2] > .01
    nearest = np.full(height * width, np.inf)
    pixel = y * width + x
    np.minimum.at(nearest, pixel[good], color_points[:, :, 2][good])
    good &= color_points[:, :, 2] <= nearest[pixel] + occlusion_tolerance_m
    mapped = rgb[y, x].copy()
    mapped[~good] = 0
    return mapped, good


class RealSenseCamera:
    def __init__(self, spec, acquisition, mapper):
        import pyrealsense2 as rs
        self.rs, self.spec, self.acquisition, self.mapper = rs, spec, acquisition, mapper
        self.pipeline, self.pointcloud = rs.pipeline(), rs.pointcloud()
        self.started = False
        self.last_sequence = -1
        self.last_depth_sequence = -1
        self.last_depth_capture = -math.inf

    def start(self, *, color_only=False):
        rs = self.rs
        cfg = rs.config(); cfg.enable_device(self.spec["serial"])
        for name, stream, fmt in (("depth_profile", rs.stream.depth, rs.format.z16),
                                   ("color_profile", rs.stream.color, rs.format.rgb8)):
            if color_only and name == "depth_profile":
                continue
            width, height, fps = self.spec[name]
            cfg.enable_stream(stream, width, height, fmt, fps)
        wrapper = rs.pipeline_wrapper(self.pipeline)
        resolved = cfg.resolve(wrapper)  # No silent downsampling or profile fallback.
        for sensor in resolved.get_device().query_sensors():
            if sensor.supports(rs.option.global_time_enabled):
                sensor.set_option(rs.option.global_time_enabled, 1.)
        profile = self.pipeline.start(cfg)
        self.started = True
        device = profile.get_device()
        serial = device.get_info(rs.camera_info.serial_number)
        if serial != self.spec["serial"]:
            self.close()
            raise ValueError(f"RealSense requested serial {self.spec['serial']} but opened {serial}")
        if color_only:
            # The saved mount is for the depth imager. Read its factory baseline
            # from a profile on this device without starting the depth stream.
            self.depth_profile = next((p for p in device.first_depth_sensor().get_stream_profiles()
                if p.stream_type() == rs.stream.depth and p.format() == rs.format.z16
                and [p.as_video_stream_profile().width(), p.as_video_stream_profile().height(), p.fps()]
                    == list(self.spec["depth_profile"])), None)
            if self.depth_profile is None:
                self.close()
                raise ValueError("Could not identify the registered depth imager for RGB extrinsics")
        else:
            self.depth_profile = profile.get_stream(rs.stream.depth)
        return {"sensor_id": self.spec["sensor_id"], "serial": serial, "color_only": color_only,
                "name": device.get_info(rs.camera_info.name),
                "firmware": device.get_info(rs.camera_info.firmware_version),
                "depth_profile": self.spec["depth_profile"], "color_profile": self.spec["color_profile"]}

    def read_color(self):
        color = self.pipeline.wait_for_frames(1000).get_color_frame()
        return self._native_color(color, time.monotonic())

    def _native_color(self, color, receive):
        if not color:
            raise ValueError("Missing native RGB frame")
        domain = color.get_frame_timestamp_domain()
        label = "global_time" if domain == self.rs.timestamp_domain.global_time else str(domain)
        captured = self.mapper.map(color.get_timestamp(), label)
        if not -.02 <= receive-captured <= self.acquisition["max_frame_age_s"]:
            raise ValueError("RGB frame timestamp is future or stale")
        sequence = int(color.get_frame_number())
        if sequence <= self.last_sequence:
            raise ValueError("Repeated or out-of-order RGB frame")
        self.last_sequence = sequence
        intr = color.profile.as_video_stream_profile().intrinsics
        extr = self.depth_profile.get_extrinsics_to(color.profile)
        meta = dict(serial=self.spec["serial"], color_frame_number=sequence,
                    color_timestamp_ms=color.get_timestamp(), color_timestamp_domain=label,
                    color_capture_monotonic_s=captured, received_at_s=receive,
                    sdk_color_intrinsics=_sdk_intrinsics(intr),
                    depth_to_color_rotation=np.asarray(extr.rotation).reshape(3,3,order="F").tolist(),
                    depth_to_color_translation_m=list(extr.translation),
                    geometry_source="native RGB pinhole and measured depth-to-color imager transform")
        return CameraFrame(self.spec["sensor_id"], captured, receive, sequence, None, None, None,
                           min(intr.fx, intr.fy), meta, np.asanyarray(color.get_data()).copy())

    def read_color_depth(self):
        """Acquire once. The RGB sequence/clock always drive the multiview path."""
        frames = self.pipeline.wait_for_frames(1000)
        receive = time.monotonic()
        frame = self._native_color(frames.get_color_frame(), receive)
        meta = frame.metadata

        def skip(reason):
            meta["parallel_depth_status"] = reason
            return frame, None

        try:
            depth = frames.get_depth_frame()
            if not depth:
                return skip("missing")
            sequence = int(depth.get_frame_number())
            if sequence <= self.last_depth_sequence:
                return skip("repeated_sequence")
            self.last_depth_sequence = sequence
            if depth.get_frame_timestamp_domain() != self.rs.timestamp_domain.global_time:
                return skip("timestamp_domain")
            stamp = depth.get_timestamp()
            captured = self.mapper.map(stamp, "global_time")
            if not -.02 <= receive-captured <= self.acquisition["max_frame_age_s"]:
                return skip("stale_or_future")
            if captured <= self.last_depth_capture:
                return skip("repeated_timestamp")
            self.last_depth_capture = captured
            skew = abs(frame.observed_at_s-captured)
            if skew > self.acquisition["max_rgb_depth_skew_s"]:
                return skip("skew")
            intr = depth.profile.as_video_stream_profile().intrinsics
            raw = np.asanyarray(depth.get_data())
            units = float(depth.get_units())
            if (raw.dtype != np.uint16 or raw.shape != (intr.height, intr.width)
                    or not math.isfinite(units) or units <= 0):
                return skip("invalid_depth")
            meta.update(depth_frame_number=sequence, depth_timestamp_ms=stamp,
                        depth_timestamp_domain="global_time", depth_capture_monotonic_s=captured,
                        rgb_depth_skew_s=skew, sdk_depth_intrinsics=_sdk_intrinsics(intr),
                        depth_units_m=units, parallel_depth_status="captured")
            # The SDK may reuse the frame as soon as the frameset is released.
            return frame, raw.copy()
        except ClockDiscontinuityError:
            raise
        except (RuntimeError, ValueError, TypeError, AttributeError) as exc:
            meta["parallel_depth_error"] = str(exc)[:160]
            return skip("depth_read_error")

    def read(self, *, include_native_color=False):
        rs = self.rs
        begin = time.perf_counter()
        frames = self.pipeline.wait_for_frames(1000)
        rx = time.perf_counter()
        receive = time.monotonic()
        depth_frame, color_frame = frames.get_depth_frame(), frames.get_color_frame()
        if not depth_frame or not color_frame:
            raise ValueError("Missing RGB or depth frame")
        def timestamp(frame):
            domain = frame.get_frame_timestamp_domain()
            label = "global_time" if domain == rs.timestamp_domain.global_time else str(domain)
            return self.mapper.map(frame.get_timestamp(), label), label
        depth_at, depth_domain = timestamp(depth_frame)
        color_at, color_domain = timestamp(color_frame)
        if abs(depth_at - color_at) > self.acquisition["max_rgb_depth_skew_s"]:
            raise ValueError("RGB/depth SDK frame-time skew exceeds configured limit")
        captured = min(depth_at, color_at)
        if not -.02 <= receive - captured <= self.acquisition["max_frame_age_s"]:
            raise ValueError("SDK frame timestamp is future or stale on the host clock")
        sequence = int(depth_frame.get_frame_number())
        if sequence <= self.last_sequence:
            raise ValueError("Repeated or out-of-order camera frame")
        self.last_sequence = sequence
        intr = depth_frame.profile.as_video_stream_profile().intrinsics
        depth_shape = (intr.height, intr.width)
        cloud_start = time.perf_counter()
        self.pointcloud.map_to(color_frame)
        measured = self.pointcloud.calculate(depth_frame)
        vertices = np.asanyarray(measured.get_vertices()).view(np.float32).reshape(*depth_shape, 3).copy()
        uv = np.asanyarray(measured.get_texture_coordinates()).view(np.float32).reshape(*depth_shape, 2)
        original_rgb = np.asanyarray(color_frame.get_data())
        extr = depth_frame.profile.get_extrinsics_to(color_frame.profile)
        # librealsense stores the rotation column-major; use the same D -> RGB matrix for geometry and export.
        depth_to_color = np.asarray(extr.rotation).reshape(3, 3, order="F")
        proj_start = time.perf_counter()
        accelerated = None
        if self.acquisition.get("low_latency"):
            from .fast_projection import try_projected_rgb
            accelerated = try_projected_rgb(original_rgb, uv, vertices, depth_to_color, extr.translation)
        mapped_rgb, valid = (accelerated if accelerated is not None else
                             projected_rgb(original_rgb, uv, vertices, depth_to_color, extr.translation))
        proj_end = time.perf_counter()
        depth = vertices[:, :, 2].copy()
        depth[~valid] = np.nan
        metadata = {"serial": self.spec["serial"], "depth_timestamp_ms": depth_frame.get_timestamp(),
                    "color_timestamp_ms": color_frame.get_timestamp(), "depth_timestamp_domain": depth_domain,
                    "color_timestamp_domain": color_domain, "depth_capture_monotonic_s": depth_at,
                    "color_capture_monotonic_s": color_at, "received_at_s": receive,
                    "depth_frame_number": sequence, "color_frame_number": int(color_frame.get_frame_number()),
                    "rgb_depth_skew_s": abs(depth_at - color_at),
                    "sdk_depth_intrinsics": _sdk_intrinsics(intr),
                    "valid_colored_depth_samples": int(valid.sum()),
                    "geometry_source": "SDK depth pointcloud; color sampled using SDK depth-to-color projection"}
        if include_native_color:
            color_intr = color_frame.profile.as_video_stream_profile().intrinsics
            if original_rgb.shape != (color_intr.height, color_intr.width, 3) or original_rgb.dtype != np.uint8:
                raise ValueError("RGB8 image does not match its native color profile")
            metadata.update(sdk_color_intrinsics=_sdk_intrinsics(color_intr),
                            depth_to_color_rotation=depth_to_color.tolist(),
                            depth_to_color_translation_m=list(extr.translation))
        frame = CameraFrame(self.spec["sensor_id"], captured, receive, sequence, mapped_rgb, depth, vertices,
                            min(intr.fx, intr.fy), metadata, original_rgb.copy() if include_native_color else None)
        if self.acquisition.get("profile_stages"):
            t = dict(begin=begin, rx=rx, cloud=cloud_start, projection=proj_start, projected=proj_end,
                     native_projection=accelerated is not None)
            for name, source in (("color",color_frame),("depth",depth_frame)):
                key = rs.frame_metadata_value.time_of_arrival
                if source.supports_frame_metadata(key):
                    t[name+"_arrival_ms"] = source.get_frame_metadata(key)
            t["ready"] = time.perf_counter()
            metadata["stage_perf_s"] = t
        return frame

    def close(self):
        if self.started:
            self.pipeline.stop()
            self.started = False


def read_for_frontend(camera, front):
    if front["mode"] in ("rgb_tabletop", "rgb_multiview"):
        return camera.read_color()
    return camera.read(include_native_color=front["mode"] != "rgbd_original")


def full_view_frontend(settings):
    """Use a saved camera setup for a new capture across the full camera view."""
    return {key: value for key, value in settings.items() if key != "bounds_xy_m"}


def frontend_options(config):
    """Configure an anonymous cube detector, optionally with an explicit XY crop."""
    params = config.get("frontend", {})
    if not isinstance(params, dict):
        raise ValueError("frontend must be an object")
    mode = params.get("mode", "rgbd_original")
    parallel_depth = params.get("parallel_depth", False)
    if type(parallel_depth) is not bool or parallel_depth and mode != "rgb_multiview":
        raise ValueError("parallel_depth requires the rgb_multiview frontend and a boolean flag")
    if parallel_depth:
        return dict(mode=mode, parallel_depth=True)
    if mode not in ("rgbd_original", "rgb_tabletop", "rgbd_robust", "rgbd_supported", "rgb_multiview"):
        raise ValueError("Unsupported cube frontend")
    if mode in ("rgbd_original", "rgb_multiview"):
        return {"mode": mode}
    result = dict(mode=mode, support_constraint=mode == "rgbd_supported")
    bounds = params.get("bounds_xy_m")
    if bounds is not None:
        if not isinstance(bounds, (list, tuple)) or len(bounds) != 4:
            raise ValueError("bounds_xy_m requires xmin, ymin, xmax, ymax")
        bounds = [finite(x, "workcell bound", -20, 20) for x in bounds]
        if bounds[0] >= bounds[2] or bounds[1] >= bounds[3]:
            raise ValueError("Inverted or empty XY bounds")
        result["bounds_xy_m"] = bounds
    if params.get("fast_color", config.get("acquisition",{}).get("low_latency", False)):
        result["fast_color"] = True
    if mode in ("rgb_tabletop", "rgbd_supported"):
        result["table_z_m"] = finite(params.get("table_z_m"), "table_z_m", -20, 20)
    return result


def detect_frame(frame, camera, cube_size, frontend=None):
    timer = (getattr(frame, "metadata", None) or {}).get("stage_perf_s")
    if timer is not None:
        timer["detect"] = time.perf_counter()
    result = _detect_frame(frame,camera,cube_size,frontend)
    if timer is not None:
        timer["detected"] = time.perf_counter()
    return result


def _detect_frame(frame, camera, cube_size, frontend=None):
    mode = (frontend or {}).get("mode", "rgbd_original")
    if mode == "rgb_multiview":
        from .cube_multiview import extract_regions
        return extract_regions(frame, camera, cube_size)
    if mode != "rgbd_original":
        options = frontend_options({"frontend": frontend})
        if mode == "rgb_tabletop":
            from .cube_rgb_tabletop import detect_tabletop
            return detect_tabletop(frame, camera, cube_size, options)
        from .cube_rgbd_robust import detect_rgbd
        return detect_rgbd(frame, camera, cube_size, options)
    transform = camera["T_workcell_camera"]
    optical_rotation = Rotation.from_quat(transform["rotation"]).as_matrix()
    optical_to_gl = np.diag([1., -1., -1.])
    return detect_colored_cubes(frame.rgb, frame.depth, frame.focal_px, transform["position"],
                               optical_rotation @ optical_to_gl, cube_size,
                               optical_points_gl=frame.points_optical @ optical_to_gl)


class CaptureCohorts:
    def __init__(self, config):
        self.config = config
        self.last_time = -math.inf
        self.last_sequences = {}

    def prepare(self, frames, now):
        expected = {camera["sensor_id"] for camera in self.config["cameras"]}
        if len(frames) != len(expected) or {frame.sensor_id for frame in frames} != expected:
            raise ValueError("A capture cohort requires one fresh frame from every configured camera")
        times = [finite(frame.observed_at_s, "capture time") for frame in frames]
        observed = min(times)
        options = self.config["acquisition"]
        if max(times) - observed > options["max_camera_skew_s"]:
            raise ValueError("Multi-camera SDK frame-time skew exceeds configured limit")
        if not -.02 <= now - observed <= options["max_frame_age_s"]:
            raise ValueError("Cohort is stale or future at processing time")
        if round(observed, 6) <= self.last_time:
            raise ValueError("Cohort capture time must increase")
        for frame in frames:
            if frame.sequence <= self.last_sequences.get(frame.sensor_id, -1):
                raise ValueError("Cohort cannot reuse a camera frame")
        return observed

    def commit(self, frames, observed):
        self.last_time = round(observed, 6)
        self.last_sequences.update({frame.sensor_id: frame.sequence for frame in frames})


class FramePipeline:
    """Bound the backlog independently for each source. Never reuse a frame."""
    def __init__(self, cameras, front, cube_size, max_skew, recorder):
        self.cameras, self.front, self.cube_size = cameras, front, cube_size
        self.buffers = [deque(maxlen=3) for _ in cameras]
        self.changed = asyncio.Event()
        self.max_skew, self.recorder = max_skew, recorder
        self.stopping = False
        self.tasks = []
        self.dropped = 0
        self.rates = None

    async def _capture(self, camera, pending):
        while not self.stopping:
            try:
                frame = await asyncio.to_thread(read_for_frontend, camera, self.front)
            except ValueError as e:
                self.recorder.write("capture_rejected", failures=[
                    {"sensor_id":camera.spec["sensor_id"],"message":str(e)}])
                continue
            if pending.full():
                pending.get_nowait()
                self.dropped += 1
            pending.put_nowait(frame)

    async def _detect(self, camera, pending, buf):
        while not self.stopping:
            f = await pending.get()
            if f is None:
                return
            try:
                detected = await asyncio.to_thread(detect_frame, f, camera.spec, self.cube_size, self.front)
            except ValueError as e:
                self.recorder.write("capture_rejected", failures=[
                    {"sensor_id":camera.spec["sensor_id"],"message":str(e)}])
                continue
            self.dropped += int(len(buf) == buf.maxlen)
            if "stage_perf_s" in getattr(f, "metadata", {}):
                f.metadata["stage_perf_s"]["buffer"] = time.perf_counter()
            buf.append((f,detected))
            self.changed.set()

    async def _receive(self, camera, buf):
        while not self.stopping:
            result = await asyncio.to_thread(camera.receive)
            if result is None:
                continue
            (kind,payload),drops = result
            self.dropped += drops
            if self.rates is not None:
                sensor = camera.spec["sensor_id"]
                self.rates.receive(sensor, kind, payload, drops)
                self.rates.log(time.monotonic())
            if kind == "rejected":
                self.recorder.write("capture_rejected", failures=[
                    {"sensor_id":camera.spec["sensor_id"],"message":payload}])
                continue
            frame,detected = payload
            # IPC diagnostics stop here, never forwarded as sensor evidence.
            frame.metadata.pop("_camera_perf", None)
            if "stage_perf_s" in frame.metadata:
                frame.metadata["stage_perf_s"]["buffer"] = time.perf_counter()
            self.dropped += int(len(buf) == buf.maxlen)
            if self.rates is not None and len(buf) == buf.maxlen:
                self.rates.sources[sensor]["unmatched"] += 1
            buf.append((frame,detected))
            self.changed.set()

    def start(self):
        self.pending = []
        for camera,buf in zip(self.cameras,self.buffers):
            if hasattr(camera,"receive"):
                task = asyncio.create_task(self._receive(camera,buf))
                task.add_done_callback(lambda _: self.changed.set())
                self.tasks.append(task)
                continue
            pending = asyncio.Queue(maxsize=1)
            self.pending.append(pending)
            for job in (self._capture(camera,pending), self._detect(camera,pending,buf)):
                task = asyncio.create_task(job)
                task.add_done_callback(lambda _: self.changed.set())
                self.tasks.append(task)

    def take(self):
        if not all(self.buffers):
            return None
        # Newest feasible lower endpoint first. For that endpoint take each
        # source's earliest compatible sample, minimizing group skew.
        anchors = sorted({f.observed_at_s for buf in self.buffers for f,_ in buf},reverse=True)
        for anchor in anchors:
            group = []
            for buf in self.buffers:
                index = next((i for i,(f,_) in enumerate(buf)
                              if 0 <= f.observed_at_s-anchor <= self.max_skew),None)
                if index is None:
                    break
                group.append(index)
            if len(group)==len(self.buffers):
                break
        else:
            return None
        selected = []
        for buf,i in zip(self.buffers,group):
            self.dropped += i
            if self.rates is not None:
                self.rates.sources[buf[i][0].sensor_id]["unmatched"] += i
            for _ in range(i):
                buf.popleft()
            selected.append(buf.popleft())
        if self.rates is not None:
            self.rates.paired += 1
        return [v[0] for v in selected], [v[1] for v in selected]

    async def next(self):
        while True:
            for t in self.tasks:
                if t.done():
                    t.result()
                    raise RuntimeError("Camera worker exited")
            group = self.take()
            if group is not None:
                return group
            self.changed.clear()
            await self.changed.wait()

    async def close(self):
        # Finish outstanding SDK reads before closing their devices.
        self.stopping = True
        for pending in self.pending:
            if pending.empty():
                pending.put_nowait(None)
        await asyncio.gather(*self.tasks,return_exceptions=True)
        self.recorder.write("pipeline_stopped", discarded_unpaired_frames=self.dropped)


async def camera_loop(service, config, recorder, *, stop_after_s=None, cohort_stream=None, fusion_after=None):
    front = frontend_options(config)
    multiview = front["mode"] == "rgb_multiview"
    parallel_depth = front.get("parallel_depth", False)
    solver = None
    backend = config.get("fusion_backend", "research")
    if backend == "research":
        from .research_fusion import ResearchFusion
        from .research_workflow import fuse_research_cohort
        if multiview:
            from .cube_multiview import triangulate_views
            from .research_workflow import fuse_triangulated_cohort
        solver = ResearchFusion(config)
        recorder.write("research_started", manifest=solver.manifest)
        print("Original FusionManager/iSAM2 |", solver.manifest["source"], file=cohort_stream, flush=True)
    elif multiview:
        raise ValueError("RGB triangulation requires the research fusion backend")
    elif backend != "holosync":
        raise ValueError("Unknown fusion backend")
    mapper = GlobalTimeMapper(config["acquisition"]["max_clock_offset_change_s"])
    opts = config["acquisition"]
    isolated = (opts.get("low_latency") and opts.get("pipelined") and not opts.get("save_rgbd")
                and not opts.get("shared_process") and front["mode"] in ("rgbd_supported","rgbd_robust","rgb_multiview"))
    if parallel_depth:
        if not isolated or config.get("robot_mode") != "observer_only":
            raise ValueError("Parallel depth requires isolated camera workers in observation mode")
        from .research_workflow import select_rig_measurements
    if isolated:
        from .camera_worker import IsolatedCamera
        cameras = [IsolatedCamera(spec,opts,mapper,front,config["cube_size_m"]) for spec in config["cameras"]]
    else:
        cameras = [RealSenseCamera(spec, opts, mapper) for spec in config["cameras"]]
    cohorts = CaptureCohorts(config)
    sequence = 0
    rejected = 0
    last_notice = -math.inf
    started_at = time.monotonic()
    pipeline = None
    previous_threads = None
    try:
        if "opencv_threads" in config["acquisition"]:
            import cv2
            previous_threads = cv2.getNumThreads()
            cv2.setNumThreads(config["acquisition"]["opencv_threads"])
        for camera in cameras:
            recorder.write("camera_started", **await asyncio.to_thread(
                camera.start, color_only=not parallel_depth and front["mode"] in ("rgb_tabletop", "rgb_multiview")))
        warmup = "Cameras started; warming global timestamps."
        if cohort_stream is None:
            warmup += " No robot motion interface is present."
        print(warmup, file=cohort_stream, flush=True)
        await asyncio.sleep(config["acquisition"]["warmup_s"])
        opts = config["acquisition"]
        if opts.get("pipelined"):
            pipeline = FramePipeline(cameras,front,config["cube_size_m"],opts["max_camera_skew_s"],recorder)
            if isolated and multiview and cohort_stream is not None:
                from .camera_rates import CameraRates
                pipeline.rates = CameraRates(cameras, cohort_stream)
            pipeline.start()
        next_due = time.perf_counter()
        while stop_after_s is None or time.monotonic() - started_at < stop_after_s:
            cycle_start = time.monotonic()
            if pipeline is not None:
                try:
                    result,detections = await asyncio.wait_for(pipeline.next(),timeout=.5)
                    if opts.get("profile_stages"):
                        picked = time.perf_counter()
                        for item in result:
                            if "stage_perf_s" in item.metadata:
                                item.metadata["stage_perf_s"]["picked"] = picked
                except asyncio.TimeoutError:
                    if pipeline.rates is not None:
                        pipeline.rates.group_timeouts += 1
                        pipeline.rates.log(time.monotonic())
                    recorder.write("capture_rejected",reason="No synchronized group within 500 ms")
                    continue
            else:
                result = await asyncio.gather(*(asyncio.to_thread(read_for_frontend, camera, front)
                                                for camera in cameras), return_exceptions=True)
            for frame in result:
                if isinstance(frame, ClockDiscontinuityError):
                    raise frame
            failures = [{"sensor_id": camera.spec["sensor_id"], "message": str(frame)}
                        for camera, frame in zip(cameras, result) if isinstance(frame, BaseException)]
            if failures:
                rejected += 1
                recorder.write("capture_rejected", failures=failures)
                if time.monotonic() - last_notice >= 5:
                    print("Camera frames rejected: " + str(failures), file=cohort_stream, flush=True)
                    if cohort_stream is not None:
                        print("Camera frames rejected | " + ", ".join(f["sensor_id"] for f in failures), flush=True)
                    last_notice = time.monotonic()
            else:
                frames = result
                try:
                    observed = cohorts.prepare(frames, time.monotonic())
                    # During a Stack9 transfer the cameras still record. Report
                    # liveness independently of inference and object visibility.
                    capture_clock = config.get("_stack9_capture_clock")
                    if capture_clock is not None and observed <= time.monotonic():
                        capture_clock.value = observed
                    if pipeline is not None and pipeline.rates is not None:
                        pipeline.rates.accepted(observed)
                    # Workers may already be saving evidence on approach to Home.
                    # A frameset can straddle the cutoff: reject an old RGB group,
                    # but let fresh RGB proceed without any old depth alternatives.
                    cutoff = fusion_after() if fusion_after is not None else -math.inf
                    if not observed > cutoff:
                        continue
                    if parallel_depth and fusion_after is not None and any(
                            f.metadata.get("color_capture_monotonic_s") != f.observed_at_s for f in frames):
                        raise ValueError("Parallel RGB capture time differs from camera metadata")
                    # CPU work is outside the event loop: heartbeats and expiry continue.
                    if pipeline is None:
                        detections = await asyncio.gather(*(asyncio.to_thread(detect_frame, frame, camera.spec,
                                                                             config["cube_size_m"], front)
                                                            for camera, frame in zip(cameras, frames)))
                    if any(len(items) > 128 for items in detections):
                        raise ValueError("Too many anonymous detections in a camera frame")
                    if multiview:
                        regions = {f.sensor_id: items for f, items in zip(frames, detections)}
                        owners = {} if parallel_depth else None
                        plane = config["frontend"].get("table_plane")
                        depth_sensors = None
                        arm_pose, rejected_pairs = None, []
                        if parallel_depth:
                            from .cube_depth_support import consensus_depth_sensors
                            depth_sensors = consensus_depth_sensors(
                                frames, skew=opts["max_camera_skew_s"],
                                earliest=max(cutoff, cohorts.last_time + 1e-6,
                                             time.monotonic() - opts["max_frame_age_s"]))
                            history = config.get("_arm_samples")
                            if history is not None:
                                exposures = [t for f in frames if f.sensor_id in depth_sensors
                                             and any(r.get("emitter_patch") for r in regions[f.sensor_id])
                                             for t in (f.observed_at_s, f.metadata["depth_capture_monotonic_s"])]
                                if exposures:
                                    arm_pose = history.at(min(exposures), opts["max_camera_skew_s"],
                                                          latest=max(exposures))
                        joint = await asyncio.to_thread(triangulate_views, regions, config["cube_size_m"],
                                                        table_plane=plane, owners=owners,
                                                        score_centroid=solver.score_centroid if parallel_depth else None,
                                                        depth_sensors=depth_sensors, arm_pose=arm_pose,
                                                        rejected_pairs=rejected_pairs)
                        if rejected_pairs:
                            review = dict(observed_at_s=observed, pairs=rejected_pairs,
                                          frames={f.sensor_id:dict(rgb_s=f.observed_at_s, seq=f.sequence,
                                              depth_s=f.metadata.get("depth_capture_monotonic_s"))
                                              for f in frames if f.sensor_id in depth_sensors})
                            recorder.write("rgb_pair_rejected", **review)
                            if cohort_stream is not None:
                                print(json.dumps(dict(event="rgb_pair_rejected", **review),
                                                 allow_nan=False), file=cohort_stream)
                        supplements = []
                    cohorts.prepare(frames, time.monotonic())  # Processing cannot refresh age.
                    async with service.lock:
                        if parallel_depth:
                            joint, supplements = select_rig_measurements(
                                service.color_sort, solver, frames, regions, joint, owners, observed,
                                config["cube_size_m"], plane, skew=opts["max_camera_skew_s"],
                                earliest=max(cutoff, cohorts.last_time+1e-6, time.monotonic()-opts["max_frame_age_s"]))
                        observed = cohorts.prepare(frames, time.monotonic())
                        # Selection may have moved the oldest capture back to a
                        # depth exposure. Recheck before committing any factor.
                        if not observed > cutoff or (fusion_after is not None and not observed > fusion_after()):
                            continue
                        cohort_id = sequence + rejected if solver is not None else sequence
                        for frame, detected in zip(frames, detections):
                            if multiview:
                                recorder.write("camera_rgb_regions", cohort=cohort_id, source=frame.metadata,
                                    source_capture_at_s=frame.metadata.get("color_capture_monotonic_s",frame.observed_at_s),
                                    message=dict(sensor_id=frame.sensor_id,
                                    frame_id=FRAME, observed_at_s=observed, regions=detected))
                                continue
                            command = {"sensor_id": frame.sensor_id, "frame_id": FRAME,
                                       "observed_at_s": observed, "detections": detected}
                            if solver is None:
                                service.color_sort.submit_observations("local-calibrated-rig", command)
                            recorder.write("camera_observations", cohort=cohort_id, message=command,
                                           source_capture_at_s=frame.observed_at_s, source=frame.metadata)
                        if multiview:
                            recorder.write("rgb_triangulation", cohort=cohort_id, observed_at_s=observed,
                                           measurements=joint+supplements)
                            await fuse_triangulated_cohort(service.color_sort, solver, frames, joint,
                                observed, cohort_id, recorder, opts["max_frame_age_s"], depth_supplements=supplements)
                        elif solver is not None:
                            await fuse_research_cohort(service.color_sort, solver, frames, detections,
                                observed, cohort_id, recorder, opts["max_frame_age_s"])
                        cohorts.commit(frames, observed)
                        await service.broadcast_color_sort()
                    recorder.write("capture_cohort", cohort=cohort_id, observed_at_s=observed,
                                   maximum_source_skew_s=max(f.observed_at_s for f in frames) - observed,
                                   timestamp_semantics="oldest SDK global frame-time estimate in bounded-skew group; not hardware exposure synchronization")
                    if config["acquisition"]["save_rgbd"]:
                        destination = recorder.folder / "rgbd"
                        destination.mkdir(exist_ok=True)
                        for frame in frames:
                            path = destination / f"{cohort_id:06d}_{frame.sensor_id}.npz"
                            payload = {"observed_at_s": frame.observed_at_s}
                            if frame.depth is not None:
                                payload.update(rgb=frame.rgb, depth_m=frame.depth, points_depth_optical_m=frame.points_optical)
                            if frame.native_color_rgb is not None:
                                payload.update(native_rgb=frame.native_color_rgb, metadata=json.dumps(frame.metadata))
                            await asyncio.to_thread(np.savez_compressed, path, **payload)
                    sequence += 1
                    if sequence == 1 or sequence % 25 == 0:
                        counts = f"; counts={service.color_sort.snapshot()['progress']}" if config["targets"] else ""
                        label = "Multi-view RGB" if multiview else "RGB-D"
                        if parallel_depth:
                            ready = sum(f.metadata.get("parallel_depth_status") == "ready" for f in frames)
                            counts += (f"; parallel depth projected={ready}/{len(frames)}, "
                                       f"selected={len(supplements)}")
                        prefix = f"monotonic_s={time.monotonic():.6f} " if cohort_stream is not None else ""
                        print(f"{prefix}{label} cohorts accepted={sequence}, rejected={rejected}; "
                              f"visible={len(service.color_sort.tracks)}{counts}", file=cohort_stream, flush=True)
                except ValueError as exc:
                    rejected += 1
                    recorder.write("capture_rejected", reason=str(exc),
                                   source_metadata=[frame.metadata for frame in frames])
                    if time.monotonic() - last_notice >= 5:
                        print("Camera cohort rejected: " + str(exc), file=cohort_stream, flush=True)
                        last_notice = time.monotonic()
            if pipeline is None:
                await asyncio.sleep(max(0., 1. / opts["process_hz"] - (time.monotonic() - cycle_start)))
            elif not (opts.get("low_latency") and opts["process_hz"] >= max(
                    c.spec["color_profile"][2] for c in cameras)):
                period = 1. / opts["process_hz"]
                next_due = max(next_due+period, time.perf_counter())
                await asyncio.sleep(max(0.,next_due-time.perf_counter()))
    finally:
        if pipeline is not None:
            await pipeline.close()
        await asyncio.gather(*(asyncio.to_thread(c.close) for c in cameras))
        if pipeline is not None and pipeline.rates is not None:
            pipeline.rates.log(time.monotonic(), final=True)
        if previous_threads is not None:
            cv2.setNumThreads(previous_threads)


def list_realsense_devices():
    """Read-only inventory, including exact supported RGB/depth profiles."""
    import pyrealsense2 as rs
    result = []
    for device in rs.context().query_devices():
        profiles = set()
        for sensor in device.query_sensors():
            for profile in sensor.get_stream_profiles():
                if profile.is_video_stream_profile() and profile.stream_type() in (rs.stream.depth, rs.stream.color):
                    video = profile.as_video_stream_profile()
                    profiles.add((str(profile.stream_type()), str(profile.format()), video.width(), video.height(), profile.fps()))
        result.append({"serial": device.get_info(rs.camera_info.serial_number),
                       "name": device.get_info(rs.camera_info.name),
                       "firmware": device.get_info(rs.camera_info.firmware_version),
                       "usb_type": device.get_info(rs.camera_info.usb_type_descriptor),
                       "profiles": sorted(profiles)})
    return result
