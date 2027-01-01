"""Offline, held-out-checked depth-optical to Z-up workcell calibration.

Inputs are measured corresponding 3-D points, not cube detections or Unity
poses. No similarity scale is estimated and no device is opened by this module.
"""
from copy import deepcopy
import hashlib
import json
import math

import numpy as np
from scipy.spatial.transform import Rotation


class CameraCalibrationError(ValueError):
    pass


def measurement_template():
    """Deliberately incomplete: a template can never count as measurements."""
    return {
        "schema_version": 1, "sensor_id": "realsense-1", "serial": "",
        "source_frame": "realsense_depth_optical", "target_frame": "workcell_z_up",
        "camera_units": "m", "workcell_units": "m",
        "source_kind": "measured_points", "measurement_description": "",
        "independent_validation": False,
        "points": [],
        "instructions": [
            "Each point: {id, split: fit|validation, camera: [x,y,z], workcell: [x,y,z]}.",
            "Measure at least 4 noncoplanar fit targets spanning the workspace, including different heights.",
            "Reserve at least 3 separate noncollinear validation targets before fitting; do not tune on them.",
            "camera is raw RealSense DEPTH optical coordinates: x right, y down, z forward.",
            "workcell_z_up is a surveyed right-handed frame, XY table plane, Z up; it is not ots_world (Y up).",
            "Record serial, mount/measurement method, units, and independent-validation declaration.",
        ],
    }


def _text(payload, key):
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise CameraCalibrationError(f"{key} must be a nonempty string")
    return value.strip()


def _point(value, label, scale):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise CameraCalibrationError(f"{label} must contain 3 finite coordinates")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in value):
        raise CameraCalibrationError(f"{label} must contain numeric coordinates")
    point = np.asarray(value, dtype=float) * scale
    if not np.isfinite(point).all() or np.max(np.abs(point)) > 20:
        raise CameraCalibrationError(f"{label} is nonfinite or outside the 20 m workcell bound; check units")
    return point


def _geometry(points, label, full_rank):
    centered = points - points.mean(axis=0)
    singular = np.linalg.svd(centered, compute_uv=False) / math.sqrt(len(points))
    if singular[0] < .025:
        raise CameraCalibrationError(f"{label} must span the workcell (principal RMS spread >= 25 mm)")
    required = 2 if full_rank else 1
    if singular[required] < .005 or singular[required] / singular[0] < .02:
        kind = "noncoplanar" if full_rank else "noncollinear"
        raise CameraCalibrationError(f"{label} needs {kind} measured targets with >= 5 mm RMS spread")
    return singular.tolist()


def _errors(predicted, target, ids):
    distances = np.linalg.norm(predicted - target, axis=1)
    return {
        "count": len(ids), "rms_mm": float(np.sqrt(np.mean(distances ** 2)) * 1000),
        "max_mm": float(np.max(distances) * 1000),
        "per_point_mm": {point_id: float(error * 1000) for point_id, error in zip(ids, distances)},
    }


def calibrate_camera(payload, *, max_rms_mm=5.0, max_error_mm=10.0):
    """Return candidate + explicit quality; rejected candidates are never deployable.

    ``accepted`` means the declared measurements passed the specified checks;
    it does not authenticate their provenance or establish absolute accuracy.
    Validation points never contribute to the fitted transform.
    """
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise CameraCalibrationError("expected schema_version 1 object")
    for threshold in (max_rms_mm, max_error_mm):
        if isinstance(threshold, bool) or not math.isfinite(threshold) or threshold <= 0:
            raise CameraCalibrationError("error limits must be finite and positive")
    if payload.get("source_frame") != "realsense_depth_optical":
        raise CameraCalibrationError("source_frame must be realsense_depth_optical (raw depth frame)")
    if payload.get("target_frame") != "workcell_z_up":
        raise CameraCalibrationError("target_frame must be workcell_z_up; do not substitute Y-up ots_world")
    sensor_id, serial = _text(payload, "sensor_id"), _text(payload, "serial")
    description = _text(payload, "measurement_description")
    source_kind = payload.get("source_kind")
    if source_kind not in ("measured_points", "synthetic_test"):
        raise CameraCalibrationError("source_kind must be measured_points or synthetic_test")
    if payload.get("independent_validation") is not True:
        raise CameraCalibrationError("declare independent_validation only after reserving independent targets")
    units = {"m": 1., "mm": .001}
    try:
        camera_scale, workcell_scale = units[payload["camera_units"]], units[payload["workcell_units"]]
    except (KeyError, TypeError) as exc:
        raise CameraCalibrationError("camera_units and workcell_units must explicitly be m or mm") from exc
    rows = payload.get("points")
    if not isinstance(rows, list):
        raise CameraCalibrationError("points must be a list")
    points = {"fit": [], "validation": []}
    ids, cameras, targets = set(), [], []
    for row in rows:
        if not isinstance(row, dict) or row.get("split") not in points:
            raise CameraCalibrationError("each point needs split fit or validation")
        point_id = _text(row, "id")
        if point_id in ids:
            raise CameraCalibrationError("point IDs must be unique across fit and validation")
        ids.add(point_id)
        camera = _point(row.get("camera"), f"{point_id}.camera", camera_scale)
        target = _point(row.get("workcell"), f"{point_id}.workcell", workcell_scale)
        if camera[2] <= 0:
            raise CameraCalibrationError("raw depth optical points require positive forward depth")
        if any(np.linalg.norm(camera - previous) < 1e-5 for previous in cameras) or any(
                np.linalg.norm(target - previous) < 1e-5 for previous in targets):
            raise CameraCalibrationError("duplicate target locations are not independent calibration points")
        cameras.append(camera)
        targets.append(target)
        points[row["split"]].append((point_id, camera, target))
    if len(points["fit"]) < 4 or len(points["validation"]) < 3:
        raise CameraCalibrationError("need >= 4 fit points and >= 3 independently reserved validation points")
    fit_ids, src, dst = zip(*points["fit"])
    val_ids, val_src, val_dst = zip(*points["validation"])
    src, dst, val_src, val_dst = map(np.asarray, (src, dst, val_src, val_dst))
    method = payload.get("calibration_method", "depth_point_pairs")
    if method not in ("apriltag_planar_pnp", "depth_point_pairs"):
        raise CameraCalibrationError("Unsupported camera calibration method")
    planar = method == "apriltag_planar_pnp"
    geometry = {
        "fit_camera_rms_spread_m": _geometry(src, "fit camera", not planar),
        "fit_workcell_rms_spread_m": _geometry(dst, "fit workcell", not planar),
        "validation_camera_rms_spread_m": _geometry(val_src, "validation camera", False),
        "validation_workcell_rms_spread_m": _geometry(val_dst, "validation workcell", False),
    }
    distances_src = np.linalg.norm(src[:, None] - src[None, :], axis=2)
    distances_dst = np.linalg.norm(dst[:, None] - dst[None, :], axis=2)
    mask = np.triu(np.ones(distances_src.shape, dtype=bool), 1)
    ratio = float(np.median(distances_dst[mask] / distances_src[mask]))
    if not .95 <= ratio <= 1.05:
        raise CameraCalibrationError(f"pair-distance ratio {ratio:.6g} is inconsistent with a rigid transform; check units/correspondences")
    if planar:
        from .planar_camera import solve_board_pose
        rotation, translation, planar_checks = solve_board_pose(
            payload, dst, src, val_dst, max_rms_mm=max_rms_mm, max_error_mm=max_error_mm)
    else:
        a, b = src.mean(axis=0), dst.mean(axis=0)
        u, _, vt = np.linalg.svd((src - a).T @ (dst - b))
        rotation = vt.T @ u.T
        if np.linalg.det(rotation) < 0:
            raise CameraCalibrationError("best orthogonal fit is a reflection; check handedness or correspondence labels")
        translation = b - rotation @ a
    transform = {"position": translation.tolist(), "rotation": Rotation.from_matrix(rotation).as_quat().tolist()}
    fit_error = _errors(src @ rotation.T + translation, dst, fit_ids)
    validation_error = _errors(val_src @ rotation.T + translation, val_dst, val_ids)
    gates = {
        "fit_rms": fit_error["rms_mm"] <= max_rms_mm,
        "fit_max": fit_error["max_mm"] <= max_error_mm,
        "validation_rms": validation_error["rms_mm"] <= max_rms_mm,
        "validation_max": validation_error["max_mm"] <= max_error_mm,
    }
    numerical_passed = all(gates.values())
    accepted = numerical_passed and source_kind == "measured_points"
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False,
                                      separators=(",", ":")).encode("utf-8")).hexdigest()
    status = "accepted" if accepted else "synthetic_test_only" if numerical_passed else "rejected"
    report = {
        "schema_version": 1, "sensor_id": sensor_id, "serial": serial,
        "source_frame": "realsense_depth_optical", "target_frame": "workcell_z_up",
        "source_kind": source_kind, "measurement_description": description,
        "source_sha256": digest, "quality_status": status, "numerical_checks_passed": numerical_passed,
        "T_workcell_camera": transform, "scale_fitted": False, "transform_units": "m",
        "fit": fit_error, "validation": validation_error, "geometry": geometry,
        "fit_pair_distance_ratio": ratio, "gates": gates,
        "limits": {"max_rms_mm": max_rms_mm, "max_error_mm": max_error_mm},
        "independent_validation_declared": True,
        "physical_accuracy_independently_certified": False,
        "notes": ["T_workcell_camera maps raw depth optical points into the surveyed Z-up workcell.",
                  "Only fit points determine the transform; validation points are never refitted.",
                  "Accepted is a numerical gate on user-declared measurements, not proof of their provenance or physical accuracy.",
                  "Mount/camera intrinsics changes invalidate this calibration; OTS and headset registration are separate."]}
    if planar:
        report.update({"calibration_method": method, "planar_checks": planar_checks,
                       "source_measurements": deepcopy(payload)})
    if accepted:
        report["camera_config_patch"] = {
            "sensor_id": sensor_id, "serial": serial, "T_workcell_camera": deepcopy(transform),
            "calibration": {"validated": True, "quality_status": "accepted",
                            "source_sha256": digest, "report_path": None,
                            "source_frame": "realsense_depth_optical", "target_frame": "workcell_z_up"}}
    return report
