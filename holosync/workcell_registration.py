"""Measured workcell-to-OTS rigid registration, separate from headset registration.

No hardware is opened. Accepted means declared point pairs passed numerical
checks, not that their provenance or real-world accuracy has been certified.
"""
from copy import deepcopy
import hashlib
import json
import math
import time

import numpy as np
from scipy.spatial.transform import Rotation


class WorkcellRegistrationError(ValueError):
    pass


def measurement_template():
    return {
        "schema_version": 1, "source_frame": "workcell_z_up", "target_frame": "ots_world",
        "workcell_handedness": "right", "ots_handedness": "right",
        "workcell_units": "m", "ots_units": "m", "source_kind": "measured_points",
        "measurement_description": "", "independent_validation": False, "points": [],
        "instructions": [
            "Each point: {id, split: fit|validation, workcell: [x,y,z], ots: [x,y,z]}.",
            "Measure the SAME physical point in both frames. Include >=4 noncoplanar fit targets and >=3 separate noncollinear validation targets.",
            "Workcell is right-handed with XY in the table plane and Z up; retain its marked origin and axes.",
            "OTS values must already be normalized by the project's NatNet axis mapping to right-handed ots_world: X right, Y up, Z back.",
            "Do not enter raw unmapped Motive values, Unity coordinates, or a rigid-body center in place of a physical marker point.",
            "Reserve validation targets before fitting; record the measurement method and fixed frame references.",
            "This template is intentionally incomplete and cannot produce a deployable registration.",
        ],
    }


def _text(payload, key):
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise WorkcellRegistrationError(f"{key} must be a nonempty string")
    return value.strip()


def _number(value, label, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise WorkcellRegistrationError(f"{label} must be finite numeric data")
    if positive and value <= 0:
        raise WorkcellRegistrationError(f"{label} must be positive")
    return float(value)


def _point(value, label, scale):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise WorkcellRegistrationError(f"{label} needs three coordinates")
    point = np.array([_number(v, label) for v in value]) * scale
    if np.max(np.abs(point)) > 20:
        raise WorkcellRegistrationError(f"{label} exceeds 20 m; check units and frame")
    return point


def _geometry(points, label, full_rank):
    singular = np.linalg.svd(points - points.mean(axis=0), compute_uv=False) / math.sqrt(len(points))
    if singular[0] < .025:
        raise WorkcellRegistrationError(f"{label} must span at least 25 mm principal RMS spread")
    required = 2 if full_rank else 1
    if singular[required] < .005 or singular[required] / singular[0] < .02:
        kind = "noncoplanar" if full_rank else "noncollinear"
        raise WorkcellRegistrationError(f"{label} needs {kind} targets with >=5 mm RMS spread")
    return singular.tolist()


def _errors(predicted, target, ids):
    errors = np.linalg.norm(predicted - target, axis=1) * 1000
    return {"count": len(ids), "rms_mm": float(np.sqrt(np.mean(errors**2))),
            "max_mm": float(np.max(errors)),
            "per_point_mm": {name: float(error) for name, error in zip(ids, errors)}}


def measurement_digest(payload):
    try:
        raw = json.dumps(payload, sort_keys=True, allow_nan=False, separators=(",", ":"))
    except (ValueError, TypeError) as exc:
        raise WorkcellRegistrationError("Measurements must be finite JSON data") from exc
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def calibrate_workcell(payload, *, max_rms_mm=5.0, max_error_mm=10.0):
    report = fit_points_to_ots(payload, source_frame="workcell_z_up", source_key="workcell",
                               max_rms_mm=max_rms_mm, max_error_mm=max_error_mm)
    report["notes"] = [
        "ots_from_workcell maps measured right-handed workcell points into normalized right-handed ots_world.",
        "Only fit points determine the transform. Validation points remain held out.",
        "Accepted is a numerical gate on declared measurements, not proof of provenance or real-world accuracy.",
        "Moving either coordinate frame or changing NatNet axis mapping invalidates this calibration.",
        "Headset registration.json remains separate and must match the current device/local world.",
    ]
    return report


def fit_points_to_ots(payload, *, source_frame, source_key, max_rms_mm, max_error_mm):
    """Fit a declared source frame to OTS from measured, split point pairs in either m or mm."""
    if not isinstance(payload, dict) or type(payload.get("schema_version")) is not int or payload["schema_version"] != 1:
        raise WorkcellRegistrationError("expected schema_version 1 object")
    if payload.get("source_frame") != source_frame or payload.get("target_frame") != "ots_world":
        raise WorkcellRegistrationError(f"require {source_frame} -> ots_world, in that direction")
    if payload.get(f"{source_key}_handedness") != "right" or payload.get("ots_handedness") != "right":
        raise WorkcellRegistrationError("both frames must explicitly be right-handed; normalize raw Motive axes first")
    source_kind = payload.get("source_kind")
    if source_kind not in ("measured_points", "synthetic_test"):
        raise WorkcellRegistrationError("source_kind must be measured_points or synthetic_test")
    description = _text(payload, "measurement_description")
    if payload.get("independent_validation") is not True:
        raise WorkcellRegistrationError("declare independent_validation only after reserving separate targets")
    max_rms_mm = _number(max_rms_mm, "max_rms_mm", positive=True)
    max_error_mm = _number(max_error_mm, "max_error_mm", positive=True)
    units = {"m": 1., "mm": .001}
    try:
        source_scale, target_scale = units[payload[f"{source_key}_units"]], units[payload["ots_units"]]
    except (KeyError, TypeError) as exc:
        raise WorkcellRegistrationError(f"{source_key}_units and ots_units must explicitly be m or mm") from exc
    if not isinstance(payload.get("points"), list):
        raise WorkcellRegistrationError("points must be a list")
    groups = {"fit": [], "validation": []}
    seen_ids, seen_source, seen_target = set(), [], []
    for row in payload["points"]:
        if not isinstance(row, dict) or not isinstance(row.get("split"), str) or row["split"] not in groups:
            raise WorkcellRegistrationError("each point needs split fit or validation")
        name = _text(row, "id")
        if name in seen_ids:
            raise WorkcellRegistrationError("point IDs must be unique across both splits")
        source = _point(row.get(source_key), f"{name}.{source_key}", source_scale)
        target = _point(row.get("ots"), name + ".ots", target_scale)
        if any(np.linalg.norm(source - p) < 1e-5 for p in seen_source) or any(np.linalg.norm(target - p) < 1e-5 for p in seen_target):
            raise WorkcellRegistrationError("duplicate target locations cannot count as independent points")
        seen_ids.add(name)
        seen_source.append(source)
        seen_target.append(target)
        groups[row["split"]].append((name, source, target))
    if len(groups["fit"]) < 4 or len(groups["validation"]) < 3:
        raise WorkcellRegistrationError("need >=4 fit points and >=3 independent validation points")
    fit_ids, source, target = zip(*groups["fit"])
    val_ids, val_source, val_target = zip(*groups["validation"])
    source, target, val_source, val_target = map(np.asarray, (source, target, val_source, val_target))
    geometry = {
        f"fit_{source_key}_rms_spread_m": _geometry(source, f"fit {source_key}", True),
        "fit_ots_rms_spread_m": _geometry(target, "fit OTS", True),
        f"validation_{source_key}_rms_spread_m": _geometry(val_source, f"validation {source_key}", False),
        "validation_ots_rms_spread_m": _geometry(val_target, "validation OTS", False),
    }
    source_distances = np.linalg.norm(source[:, None] - source[None, :], axis=2)
    target_distances = np.linalg.norm(target[:, None] - target[None, :], axis=2)
    mask = np.triu(np.ones(source_distances.shape, dtype=bool), 1)
    ratio = float(np.median(target_distances[mask] / source_distances[mask]))
    if not .95 <= ratio <= 1.05:
        raise WorkcellRegistrationError(f"pair-distance ratio {ratio:.6g} is not rigid; check units/correspondences")
    a, b = source.mean(axis=0), target.mean(axis=0)
    u, _, vt = np.linalg.svd((source - a).T @ (target - b))
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0:
        raise WorkcellRegistrationError("best fit is a reflection; check handedness/correspondences")
    translation = b - rotation @ a
    transform = {"position": translation.tolist(), "rotation": Rotation.from_matrix(rotation).as_quat().tolist()}
    fit = _errors(source @ rotation.T + translation, target, fit_ids)
    validation = _errors(val_source @ rotation.T + translation, val_target, val_ids)
    gates = {"fit_rms": fit["rms_mm"] <= max_rms_mm, "fit_max": fit["max_mm"] <= max_error_mm,
             "validation_rms": validation["rms_mm"] <= max_rms_mm, "validation_max": validation["max_mm"] <= max_error_mm}
    passed = all(gates.values())
    status = "accepted" if passed and source_kind == "measured_points" else "synthetic_test_only" if passed else "rejected"
    digest = measurement_digest(payload)
    return {
        "schema_version": 1, "source_frame": source_frame, "target_frame": "ots_world",
        "source_kind": source_kind, "measurement_description": description,
        "source_sha256": digest, "calibration_id": digest, "source_measurements": deepcopy(payload),
        "quality_status": status, "numerical_checks_passed": passed,
        f"ots_from_{source_key}": transform, "scale_fitted": False, "transform_units": "m",
        "fit": fit, "validation": validation, "geometry": geometry, "fit_pair_distance_ratio": ratio,
        "gates": gates, "limits": {"max_rms_mm": max_rms_mm, "max_error_mm": max_error_mm},
        "physical_accuracy_independently_certified": False,
    }


def revalidate_report(report):
    """Recompute stored measurements; never authorize using an accepted flag alone."""
    if not isinstance(report, dict) or report.get("schema_version") != 1:
        raise WorkcellRegistrationError("expected calibration report schema_version 1")
    payload, limits = report.get("source_measurements"), report.get("limits")
    if not isinstance(limits, dict):
        raise WorkcellRegistrationError("report needs explicit limits and embedded measurements")
    result = calibrate_workcell(payload, max_rms_mm=limits.get("max_rms_mm"), max_error_mm=limits.get("max_error_mm"))
    if report.get("source_sha256") != result["source_sha256"] or report.get("calibration_id") != result["calibration_id"]:
        raise WorkcellRegistrationError("report measurement digest mismatch")
    if report.get("source_frame") != result["source_frame"] or report.get("target_frame") != result["target_frame"]:
        raise WorkcellRegistrationError("report frame mismatch")
    old = report.get("ots_from_workcell")
    if not isinstance(old, dict):
        raise WorkcellRegistrationError("report transform missing")
    try:
        old_p = _point(old.get("position"), "report position", 1)
        q = old.get("rotation")
        if not isinstance(q, list) or len(q) != 4:
            raise WorkcellRegistrationError("report rotation needs four components")
        old_q = np.array([_number(v, "report rotation") for v in q])
        expected_q = np.array(result["ots_from_workcell"]["rotation"])
        rotation_same = min(np.linalg.norm(old_q - expected_q), np.linalg.norm(old_q + expected_q)) < 1e-9
        if not rotation_same or not np.allclose(old_p, result["ots_from_workcell"]["position"], atol=1e-9, rtol=0):
            raise WorkcellRegistrationError("report transform differs from recomputed measurements")
    except (TypeError, ValueError) as exc:
        if isinstance(exc, WorkcellRegistrationError):
            raise
        raise WorkcellRegistrationError("invalid report transform") from exc
    return result


def make_bridge(report, *, session_id, expires_unix_seconds, now=None):
    """Bind a revalidated measured calibration to one backend session and lifetime."""
    result = revalidate_report(report)
    if result["quality_status"] != "accepted":
        raise WorkcellRegistrationError("only accepted measured calibration can produce a device bridge")
    session = _text({"session_id": session_id}, "session_id")
    if session != session_id or len(session) > 256 or any(ord(c) < 32 for c in session):
        raise WorkcellRegistrationError("session_id must be the exact current backend ID, without control characters")
    now = _number(time.time() if now is None else now, "current UTC time", positive=True)
    expires = _number(expires_unix_seconds, "expires_unix_seconds", positive=True)
    if expires <= now:
        raise WorkcellRegistrationError("bridge expiry must be in the future")
    return {
        "schema_version": 1, "source_frame": "workcell_z_up", "target_frame": "ots_world",
        "units": "m", "source": "calibrated", "quality_status": "accepted",
        "calibration_id": result["calibration_id"], "color_sort_session_id": session,
        "expires_unix_seconds": expires, "ots_from_workcell": deepcopy(result["ots_from_workcell"]),
    }
