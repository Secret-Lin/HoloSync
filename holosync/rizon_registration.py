"""Offline point registration between a fixed Flexiv controller frame and a named OTS reference."""
import json
from pathlib import Path

import numpy as np

from .spatial import RigidTransform
from .workcell_registration import fit_points_to_ots, measurement_digest


ROBOT_FRAMES = ("rizon_base", "rizon_controller_world")
REFERENCE_FIELDS = ("robot_serial", "tcp_id", "controller_frame_description", "ots_reference_id")
JOINT_SOURCE = "rdk_flange_natnet_static"


def joint_registration(payload):
    from .rizon_handeye import solve
    if (not isinstance(payload, dict) or payload.get("source_kind") != JOINT_SOURCE or
            payload.get("schema_version") != 1 or payload.get("source_frame") != "rizon_base" or
            payload.get("target_frame") != "ots_world" or payload.get("units") != "m" or
            payload.get("quaternion_order") != "xyzw" or payload.get("axes") != "motive_xyz_y_up"):
        raise ValueError("Expected measured flange / OTS pairs in metres, xyzw")
    for field in ("robot_serial", "ots_reference_id", "marker_name", "model_hash"):
        if not isinstance(payload.get(field), str) or not payload[field].strip():
            raise ValueError(f"Missing {field}")
    if type(payload.get("rigid_body_id")) is not int or payload["rigid_body_id"] < 0:
        raise ValueError("Invalid Motive streaming ID")
    rows = payload.get("samples")
    if not isinstance(rows, list) or any(not isinstance(row, dict) or
            row.get("split") != ("fit" if i < 15 else "validation") for i, row in enumerate(rows)):
        raise ValueError("Expected ordered fit and held-out measurements")
    digest = measurement_digest(payload)
    return {**solve(rows), "kind": "rizon_flange_ots_registration", "schema_version": 1,
            "source_kind": JOINT_SOURCE, "source_measurements": payload,
            "source_sha256": digest, "calibration_id": digest, "transform_units": "m",
            **{k: payload[k] for k in ("source_frame", "target_frame", "robot_serial",
               "ots_reference_id", "quaternion_order", "marker_name", "rigid_body_id", "model_hash")}}


def measurement_template():
    return {
        "schema_version": 1, "source_frame": "", "target_frame": "ots_world",
        **{key: "" for key in REFERENCE_FIELDS},
        "robot_units": "m", "ots_units": "m", "robot_handedness": "right", "ots_handedness": "right",
        "source_kind": "measured_points", "independent_validation": False, "measurement_description": "",
        "points": [{"id": f"{split}-{i+1}", "split": split, "robot": [], "ots": []}
                   for split, count in (("fit", 6), ("validation", 3)) for i in range(count)],
        "instructions": [
            "Set source_frame to rizon_base only if the measured TCP is expressed in the physical robot base frame.",
            "For a separately configured fixed controller WORLD use rizon_controller_world and record its definition.",
            "For each row measure the same stationary target with the calibrated robot TCP tip and OTS probe tip.",
            "Enter positions in the declared units. Map OTS positions to project ots_world (right-handed X right, Y up, Z back).",
            "Reserve distinct targets before fitting: at least four noncoplanar fit and three noncollinear validation points.",
            "Record serial, TCP ID, controller frame definition and the Motive ground/axis revision in ots_reference_id.",
        ],
    }


def calibrate_rizon(payload, *, max_rms_mm=5., max_error_mm=10.):
    if isinstance(payload, dict) and payload.get("source_kind") == JOINT_SOURCE:
        return joint_registration(payload)
    if not isinstance(payload, dict) or payload.get("source_frame") not in ROBOT_FRAMES:
        raise ValueError("Set source_frame explicitly to rizon_base or rizon_controller_world")
    for field in REFERENCE_FIELDS:
        if not isinstance(payload.get(field), str) or not payload[field].strip():
            raise ValueError(f"Provide a nonempty {field}")
    report = fit_points_to_ots(payload, source_frame=payload["source_frame"], source_key="robot",
                               max_rms_mm=max_rms_mm, max_error_mm=max_error_mm)
    inverse = RigidTransform(**report["ots_from_robot"]).inverse()
    report.update({key: payload[key] for key in REFERENCE_FIELDS})
    report.update({"kind": "rizon_static_ots_registration", "quaternion_order": "xyzw",
                   "robot_from_ots": {"position": list(inverse.position), "rotation": list(inverse.rotation)}})
    return report


def load_registration(path, *, robot_serial=None, source_frame=None, ots_reference_id=None):
    """Recompute the measured report and return its checked transforms and residuals."""
    report = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(report, dict) or type(report.get("schema_version")) is not int or report["schema_version"] != 1:
        raise ValueError("Unsupported robot registration schema")
    limits = report.get("limits")
    if not isinstance(limits, dict):
        raise ValueError("Expected recorded residual limits")
    expected = calibrate_rizon(report.get("source_measurements"), max_rms_mm=limits.get("max_rms_mm"),
                               max_error_mm=limits.get("max_error_mm"))
    if expected["quality_status"] != "accepted" or report.get("quality_status") != "accepted":
        raise ValueError("Only an accepted measured robot registration can be loaded")
    joint = expected["source_kind"] == JOINT_SOURCE
    fields = ("robot_serial", "ots_reference_id", "marker_name", "rigid_body_id", "model_hash", "limits") if joint else REFERENCE_FIELDS
    for key in ("kind", "source_kind", "calibration_id", "source_sha256", "source_frame", "target_frame",
                "transform_units", "quaternion_order", *fields):
        if report.get(key) != expected[key]:
            raise ValueError(f"Registration field {key} differs from its measurements")
    for name, supplied in (("robot_serial", robot_serial), ("source_frame", source_frame),
                           ("ots_reference_id", ots_reference_id)):
        if supplied is not None and supplied != expected[name]:
            raise ValueError(f"Registration {name} does not match the current installation")
    keys = ["ots_from_robot", "robot_from_ots"]
    if joint:
        keys.append("flange_from_marker")
    for key in keys:
        pose = report.get(key)
        if not isinstance(pose, dict):
            raise ValueError(f"Missing transform {key}")
        for field, size in (("position", 3), ("rotation", 4)):
            raw = pose.get(field)
            if not isinstance(raw, list) or len(raw) != size or not all(type(v) in (int, float) for v in raw):
                raise ValueError(f"Invalid transform {key}.{field}")
            target = expected[key][field]
            same = np.allclose(raw, target, atol=1e-9, rtol=0)
            if field == "rotation":
                same = same or np.allclose(-np.asarray(raw), target, atol=1e-9, rtol=0)
            if not same:
                raise ValueError(f"Stored transform {key}.{field} differs from measured fit")
    return expected
