"""Check reusable headset mounts and per-world files during station initialization."""
import hashlib
import json
import math
import os
from pathlib import Path
import time

from .calibration import parse_axis_map
from .calibration_quality import motive_scale
from .ots_calibration import calibrate_capture, register_capture
from .registration import validate as validate_registration


def _text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing or empty {field}")
    return value


def _read(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def _file(spec, field, base_dir):
    return Path(base_dir) / _text(spec.get(field), field)


def _context(spec):
    frame = spec.get("pose_frame_id")
    if frame not in ("unity_center_eye", "hl2_spatial_locator"):
        raise ValueError("Use the headset's actual pose_frame_id: unity_center_eye or hl2_spatial_locator")
    body = spec.get("rigid_body_id")
    if type(body) is not int or body < 0:
        raise ValueError("Set the Motive rigid_body_id for this headset")
    scale = spec.get("motive_unit_scale_to_m", 1.)
    if type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("motive_unit_scale_to_m must be finite and positive")
    axis = _text(spec.get("motive_axis_map", "x,y,z"), "motive_axis_map")
    parse_axis_map(axis)
    return {
        "device_id": _text(spec.get("device_id"), "device_id"),
        "mount_id": _text(spec.get("mount_id"), "mount_id"), "rigid_body_id": body,
        "pose_frame_id": frame, "motive_axis_map": axis, "motive_unit_scale_to_m": scale,
    }


def _match_context(document, context):
    for field, value in context.items():
        if document.get(field) != value or isinstance(document[field], bool):
            raise ValueError(f"{field} mismatch with station setup")
    if type(document["rigid_body_id"]) is not int:
        raise ValueError("rigid_body_id must be an integer")


def _check_pose(data, field):
    if not isinstance(data, dict):
        raise ValueError(f"Missing rigid transform {field}")
    for key, count in (("position", 3), ("rotation", 4)):
        row = data.get(key)
        if (not isinstance(row, list) or len(row) != count or
                any(type(v) not in (int, float) or not math.isfinite(v) for v in row)):
            raise ValueError(f"Invalid {field}.{key}")
    if abs(math.hypot(*data["rotation"]) - 1) > .001:
        raise ValueError(f"Expected a unit quaternion in {field}")


def _mount(spec, context, base_dir):
    mount = _read(_file(spec, "extrinsic", base_dir))
    _match_context(mount, context)
    if (type(mount.get("schema_version")) is not int or mount["schema_version"] != 1 or
            mount.get("units") != "m" or mount.get("frame_convention") != "protocol_rh" or
            not isinstance(mount.get("quality"), dict) or mount["quality"].get("status") != "accepted"):
        raise ValueError("A quality-accepted metric protocol_rh mount file is required")
    _text(mount.get("calibration_id"), "mount.calibration_id")
    _check_pose(mount.get("device_from_marker"), "device_from_marker")
    return mount


def check_headset(spec, base_dir, *, ots_reference_id, current_world_id=None, now=None):
    """Check on-disk artifacts. Only an independently supplied current W can make a session ready."""
    out = {"device_id": spec.get("device_id"), "mount_status": "needs_calibration",
           "session_status": "needs_calibration", "mount_reason": "", "session_reason": "",
           "registration_world_id": None}
    try:
        context = _context(spec)
        mount = _mount(spec, context, base_dir)
    except (OSError, ValueError, KeyError, TypeError) as error:
        out["mount_reason"] = out["reason"] = str(error)
        out["session_reason"] = "A valid mount is required first"
        return out
    out.update(mount_status="ready", mount_reason="Accepted mount matches device, marker and coordinate conventions")
    try:
        _text(ots_reference_id, "station ots_reference_id")
        path = _file(spec, "registration", base_dir)
        contents = path.read_bytes()
        registration = json.loads(contents.decode("utf-8-sig"))
        if (not isinstance(registration, dict) or type(registration.get("schema_version")) is not int or
                registration.get("source") != "calibrated"):
            raise ValueError("A measured, calibrated registration is required")
        _match_context(registration, context)
        if spec.get("registration_sha256") is not None:
            if spec["registration_sha256"] != hashlib.sha256(contents).hexdigest():
                raise ValueError("Registration file differs from the file bound to this station")
        saved_ref = registration.get("ots_reference_id", spec.get("registration_ots_reference_id"))
        if saved_ref != ots_reference_id or spec.get("registration_ots_reference_id", saved_ref) != ots_reference_id:
            raise ValueError("Registration was not associated with the current ots_reference_id")
        if registration.get("calibration_id") != mount["calibration_id"]:
            raise ValueError("Registration was calculated with another mount calibration_id")
        world = _text(registration.get("local_world_id"), "registration.local_world_id")
        out["registration_world_id"] = world
        _check_pose(registration.get("global_from_local"), "global_from_local")
        validate_registration(registration, context["device_id"], world, time.time() if now is None else now)
        if current_world_id is not None and world != _text(current_world_id, "current world"):
            raise ValueError("Registration belongs to another headset world; register this app session")
    except (OSError, ValueError, KeyError, TypeError) as error:
        out.update(session_status="needs_registration", session_reason=str(error), reason=str(error))
        return out
    status = "ready" if current_world_id is not None else "needs_world"
    detail = ("Accepted registration matches the supplied current world" if current_world_id is not None
              else "Confirm the running headset's current world ID to reuse this file")
    out.update(session_status=status, session_reason=detail, reason=detail)
    return out


def _manifest_path(value, base_dir):
    try:
        return os.path.relpath(Path(value).resolve(), Path(base_dir).resolve())
    except ValueError:  # Separate Windows volumes.
        return str(Path(value).resolve())


def apply_headset_capture(spec, base_dir, *, ots_reference_id, session, mode, world_id=None):
    """Solve an explicitly selected offline capture. Return manifest changes only on acceptance."""
    context = _context(spec)
    _text(ots_reference_id, "station ots_reference_id")
    session = Path(session)
    metadata = _read(session / "session.json")
    if metadata.get("ots_reference_id", ots_reference_id) != ots_reference_id:
        raise ValueError("Capture belongs to another OTS frame revision")
    if (metadata.get("motive_axis_map", "x,y,z") != context["motive_axis_map"] or
            motive_scale(metadata) != context["motive_unit_scale_to_m"]):
        raise ValueError("Capture axis map or units differ from station setup")
    args = {"session_path": session, "device_id": context["device_id"], "rigid_body_id": context["rigid_body_id"],
            "world_id": world_id, "mount_id": context["mount_id"]}
    if mode == "calibrate":
        report = calibrate_capture(**args, method="stationary")
    elif mode == "register":
        _mount(spec, context, base_dir)
        report = register_capture(**args, extrinsic_path=_file(spec, "extrinsic", base_dir))
    else:
        raise ValueError("Choose calibrate or register")
    if not report.get("registration_file"):
        raise ValueError(f"{report['result']}: {report['report_file']}")
    path = Path(report["registration_file"])
    changes = {"registration": _manifest_path(path, base_dir), "registration_ots_reference_id": ots_reference_id,
               "registration_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
               "extrinsic": _manifest_path(report["extrinsic_file"], base_dir) if mode == "calibrate" else spec["extrinsic"]}
    # Check the result against the actual requested headset before the caller replaces any paths.
    check = check_headset({**spec, **changes}, base_dir, ots_reference_id=ots_reference_id,
                          current_world_id=report["local_world_id"])
    if check["session_status"] != "ready":
        raise ValueError(f"Generated headset files do not match station setup: {check['reason']}")
    return changes
