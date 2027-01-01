"""Fit measured station worksheets and attach accepted fixed reports to the hardware config."""
from copy import deepcopy
import json
import os
from pathlib import Path

from .color_sort_calibration import calibrate_camera
from .rizon_registration import calibrate_rizon, load_registration
from .station_init import read_json, read_measurement, resolve_file, write_json
from .workcell_registration import calibrate_workcell


def _reference(path, base):
    try:
        return os.path.relpath(path, base)
    except ValueError:  # Separate Windows volumes.
        return str(path)


def _save_report(path, value):
    """A second invocation can adopt the identical completed immutable report."""
    try:
        write_json(path, value)
    except FileExistsError:
        if read_json(path) != value:
            raise ValueError(f"Different report exists at {path}. Choose a new report path.")


def _accepted(report):
    if report["quality_status"] != "accepted":
        raise ValueError(f"{report['quality_status']}, held-out maximum {report['validation']['max_mm']:.2f} mm")


def apply_measurements(path):
    """Resume with whichever components have measurements. Leave rejected bindings intact."""
    path = Path(path).resolve()
    station = read_json(path)
    if type(station.get("schema_version")) is not int or station["schema_version"] != 1:
        raise ValueError("Unsupported station schema")
    directory = path.parent
    inputs = station.get("measurements", {})
    if not isinstance(inputs, dict) or not isinstance(inputs.get("cameras", {}), dict):
        raise ValueError("measurements and measurements.cameras must be objects")
    hw_path = resolve_file(directory, station.get("hardware_config"))
    original = hw_path.read_bytes()
    hardware = json.loads(original.decode("utf-8-sig"))
    if not isinstance(hardware, dict):
        raise ValueError("Invalid hardware config")
    updated = deepcopy(hardware)
    results = {key: [] for key in ("applied", "unchanged", "pending", "errors")}
    reference_id = station.get("ots_reference_id")
    if not isinstance(reference_id, str) or not reference_id.strip():
        raise ValueError("Enter the current Motive reference version in station.ots_reference_id")
    report_dir = directory / (path.stem + ".registrations")

    def fit_workcell(data):
        if data.get("ots_reference_id") != reference_id:
            raise ValueError("Worksheet ots_reference_id must match the measured Motive reference")
        report = calibrate_workcell(data)
        _accepted(report)
        dest = report_dir / ("workcell-" + report["source_sha256"] + ".json")
        registration = updated.setdefault("world_reference", {"mode": "ots", "frame_id": "ots_world"})
        if not isinstance(registration, dict) or registration.get("mode") != "ots" or registration.get("frame_id") != "ots_world":
            raise ValueError("Hardware world_reference must describe ots_world")
        link = _reference(dest, hw_path.parent)
        changed = not dest.exists() or registration.get("workcell_registration_report") != link
        _save_report(dest, report)
        registration["workcell_registration_report"] = link
        return changed

    def fit_camera(sensor, data):
        matches = [camera for camera in updated.get("cameras", [])
                   if isinstance(camera, dict) and camera.get("sensor_id") == sensor]
        if len(matches) != 1:
            raise ValueError(f"Expected one configured camera called {sensor}")
        camera = matches[0]
        if data.get("sensor_id") != sensor or not camera.get("serial") or data.get("serial") != camera["serial"]:
            raise ValueError("Worksheet sensor_id and serial must match the actual configured camera")
        report = calibrate_camera(data)
        _accepted(report)
        dest = report_dir / ("camera-" + report["source_sha256"] + ".json")
        patch = report["camera_config_patch"]
        patch["calibration"]["report_path"] = _reference(dest, hw_path.parent)
        changed = not dest.exists() or any(camera.get(k) != v for k, v in patch.items())
        _save_report(dest, report)
        camera.update(patch)
        return changed

    def fit_robot(data):
        robot = station.get("robot")
        if not isinstance(robot, dict):
            raise ValueError("Configure the Rizon serial, reference frame and registration path")
        identity = {"robot_serial": robot.get("robot_serial"), "source_frame": robot.get("source_frame"),
                    "ots_reference_id": reference_id}
        if any(not value or data.get(key) != value for key, value in identity.items()):
            raise ValueError("Robot worksheet serial, source frame or OTS reference differs from station")
        dest = resolve_file(directory, robot.get("registration"))
        report = calibrate_rizon(data)
        _accepted(report)
        if dest.exists():
            if load_registration(dest, **identity)["source_sha256"] != report["source_sha256"]:
                raise ValueError("A previous Rizon measurement is saved there. Choose a new registration path.")
            return False
        _save_report(dest, report)
        return True

    def apply_one(label, source, fit):
        if not source:
            return
        try:
            data = read_measurement(resolve_file(directory, source))
            status = "pending"
            if data is not None:
                status = "applied" if fit(data) else "unchanged"
            results[status].append(label)
        except (ValueError, TypeError, KeyError, OSError) as exc:
            results["errors"].append(f"{label}: {exc}")

    apply_one("workcell", inputs.get("workcell"), fit_workcell)
    for sensor, source in inputs.get("cameras", {}).items():
        apply_one(sensor, source, lambda data: fit_camera(sensor, data))
    apply_one("rizon", inputs.get("robot"), fit_robot)
    if updated != hardware:
        if hw_path.read_bytes() != original:
            raise ValueError("Hardware config changed during init. Run init again with the current config.")
        write_json(hw_path, updated, replace=True)
    return results


def prepare_camera_tags(station_path, sensor, layout, frames):
    """Fill the configured camera worksheet from captured images. Preserve prior measurements."""
    from tools.prepare_tag_camera_points import prepare_points

    base = Path(station_path).resolve().parent
    station = read_json(station_path)
    hardware = read_json(resolve_file(base, station.get("hardware_config")))
    cameras = [c for c in hardware["cameras"] if c["sensor_id"] == sensor]
    if len(cameras) != 1 or not cameras[0].get("serial"):
        raise ValueError(f"Set the actual hardware serial for camera {sensor}")
    target = resolve_file(base, station["measurements"]["cameras"].get(sensor))
    previous = read_measurement(target)
    measured = prepare_points(read_json(layout), frames, sensor, cameras[0]["serial"])
    if previous is not None:
        if previous != measured:
            raise ValueError(f"Preserving measured file {target}. Select a new worksheet path in station.measurements.cameras.")
    else:
        write_json(target, measured, replace=target.exists())
    return str(target)
