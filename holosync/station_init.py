"""Create a station worksheet and verify the registrations used by a physical workcell."""
from contextlib import contextmanager
from copy import deepcopy
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .color_sort_calibration import measurement_template as camera_template
from .color_sort_hardware import CANDIDATE_STATUS, validate_camera_entries, validate_config
from .rizon_registration import load_registration, measurement_template as robot_template
from .workcell_registration import measurement_digest, measurement_template as workcell_template
from .world_reference import validate_ots_reference


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STATION = ROOT / "configs/station.local.json"
INPUT_ERRORS = (ValueError, TypeError, KeyError, OSError, OverflowError)


def read_json(path):
    data = Path(path).read_text(encoding="utf-8-sig")
    result = json.loads(data)
    if not isinstance(result, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return result


def resolve_file(base_dir, value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Fill the local file path")
    return (Path(base_dir) / value).resolve()


def read_measurement(path):
    """Return a filled worksheet; a missing file or untouched worksheet can coexist with imported reports."""
    if not path.is_file():
        return None
    data = read_json(path)
    rows = data.get("points")
    if isinstance(rows, list) and all(isinstance(row, dict) and not any(
            row.get(key) for key in ("workcell", "camera", "robot", "ots")) for row in rows):
        return None
    return data


def _check_measurement(station, base_dir, component, digest, sensor_id=None):
    sources = station.get("measurements", {})
    if not isinstance(sources, dict):
        raise ValueError("measurements must contain worksheet paths")
    source = sources.get(component)
    if sensor_id is not None and source is not None:
        if not isinstance(source, dict):
            raise ValueError("measurements.cameras must map sensor IDs to worksheet paths")
        source = source.get(sensor_id)
    if source is not None and source != "":
        data = read_measurement(resolve_file(base_dir, source))
        if data is not None and measurement_digest(data) != digest:
            raise ValueError("Filled worksheet differs from the accepted report. Check the measurements and run --apply.")


def _required(data, key):
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Fill {key} with the measured installation identity")
    return value


def parse_worlds(values):
    """Read operator-confirmed current headset worlds supplied for this run."""
    worlds = {}
    for value in values or []:
        device, sep, world = value.partition("=")
        device, world = device.strip(), world.strip()
        if not sep or not device or not world or "=" in world or device in worlds:
            raise ValueError("--world needs one unique DEVICE_ID=WORLD_ID per headset")
        worlds[device] = world
    return worlds


def write_json(path, value, *, replace=False):
    """Install a complete JSON document. New worksheets never replace existing measurements."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        if replace:
            os.replace(temporary, path)
        else:
            os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def station_edit(path):
    """Serialize CLI writers on Windows and Linux; process exit releases the OS lock."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(path.name + ".lock")
    with lock_path.open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError(f"Another init is updating {path}, retry after it finishes") from exc
        yield


def create_station(path):
    path = Path(path).resolve()
    if path.exists():
        raise FileExistsError(f"Station already exists: {path}. Run init without --create.")
    hardware_path = path.parent / "color_sort_hardware.local.json"
    if path == hardware_path:
        raise ValueError("Station and hardware config require different paths")
    hardware = (read_json(hardware_path) if hardware_path.exists() else
                read_json(ROOT / "configs/color_sort_hardware.30mm.example.json"))
    # Custom manifests are self-contained; the standard project keeps large point sets in artifacts.
    folder = Path("../artifacts/ots_registration/station01") if path.parent == ROOT / "configs" else Path("station01")
    camera_paths = {}
    worksheets = {}
    for camera in hardware["cameras"]:
        sensor = _required(camera, "sensor_id")
        if not sensor.isascii() or not all(c.isalnum() or c in "_-" for c in sensor) or sensor in camera_paths:
            raise ValueError(f"Invalid or duplicate sensor_id: {sensor}")
        relative = (folder / (sensor + "_points.json")).as_posix()
        camera_paths[sensor] = relative
        worksheets[relative] = dict(camera_template(), sensor_id=sensor, serial=camera.get("serial") or "")
    measurements = {"workcell": (folder / "workcell_points.json").as_posix(), "cameras": camera_paths,
                    "robot": (folder / "rizon_points.json").as_posix()}
    worksheets[measurements["workcell"]] = dict(workcell_template(), ots_reference_id="")
    worksheets[measurements["robot"]] = robot_template()
    for worksheet in worksheets.values():
        if worksheet["points"]:
            continue
        fields = ("workcell", "ots") if worksheet["target_frame"] == "ots_world" else ("camera", "workcell")
        worksheet["points"] = [
            {"id": f"{prefix}{i:02}", "split": split, fields[0]: [], fields[1]: []}
            for split, prefix, count in (("fit", "F", 6), ("validation", "V", 3))
            for i in range(1, count + 1)
        ]
    if not hardware_path.exists():
        write_json(hardware_path, hardware)
    for name, worksheet in worksheets.items():
        target = resolve_file(path.parent, name)
        if not target.exists():
            write_json(target, worksheet)
    layout_path = path.parent / folder / "aprilgrid_layout.json"
    if not layout_path.exists():
        from tools.prepare_tag_camera_points import layout_template
        write_json(layout_path, layout_template())
    headsets = []
    for label, frame in (("HL2-A", "hl2_spatial_locator"), ("HL2-B", "hl2_spatial_locator"),
                         ("Quest3", "unity_center_eye")):
        headsets.append(dict(label=label, device_id="", pose_frame_id=frame, rigid_body_id=None, mount_id="",
                             extrinsic="", registration="", registration_ots_reference_id=""))
    manifest = {"schema_version": 1, "ots_reference_id": "", "workcell_ots_reference_id": "",
                "hardware_config": hardware_path.name, "measurements": measurements,
                "robot": {"robot_serial": "", "source_frame": "",
                          "registration": (folder / "rizon_ots.json").as_posix()}, "headsets": headsets}
    write_json(path, manifest)
    return manifest


def _check(rows, component, check, next_step):
    try:
        detail = check()
        rows.append(dict(component=component, state="ready", detail=detail, next_step=""))
    except INPUT_ERRORS as exc:
        rows.append(dict(component=component, state="action_required", detail=str(exc), next_step=next_step))


def _finish(rows, hardware_path=None):
    static = [r for r in rows if not (r["component"].startswith("headset/") and r["component"].endswith("/session"))]
    return {"ready": bool(rows) and all(r["state"] == "ready" for r in rows),
            "static_ready": bool(static) and all(r["state"] == "ready" for r in static),
            "hardware_config": str(hardware_path) if hardware_path else None, "checks": rows}


def _workcell(hardware, base_dir, station, station_dir):
    reference = validate_ots_reference(hardware.get("world_reference"), base_dir)
    if not reference["transform_available"]:
        raise ValueError("Missing measured world_reference.workcell_registration_report")
    report = read_json(reference["workcell_registration_report"])
    material = report.get("source_measurements", {})
    reference_id = material.get("ots_reference_id") or station.get("workcell_ots_reference_id")
    if not reference_id or reference_id != _required(station, "ots_reference_id"):
        raise ValueError("Verify the workcell report belongs to this Motive ground/axis revision (ots_reference_id)")
    _check_measurement(station, station_dir, "workcell", report["source_sha256"])
    return reference["workcell_registration_report"]


def _robot(station, base_dir):
    robot = station.get("robot")
    if not isinstance(robot, dict):
        raise ValueError("Configure robot serial, controller frame and registration path")
    path = resolve_file(base_dir, robot.get("registration"))
    report = load_registration(path, robot_serial=_required(robot, "robot_serial"),
                               source_frame=_required(robot, "source_frame"),
                               ots_reference_id=_required(station, "ots_reference_id"))
    _check_measurement(station, base_dir, "robot", report["source_sha256"])
    return str(path)


def _camera(entry, base_dir, station, station_dir, world_reference):
    independent_copy = deepcopy(entry)
    validate_camera_entries([independent_copy], base_dir, world_reference=world_reference)
    calibration = independent_copy["calibration"]
    if calibration["quality_status"] == CANDIDATE_STATUS:
        return (f'{independent_copy["serial"]} | {CANDIDATE_STATUS} active, validated=false | '
                f'{calibration["report_path"]}')
    _check_measurement(station, station_dir, "cameras", independent_copy["calibration"]["source_sha256"],
                       independent_copy["sensor_id"])
    return f'{independent_copy["serial"]} | {independent_copy["calibration"]["report_path"]}'


def _hardware(rows, hardware, hardware_path, station, station_dir):
    base = hardware_path.parent
    _check(rows, "workcell", lambda: _workcell(hardware, base, station, station_dir),
           "Survey workcell/OTS point pairs and run --apply, or link an accepted workcell report.")
    for index, camera in enumerate(hardware.get("cameras") or []):
        sensor_id = camera.get("sensor_id") if isinstance(camera, dict) else None
        _check(rows, f"camera/{sensor_id or index}",
               lambda: _camera(camera, base, station, station_dir, hardware.get("world_reference")),
               "Measure this serial's points and run --apply, or link its validated camera report.")
        if rows[-1]["state"] == "ready":
            rows[-1].update(quality_status=camera["calibration"]["quality_status"],
                            validated=camera["calibration"]["validated"])
    def full_config():
        validate_config(hardware, base)
        return str(hardware_path)

    _check(rows, "hardware_config", full_config,
           "Fill actual table/stack geometry and all participating cameras in the hardware config.")


def _headsets(rows, station, path, current_worlds):
    from .station_headset import check_headset

    headsets = station.get("headsets")
    if not isinstance(headsets, list):
        raise ValueError("headsets must list participating devices; use [] for a camera/robot-only session")
    seen, rigid_bodies = set(), set()
    for index, spec in enumerate(headsets):
        if not isinstance(spec, dict):
            raise ValueError("Each headset must be an object")
        device = spec.get("device_id")
        label = device or spec.get("label") or str(index)
        if device and device in seen:
            raise ValueError(f"Duplicate headset device_id: {device}")
        if device:
            seen.add(device)
        body = spec.get("rigid_body_id")
        if type(body) is int:
            if body in rigid_bodies:
                raise ValueError(f"Multiple headsets use Motive rigid_body_id {body}")
            rigid_bodies.add(body)
        result = check_headset(spec, path.parent, ots_reference_id=station.get("ots_reference_id"),
                               current_world_id=current_worlds.get(device))
        for key, mode in (("mount", "calibrate"), ("session", "register")):
            status = result[key + "_status"]
            state = "world_required" if status == "needs_world" else "action_required"
            if not device:
                action = "Fill the device_id, rigid_body_id and mount_id of this headset or remove its unused slot."
            elif state == "world_required":
                action = f"Read the active app's current world ID and pass --world {device}=WORLD_ID."
            else:
                if status == "needs_calibration":
                    mode = "calibrate"
                action = f"--headset {device} --mode {mode} --capture CAPTURE_DIR --world {device}=WORLD_ID"
            rows.append(dict(component=f"headset/{label}/{key}", state="ready" if status == "ready" else state,
                             detail=result.get(key + "_reason") or result.get("reason") or status,
                             next_step="" if status == "ready" else action))
    unknown = set(current_worlds) - seen
    if unknown:
        raise ValueError("World IDs provided for unknown headset(s): " + ", ".join(sorted(unknown)))


def check_station(path, *, current_worlds=None):
    """Check local evidence. A headset world must come from this invocation, never the manifest."""
    path = Path(path).resolve()
    rows, hardware_path = [], None
    try:
        station = read_json(path)
        if type(station.get("schema_version")) is not int or station["schema_version"] != 1:
            raise ValueError("Unsupported station schema_version")
    except INPUT_ERRORS as exc:
        rows.append(dict(component="station", state="action_required", detail=str(exc),
                         next_step="Run init_station.py --create for a new station or specify the measured station file."))
        return _finish(rows)
    _check(rows, "ots_reference", lambda: _required(station, "ots_reference_id"),
           "Record the actual Motive ground plane and axis revision in ots_reference_id.")
    try:
        hardware_path = resolve_file(path.parent, station.get("hardware_config"))
        _hardware(rows, read_json(hardware_path), hardware_path, station, path.parent)
    except INPUT_ERRORS as exc:
        rows.append(dict(component="hardware_config", state="action_required", detail=str(exc),
                         next_step="Set hardware_config to the measured local hardware configuration."))
    _check(rows, "rizon", lambda: _robot(station, path.parent),
           "Use rizon_vm.py --calibrate-ots then --apply-ots DIR, or measure TCP/OTS pairs and run --apply.")
    try:
        _headsets(rows, station, path, current_worlds or {})
    except INPUT_ERRORS as exc:
        rows.append(dict(component="headsets", state="action_required", detail=str(exc),
                         next_step="Check headset inventory and specify the current world for each active device."))
    return _finish(rows, hardware_path)
