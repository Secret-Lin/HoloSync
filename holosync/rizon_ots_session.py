"""Windows-side recording and explicit station binding for Rizon flange calibration."""
from datetime import datetime
import json
import os
from pathlib import Path
import time
import numpy as np

from .rizon_registration import JOINT_SOURCE, joint_registration, load_registration
from .rizon_model import check_model
from .rizon_geometry import compare_geometry
from .rizon_sampling import StaticPairs, parse_flange, MAX_AGE
from .spatial import RigidTransform
from .station_init import DEFAULT_STATION, read_json, station_edit, write_json
from .workcell_registration import measurement_digest

SERIAL = "Rizon 4-EXAMPLE"
ROOT = Path(__file__).resolve().parents[1] / "artifacts/ots_registration/station01/rizon_handeye"


def timestamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def identity(row, reference):
    if not isinstance(reference, str) or not reference.strip():
        raise ValueError("Set the current Motive reference ID in station.local.json")
    meta = dict(schema_version=1, source_kind=JOINT_SOURCE, source_frame="rizon_base",
                target_frame="ots_world", units="m", quaternion_order="xyzw", axes="motive_xyz_y_up",
                robot_serial=SERIAL, ots_reference_id=reference, marker_name=row["name"],
                rigid_body_id=row["rigid_body_id"], model_hash=row["model_hash"])
    if "model_geometry" in row:
        compare_geometry(row["model_geometry"], row["model_geometry"])
        meta["model_geometry"] = row["model_geometry"]
    return meta


def validate_source(row, meta):
    if row:
        check_model(meta, row)
    return bool(row and row["pose"] is not None and 0 <= time.monotonic()-row["time"] <= MAX_AGE)


def wait_tracked(source, emit, timeout=12.):
    until = time.monotonic() + timeout
    last = 0.
    count, frame = 0, None
    while time.monotonic() < until:
        row = source.latest()
        now = time.monotonic()
        if row and row["pose"] is not None and 0 <= now-row["time"] <= MAX_AGE:
            if frame != row["frame"]:
                count += 1
                frame = row["frame"]
            if count >= 5:
                emit(f"OTS TRACKED {row['name']} ID={row['rigid_body_id']} model={row['model_hash'][:12]} "
                     f"xyz_m={row['pose']['position']}")
                return row
        else:
            count = 0
        if now-last >= 2:
            emit(source.diagnostic())
            last = now
        time.sleep(.02)
    raise ValueError("No fresh tracked Motive body. " + source.diagnostic())


def load_or_create(folder, meta, resume):
    path = folder / "measurements.json"
    if resume:
        source = read_json(path)
        def context(record):
            return {k: v for k, v in record.items() if k not in ("samples", "model_hash", "model_geometry")}
        if context(source) != context(meta):
            raise ValueError("Cannot resume: serial, marker definition or OTS reference changed")
        try:
            check_model(source, dict(meta, name=meta["marker_name"]))
        except ValueError as exc:
            raise ValueError(f"Cannot resume: {exc}") from exc
        rows = source.get("samples")
        if not isinstance(rows, list) or len(rows) >= 20:
            raise ValueError("Session is complete or invalid. Use --solve-ots for a complete set.")
        if any(r["split"] != ("fit" if i < 15 else "validation") for i, r in enumerate(rows)):
            raise ValueError("Unexpected fit/validation order")
        return source
    source = dict(meta, samples=[])
    write_json(path, source)
    return source


def notify_saved():
    if os.name == "nt":
        try:
            import winsound
            # MessageBeep queues the system sound without waiting for playback.
            winsound.MessageBeep()
        except (ImportError, RuntimeError, OSError):
            pass


def rotation_spread(samples):
    matrices = []
    for sample in samples:
        pose = RigidTransform(rotation=sample["base_from_flange"]["rotation"])
        matrices.append([pose.point(axis) for axis in np.eye(3)])
    r = np.array(matrices).transpose(0, 2, 1)
    return np.linalg.svd((r-r.mean(axis=0)).reshape(-1, 3), compute_uv=False)[-1]/np.sqrt(len(r))


class Recorder:
    def __init__(self, source, data, folder, segment, stream, emit):
        self.source, self.data, self.folder = source, data, folder
        self.segment, self.stream, self.emit = segment, stream, emit
        self.window = StaticPairs(data["samples"])
        self.last_status = 0.
        self.lost_since = None
        self.first_time = None

    def tracked(self):
        return validate_source(self.source.latest(), self.data)

    def consume(self, line, received, last_reply):
        row = self.source.latest()
        now = time.monotonic()
        if self.first_time is None:
            self.first_time = now
        packet = parse_flange(line)
        valid = validate_source(row, self.data)
        fresh = last_reply is not None and 0 <= received-last_reply <= .2 and now-received < .1
        saved = None
        if not valid or not packet or not fresh:
            reason = (self.source.diagnostic() if not valid else
                      "Invalid flange" if not packet else "Delayed SSH reply")
            self.window.reset(reason)
            raw = {"host_s": now, "rejected": reason, "line": line, "ots": row}
            if self.lost_since is None:
                self.lost_since = now
        else:
            self.lost_since = None
            seq, stamp, flange = packet
            raw = dict(segment=self.segment, host_s=now, received_s=received, reply_s=received-last_reply,
                       seq=seq, guest_ns=stamp, frame=row["frame"], ots_s=row["time"],
                       tracking_epoch=row.get("tracking_epoch"),
                       base_from_flange=flange, ots_from_marker=row["pose"])
            saved = self.window.add(raw)
        self.stream.write(json.dumps(raw, allow_nan=False, separators=(",", ":")) + "\n")
        count = len(self.window.samples)
        if self.lost_since is not None and now-self.lost_since > 8:
            raise ValueError("No reliable paired data for 8 seconds. " + self.window.status)
        if saved:
            self.stream.flush()
            write_json(self.folder / "measurements.json", self.data, replace=True)
            self.emit(f"SAVED {count:02d}/20 {saved['id']} ({saved['window']['count']} pairs)")
            notify_saved()
            if 4 <= count <= 15 and rotation_spread(self.window.samples) < .09:
                self.emit("LOW ROTATION VARIETY: vary tilt around two different axes, not only translation/yaw.")
            if count == 15:
                fit = self.window.samples
                if (rotation_spread(fit) < .07 or
                        min(rotation_spread(fit[:i]+fit[i+1:]) for i in range(15)) < .035):
                    raise ValueError("Fit poses lack rotation about different axes. Start a NEW set with varied tilts.")
                self.emit("FIT complete. Reserve five different positions and orientations for validation.")
            if count == 20:
                self.emit("All 20 poses saved. Requesting STOP before solving.")
                return True
        elif now-self.last_status > 2:
            remaining = max(0, int(120-(now-self.first_time)))
            self.emit(f"{count:02d}/20 | ~{remaining}s left | {self.window.status}")
            self.last_status = now
        return False


def solve_folder(folder, emit):
    data = read_json(folder / "measurements.json")
    try:
        report = joint_registration(data)
    except ValueError as exc:
        write_json(folder / "solve_error.json", {"error": str(exc)}, replace=True)
        raise
    path = folder / "registration.json"
    if path.exists() and read_json(path).get("source_sha256") != report["source_sha256"]:
        raise ValueError("Registration exists for other measurements; refusing to replace it")
    if not path.exists():
        write_json(path, report)
    emit(f"{report['quality_status'].upper()} | {path}")
    for split in ("fit", "validation"):
        stats = report[split]
        emit(f"{split}: RMS {stats['rms_mm']:.3f} mm, max {stats['max_mm']:.3f} mm, "
             f"rotation RMS {stats['rotation_rms_deg']:.3f} deg")
    for reason in report["reasons"]:
        emit(reason)
    if report["quality_status"] != "accepted":
        emit("Rejected. Existing station registration unchanged.")
        return 2
    emit(f'Not activated. To bind this report: .\\.venv\\Scripts\\python.exe tools\\rizon_vm.py --apply-ots "{folder}"')
    return 0


def apply_folder(folder, station_path=DEFAULT_STATION):
    """Only change the Rizon binding. No camera recalibration or robot commands."""
    folder = Path(folder).resolve()
    station_path = Path(station_path).resolve()
    with station_edit(station_path):
        original = station_path.read_bytes()
        station = read_json(station_path)
        robot = station["robot"]
        if robot.get("robot_serial") not in (None, "", SERIAL):
            raise ValueError("Station has another robot serial")
        ref = station.get("ots_reference_id")
        if not ref:
            raise ValueError("Missing station OTS reference")
        report = load_registration(folder / "registration.json", robot_serial=SERIAL,
                                   source_frame="rizon_base", ots_reference_id=ref)
        measured = read_json(folder / "measurements.json")
        if report["source_kind"] != JOINT_SOURCE or measurement_digest(measured) != report["source_sha256"]:
            raise ValueError("Expected the unchanged measured joint calibration")
        store = station_path.parent / (station_path.stem + ".registrations")
        prefix = "rizon-" + report["source_sha256"]
        for suffix, payload in (("-observations", measured), ("", report)):
            dest = store / (prefix + suffix + ".json")
            if dest.exists():
                if read_json(dest) != payload:
                    raise ValueError(f"Immutable registration differs: {dest}")
            else:
                write_json(dest, payload)
            link = os.path.relpath(dest, station_path.parent)
            if suffix:
                station["measurements"]["robot"] = link
            else:
                robot.update(robot_serial=SERIAL, source_frame="rizon_base", registration=link)
        if original != station_path.read_bytes():
            raise ValueError("Station edited concurrently")
        if read_json(station_path) != station:
            backup = folder / ("station_before_" + timestamp() + ".json")
            backup.write_bytes(original)
            write_json(station_path, station, replace=True)
        return dest
