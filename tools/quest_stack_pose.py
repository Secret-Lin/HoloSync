"""Capture and solve a reusable Quest rigid-body mount, or check its live Motive identity."""
from __future__ import annotations

import argparse
from datetime import datetime
from functools import partial
from ipaddress import IPv4Address
import json
import math
from pathlib import Path
import sys
import time
from uuid import uuid4

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from holosync.ots_calibration import calibrate_capture
from holosync.ots_capture import CaptureFiles, DeviceUdpReceiver
from holosync.headset_local import finite
from holosync.quest_holds import QuestHolds, confirmed_holds
from holosync.quest_stack_pose import (DEFAULT_CONFIG, DEFAULT_LAYOUT, QuestNatNet, QuestStackPose,
                                      _validated_mount)
from holosync.rgb_stack9 import load_layout
from holosync.station_headset import _manifest_path, _read, _text


def active_workcell():
    """Resolve station01 registration for the headset mount only. No task geometry."""
    from holosync.stack9_camera import configuration
    from holosync.station_init import DEFAULT_STATION, read_json, resolve_file, _check_measurement
    from holosync.world_reference import validate_ots_reference

    station = read_json(DEFAULT_STATION)
    hw = resolve_file(DEFAULT_STATION.parent, station["hardware_config"])
    ref = validate_ots_reference(read_json(hw)["world_reference"], hw.parent)
    rig = configuration(frontend_mode="rgb_multiview")["world_reference"]
    if not ref["transform_available"] or ref["calibration_id"] != rig["calibration_id"]:
        raise ValueError("Active station and camera workcell registrations differ")
    report = _read(Path(ref["workcell_registration_report"]))
    world = _text(report["source_measurements"]["ots_reference_id"], "ots_reference_id")
    if world != station["ots_reference_id"] or world != station["workcell_ots_reference_id"]:
        raise ValueError("Active station and measured OTS world revisions differ")
    _check_measurement(station, DEFAULT_STATION.parent, "workcell", ref["calibration_id"])
    return dict(station_id=DEFAULT_CONFIG.parent.name, frame="ots_world", position_units="m",
                world_reference_id=world, calibration_id=ref["calibration_id"])


class QuestCapture(CaptureFiles):
    """Adapt checked, synchronized NatNet and Quest packets to the existing calibration format."""

    def __init__(self, root, metadata):
        super().__init__(root, metadata)
        self.holds = QuestHolds()
        self._pose_times = set()

    def write_device(self, row):
        if (row.get("source_address") != self.metadata["quest_host"]
                or row.get("protocol_version") != 1 or not row.get("device_id")):
            return
        if row.get("type") == "pose":
            if row.get("pose_frame_id") != "unity_center_eye" or row.get("pose_time_semantics") != "query_time_only":
                return
            # Initial tracking acquisition can replace the app's startup world.
            # Preserve all subsequent losses and world changes for rejection.
            if not self.counts["device_poses"] and row.get("tracking_valid") is not True:
                return
            if not finite(row.get("local_time")):
                return
            # An identical UDP timestamp cannot be an independent sample. Do not
            # let a retransmission invalidate the whole run in the offline fit.
            key = (row["device_id"], row.get("session_id"), row.get("world_id"), row["local_time"])
            if key in self._pose_times:
                return
            self._pose_times.add(key)
        elif (row.get("type") != "sync_result" or not self.counts["device_poses"]
              or not all(finite(row.get(k)) for k in ("device_send", "host_receive", "host_send", "device_receive"))):
            return
        super().write_device(row)
        self.holds.feed(row)

    def marker(self, row):
        if "model_geometry" not in self.metadata:
            self.metadata.update(model_geometry=row["model_geometry"], rigid_body_id=row["rigid_body_id"])
        pose = row["pose"]
        observation = dict(position_raw=pose["position"], rotation_xyzw=pose["rotation"],
                           marker_error=row["marker_error"], tracking_valid=True)
        self.write_motive(dict(type="motive_frame", frame_number=row["frame"],
                              host_receive_time=row["host_receive_perf_s"],
                              capture_host_time=row["exposure_perf_s"],
                              camera_mid_exposure_ticks=row["exposure_ticks"],
                              capture_time_source="camera_mid_exposure",
                              rigid_bodies={str(row["rigid_body_id"]): observation}))


def signal_saved(last):
    """Run on the recording loop, never on either sensor callback thread."""
    try:
        import winsound
        for hz in ((880, 1100, 1320) if last else (1100,)):
            winsound.Beep(hz, 160)
    except (ImportError, RuntimeError, OSError):
        print("\a" * (3 if last else 1), end="", flush=True)
        print("PC tone unavailable. Check audio and follow the SAVED count.", flush=True)


def collect_holds(files, receiver, source, target):
    progress = files.holds
    status = 0.
    with (files.root / "confirmed_holds.jsonl").open("x", encoding="utf-8") as log:
        while progress.count < target:
            if receiver.error or not receiver.is_alive():
                raise ValueError(f"Quest pose UDP unavailable: {receiver.error or 'receiver stopped'}")
            now = time.perf_counter()
            saved = progress.poll(source, now)
            if saved:
                log.write(json.dumps(saved, allow_nan=False) + "\n")
                log.flush()
                last = progress.count == target
                action = "Capture complete. Solving..." if last else "Change orientation."
                print(f"SAVED {progress.count}/{target} | {action}", flush=True)
                if not last:
                    signal_saved(False)
                status = now + 3.
                continue
            if now >= status:
                if progress.status.startswith("NatNet receiver stopped"):
                    raise ValueError(progress.status)
                print(f"{progress.count}/{target} | {progress.status} | "
                      f"Quest {files.counts['device_poses']} poses, {files.counts['clock_samples']} sync",
                      flush=True)
                status = now + 3.
            time.sleep(.1)


def capture(args, layout):
    from holosync.stack9_camera import configuration

    task_layout = None if getattr(args, "active_workcell", False) else layout
    ref = configuration(layout=task_layout, frontend_mode="rgb_multiview")["world_reference"]
    if (ref["calibration_id"] != layout["calibration_id"]
            or _read(Path(ref["workcell_registration_report"]))["source_measurements"].get(
                "ots_reference_id") != layout["world_reference_id"]):
        raise ValueError("Active workcell registration and Stack9 OTS reference differ")
    session = args.output.parent / "quest_captures" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    meta = dict(kind="quest_stack_capture", quest_host=str(args.quest_host), station_id=layout["station_id"],
                mount_id=_text(args.mount_id, "mount_id"), body_name=_text(args.body_name, "body_name"),
                ots_reference_id=layout["world_reference_id"], workcell_calibration_id=layout["calibration_id"],
                workcell_registration_report=ref["workcell_registration_report"],
                motive_axis_map="x,y,z", motive_unit_scale_to_m=1., motive_clock_local=True,
                hold_target=args.poses)
    files = QuestCapture(session, meta)
    receiver = DeviceUdpReceiver(files, str(args.bind), args.port)
    print(f"Capture folder: {session}\nQuest UDP {args.bind}:{args.port}, local Motive multicast. "
          f"{args.poses} poses, no timer. Hold still until the PC beeps, then rotate at least 8 deg. "
          "Vary yaw, pitch and roll. Three rising tones end capture. Ctrl+C cancels.", flush=True)
    receiver.start()
    try:
        with QuestNatNet(args.body_name, args.rigid_body_id, record=files.marker) as source:
            collect_holds(files, receiver, source, args.poses)
    finally:
        receiver.stop()
        receiver.join(1.)
        files.close()
    signal_saved(True)
    return session


def solve(session, output, layout):
    meta = _read(session / "session.json")
    if (meta.get("kind") != "quest_stack_capture" or not meta.get("capture_finished_utc")
            or meta.get("station_id") != layout["station_id"]
            or meta.get("ots_reference_id") != layout["world_reference_id"]
            or meta.get("workcell_calibration_id") != layout["calibration_id"]):
        raise ValueError("Need a completed Quest capture in the active Stack9 station reference")
    if "model_geometry" not in meta:
        raise ValueError("No tracked Quest body with valid Motive exposure. Check the name, ID and Loopback.")
    index = session / "devices/index.json"
    if not index.exists() or len(devices := _read(index)) != 1:
        raise ValueError("Need exactly one Quest device. Check Quest host, poseCollectorHost and UDP port.")
    device_id, filename = next(iter(devices.items()))
    with (session / "devices" / filename).open(encoding="utf-8") as stream:
        identities = {(msg.get("session_id"), msg.get("world_id")) for msg in map(json.loads, stream)}
    if len(identities) != 1 or not all(next(iter(identities))):
        raise ValueError("Quest session or local world changed. Repeat with uninterrupted tracking.")
    selector = None
    if "hold_target" in meta:
        with (session / "confirmed_holds.jsonl").open(encoding="utf-8") as stream:
            records = [json.loads(line) for line in stream if line.strip()]
        if len(records) > meta["hold_target"]:
            raise ValueError("Saved pose count exceeds the capture target")
        selector = partial(confirmed_holds, records=records)
    report = calibrate_capture(session, device_id, meta["rigid_body_id"], mount_id=meta["mount_id"],
                               method="stationary", max_clock_rtt_seconds=.05, hold_selector=selector)
    print(f"{report['result']} | {len(report['stationary_holds'])} holds | "
          f"held-out RMS {1000*report['held_out_residuals']['translation_rms_m']:.2f} mm, "
          f"{report['held_out_residuals']['rotation_rms_deg']:.3f} deg\nReport: {report['report_file']}")
    if report["quality"]["status"] != "accepted":
        raise ValueError("Rejected. Configuration unchanged. " + " / ".join(report["quality"]["issues"]))
    spec = {k: meta[k] for k in ("station_id", "ots_reference_id", "workcell_calibration_id", "body_name",
                                 "rigid_body_id", "model_geometry", "mount_id")}
    spec.update(schema_version=1, kind="quest_stack_mount", device_id=device_id,
                pose_frame_id="unity_center_eye", calibration_id=report["calibration_id"],
                extrinsic=_manifest_path(report["extrinsic_file"], output.parent),
                workcell_registration_report=_manifest_path(meta["workcell_registration_report"], output.parent))
    _validated_mount(spec, output.parent, layout)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.name + "." + uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(spec, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(output)
    print(f"Bound {device_id} to {spec['body_name']} ID={spec['rigid_body_id']} | {output}\n"
          "Verify independently against physical targets. No Unity world pose is reused.")
    return spec


def check(args, layout):
    poses = QuestStackPose(args.output, layout)
    print(f"Mount OK | {poses.device_id} | {poses.spec['body_name']} ID={poses.spec['rigid_body_id']}")
    if args.offline:
        return
    with poses:
        end = time.perf_counter() + args.seconds
        while time.perf_counter() < end:
            try:
                rows = poses.source.history(time.perf_counter())
                if len(rows) >= 3:
                    print(f"OTS TRACKED | {poses.diagnostic()} | verified geometry and camera mid-exposure")
                    return
            except ValueError:
                pass
            time.sleep(.05)
        raise ValueError(poses.diagnostic())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    capture_cmd = actions.add_parser("calibrate", help="Record Quest UDP + local Motive and solve the fixed mount")
    capture_cmd.add_argument("--bind", required=True, type=IPv4Address, help="PC address configured as poseCollectorHost")
    capture_cmd.add_argument("--port", type=int, default=42123)
    capture_cmd.add_argument("--quest-host", required=True, type=IPv4Address)
    capture_cmd.add_argument("--body-name", required=True, help="Unique name of the rigid body on this Quest")
    capture_cmd.add_argument("--rigid-body-id", type=int, help="If supplied, require both name and ID")
    capture_cmd.add_argument("--mount-id", required=True, help="Change this after remounting or redefining the body")
    capture_cmd.add_argument("--poses", type=int, default=12, help="Finish after this many confirmed poses (default 12, minimum 8)")
    capture_cmd.add_argument("--seconds", type=float, help=argparse.SUPPRESS)  # Old command lines only
    replay_cmd = actions.add_parser("solve", help="Solve a previously recorded Quest calibration folder offline")
    replay_cmd.add_argument("--session", type=Path, required=True)
    check_cmd = actions.add_parser("check", help="Verify mount and Motive tracking. No Quest UDP port used.")
    check_cmd.add_argument("--offline", action="store_true", help="Verify files only")
    check_cmd.add_argument("--seconds", type=float, default=10.)
    for command in (capture_cmd, replay_cmd, check_cmd):
        source = command.add_mutually_exclusive_group()
        source.add_argument("--layout", type=Path, default=DEFAULT_LAYOUT, help="Station layout JSON")
        source.add_argument("--active-workcell", action="store_true",
                            help="Use the registered station and camera world before S1-S4 are defined")
        command.add_argument("--output", type=Path, default=DEFAULT_CONFIG, help="Mount config, read for check")
    args = parser.parse_args(argv)
    if args.action == "calibrate":
        if args.poses < 8:
            parser.error("--poses must be at least 8")
        if args.seconds is not None:
            print("Ignoring legacy --seconds. Calibration ends by confirmed pose count only.")
    if args.action == "check" and not (math.isfinite(args.seconds) and args.seconds > 0):
        parser.error("--seconds must be finite and positive")
    if hasattr(args, "port") and not 1 <= args.port <= 65535:
        parser.error("Invalid UDP port")
    try:
        layout = active_workcell() if args.active_workcell else load_layout(args.layout)
        if args.action == "check":
            check(args, layout)
        else:
            session = capture(args, layout) if args.action == "calibrate" else args.session
            if args.active_workcell and active_workcell() != layout:
                raise ValueError("Workcell changed during calibration. Configuration unchanged.")
            solve(session, args.output, layout)
        return 0
    except (KeyError, ValueError, OSError, RuntimeError, TypeError) as exc:
        print(f"Quest pose: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Recording stopped. Mount configuration unchanged. Use solve on the saved folder if complete.")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
