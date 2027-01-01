"""Capture Motive NatNet plus HoloSync head poses, then calibrate offline."""
import argparse
from datetime import datetime
from pathlib import Path
import sys
import threading
import time
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from holosync.ots_capture import (CaptureFiles, DeviceUdpReceiver, capture_natnet,
                                  resolve_motive_clock_local)
from holosync.ots_calibration import calibrate_capture, register_capture, _prepare, _load_device_file


def inspect_command(args):
    import json
    context, pairs, clock, sources, rejected = _prepare(
        args.session, args.device_id, args.rigid_body_id, args.world_id, .1, .25, None, None)
    rows = [r for r in _load_device_file(args.session, args.device_id)
            if r.get('type') == 'pose' and r.get('world_id') == context['local_world_id']]
    stamps = sorted(r['local_time'] for r in rows)
    intervals = [b-a for a, b in zip(stamps, stamps[1:])]
    ready = (len(pairs) >= 6 and context['pose_time_semantics'] in ('target_time', 'sensor_time') and
             sources.get('camera_mid_exposure', 0) == len(pairs) and clock['residual_rms_seconds'] <= .001)
    report = {**context, 'paired_samples': len(pairs), 'pose_rows': len(rows),
              'tracked_pose_rows': sum(r.get('tracking_valid') is True for r in rows),
              'median_pose_interval_ms': median(intervals)*1000 if intervals else None,
              'max_pose_interval_ms': max(intervals)*1000 if intervals else None,
              'clock_fit': clock, 'motive_time_sources': sources, 'rejected_samples': rejected,
              'timing_ready_for_motion': ready, 'physical_accuracy': 'not_evaluated'}
    output = args.session/'diagnostics'/'capture_readiness.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
    print(f'Readiness report: {output.resolve()}')
    return 0


def capture_command(args):
    args.motive_clock_local = resolve_motive_clock_local(
        args.server_ip, args.client_ip, args.motive_clock_local)
    output = args.output or ROOT / "artifacts" / "ots_capture" / datetime.now().strftime("%Y%m%d_%H%M%S")
    output = Path(output)
    metadata = {"schema_version": 1, "capture_mode": "natnet_plus_unity_telemetry",
                "motive_unit_scale_to_m": args.motive_unit_scale, "motive_axis_map": args.motive_axis_map}
    if args.ots_reference_id is not None:
        reference = args.ots_reference_id.strip()
        if not reference:
            raise ValueError("ots-reference-id must name the actual Motive ground-plane revision")
        metadata["ots_reference_id"] = reference
    files = CaptureFiles(output, metadata)
    receiver = DeviceUdpReceiver(files, args.udp_bind, args.udp_port)
    stop_event = threading.Event()
    args.start_monotonic = time.monotonic()
    receiver.start()
    time.sleep(.05)
    if receiver.error:
        files.close()
        raise RuntimeError(f"could not bind device telemetry UDP {args.udp_bind}:{args.udp_port}: {receiver.error}")
    print(f"Capture folder: {output.resolve()}")
    if "ots_reference_id" in metadata:
        print(f"Motive ground-plane reference: {metadata['ots_reference_id']}")
    print(f"Unity telemetry: UDP {args.udp_bind}:{args.udp_port}")
    print("Motive clock mode: " + ("same-PC QPC mapping." if args.motive_clock_local else
                                  "NatNet SDK client/server clock synchronization."))
    try:
        capture_natnet(args, files, stop_event)
    except KeyboardInterrupt:
        print("Stopping capture...")
    finally:
        stop_event.set()
        receiver.stop()
        receiver.join(timeout=1.0)
        files.close()
    print(f"Saved {files.counts['motive_frames']} Motive frames, {files.counts['device_poses']} device poses, "
          f"and {files.counts['clock_samples']} clock samples to {output.resolve()}")


def calibrate_command(args):
    report = calibrate_capture(args.session, args.device_id, args.rigid_body_id,
                               world_id=args.world_id,
                               max_pair_gap_seconds=args.max_pair_gap,
                               max_clock_rtt_seconds=args.max_clock_rtt,
                               motive_axis_map=args.motive_axis_map,
                               motive_unit_scale=args.motive_unit_scale,
                               valid_hours=args.valid_hours, method=args.method, mount_id=args.mount_id,
                               max_translation_m=args.max_fit_mm/1000, max_rotation_deg=args.max_fit_deg)
    print(f"{report['result']}: {report['paired_samples']} paired poses")
    fit = report["fit_residuals"]
    print(f"Solver/residual samples: {fit['solver_samples']}/{fit['residual_samples']}; method={report['method']}")
    print(f"Fit residual: {report['fit_residuals']['translation_rms_m']:.4f} m, "
          f"{report['fit_residuals']['rotation_rms_deg']:.3f} deg")
    print(f"Quality: {report['quality']['status']}; report: {report['report_file']}")
    if report['registration_file']:
        print(f"Registration: {report['registration_file']}")
        print(f"Extrinsic: {report['extrinsic_file']}")
    for issue in report['quality']['issues']:
        print("REJECTED: " + issue)
    for warning in report["warnings"]:
        print("WARNING: " + warning)
    return 3 if report['quality']['status'] == 'rejected' else 0


def register_command(args):
    report = register_capture(args.session, args.device_id, args.rigid_body_id, args.extrinsic,
                              world_id=args.world_id,
                              max_pair_gap_seconds=args.max_pair_gap,
                              max_clock_rtt_seconds=args.max_clock_rtt,
                              motive_axis_map=args.motive_axis_map,
                              motive_unit_scale=args.motive_unit_scale,
                              valid_hours=args.valid_hours, mount_id=args.mount_id,
                              max_translation_m=args.max_fit_mm/1000, max_rotation_deg=args.max_fit_deg)
    spread = report["registration_spread"]
    print(f"{report['result']}: {report['registration_samples']} samples")
    print(f"Session spread: {spread['translation_rms_m']:.4f} m, {spread['rotation_rms_deg']:.3f} deg")
    print(f"Quality: {report['quality']['status']}; report: {report['report_file']}")
    if report['registration_file']:
        print(f"Registration: {report['registration_file']}")
    for issue in report['quality']['issues']:
        print("REJECTED: " + issue)
    for warning in report["warnings"]:
        print("WARNING: " + warning)
    return 3 if report['quality']['status'] == 'rejected' else 0


def main():
    parser = argparse.ArgumentParser(description="Record synchronized NatNet and Unity head poses; solve OTS registration offline.")
    sub = parser.add_subparsers(dest="command", required=True)

    capture = sub.add_parser("capture", help="listen to Motive NatNet and Unity UDP telemetry")
    capture.add_argument("--server-ip", required=True, help="Motive streaming server IP")
    capture.add_argument("--client-ip", required=True, help="PC interface IP used for NatNet")
    capture.add_argument("--unicast", action="store_true", help="use NatNet unicast instead of multicast")
    capture.add_argument("--output", type=Path, help="capture folder; defaults to artifacts/ots_capture/<timestamp>")
    capture.add_argument("--ots-reference-id", help="record this station's current Motive ground-plane revision in session.json")
    capture.add_argument("--udp-bind", default="0.0.0.0", help="local bind address for headset pose packets")
    capture.add_argument("--udp-port", type=int, default=42123, help="local UDP port for headset pose packets")
    capture.add_argument("--seconds", type=float, help="stop automatically after this many seconds")
    capture.add_argument("--motive-unit-scale", type=float, default=1.0,
                         help="scale raw NatNet positions to metres (default 1; verify Motive units)")
    capture.add_argument("--motive-axis-map", default="x,y,z",
                         help="protocol x,y,z axes expressed as signed Motive axes, e.g. x,y,-z")
    capture.add_argument("--motive-tick-frequency", type=float,
                         help="override Windows high-resolution tick frequency")
    capture.add_argument("--motive-clock-local", action=argparse.BooleanOptionalAction, default=None,
                         help="force same-PC QPC mapping; remote Motive/client IPs default to NatNet SDK synchronization")
    capture.add_argument("--natnet-clock-bridge", type=Path,
                         help="path to native NatNet SDK clock bridge (default: tools/natnet_clock_bridge.exe)")
    capture.set_defaults(handler=capture_command)

    inspect = sub.add_parser('inspect', help='check pose frame, actual time semantics, overlap and clock fit before calibration')
    inspect.add_argument('--session', required=True, type=Path)
    inspect.add_argument('--device-id', required=True)
    inspect.add_argument('--rigid-body-id', required=True, type=int)
    inspect.add_argument('--world-id')
    inspect.set_defaults(handler=inspect_command)

    calibrate = sub.add_parser("calibrate", help="time-align a capture and solve marker/device extrinsics")
    calibrate.add_argument("--session", type=Path, required=True, help="capture folder from the capture command")
    calibrate.add_argument("--device-id", required=True, help="stable HoloSync device ID from the telemetry index")
    calibrate.add_argument("--rigid-body-id", type=int, required=True, help="NatNet rigid body streaming ID from Motive")
    calibrate.add_argument("--world-id", help="select one Unity local-world session if the folder contains multiple")
    calibrate.add_argument("--max-pair-gap", type=float, default=.1, help="max device sample interval for interpolation")
    calibrate.add_argument("--max-clock-rtt", type=float, default=.25, help="discard sync exchanges above this RTT")
    calibrate.add_argument("--motive-axis-map", help="override axis map stored in session.json")
    calibrate.add_argument("--motive-unit-scale", type=float, help="override Motive-to-metre scale stored in session.json")
    calibrate.add_argument("--valid-hours", type=float, default=24.0, help="registration file expiry window")
    calibrate.add_argument("--method", choices=("stationary", "motion"), default="stationary",
                           help="stationary: >=8 settled poses; motion requires actual pose target/sensor times")
    calibrate.add_argument("--mount-id", required=True, help="installation/marker-definition version, e.g. hl2a-rb26-v1")
    calibrate.add_argument("--max-fit-mm", type=float, default=5, help="fit and held-out translation RMS acceptance limit")
    calibrate.add_argument("--max-fit-deg", type=float, default=.2, help="fit and held-out rotation RMS acceptance limit")
    calibrate.set_defaults(handler=calibrate_command)

    register = sub.add_parser("register", help="create a fresh per-launch registration from a saved marker mount calibration")
    register.add_argument("--session", type=Path, required=True, help="new capture folder from this app launch")
    register.add_argument("--device-id", required=True, help="stable HoloSync device ID from the telemetry index")
    register.add_argument("--rigid-body-id", type=int, required=True, help="NatNet rigid body streaming ID from Motive")
    register.add_argument("--extrinsic", type=Path, required=True, help="device_extrinsic.json from an earlier hand-eye calibration")
    register.add_argument("--world-id", help="select one local-world session if the folder contains multiple")
    register.add_argument("--max-pair-gap", type=float, default=.1, help="max device sample interval for interpolation")
    register.add_argument("--max-clock-rtt", type=float, default=.25, help="discard sync exchanges above this RTT")
    register.add_argument("--motive-axis-map", help="override axis map stored in session.json")
    register.add_argument("--motive-unit-scale", type=float, help="override Motive-to-metre scale stored in session.json")
    register.add_argument("--valid-hours", type=float, default=24.0, help="registration file expiry window")
    register.add_argument("--mount-id", required=True, help="must match the accepted mount calibration")
    register.add_argument("--max-fit-mm", type=float, default=5)
    register.add_argument("--max-fit-deg", type=float, default=.2)
    register.set_defaults(handler=register_command)

    args = parser.parse_args()
    try:
        result = args.handler(args)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return result or 0


if __name__ == "__main__":
    raise SystemExit(main())
