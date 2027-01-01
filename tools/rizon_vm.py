"""Rizon operator console, supervised FreeDrive, gripper IO and passive OTS measurements."""
import argparse
from contextlib import nullcontext
from datetime import datetime
import ipaddress
import json
import math
from pathlib import Path
import subprocess
import sys
if __package__:
    from .rizon_session import console_keys, supervise
else:
    from rizon_session import console_keys, supervise


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
VM = ROOT / "artifacts/ubuntu_transfer/round1/vm"
GUEST = ROOT / "robot/ros2/check_rizon.sh"


def guest_address():
    # Hyper-V Default Switch can replace a lease even while the guest is running.
    query = (
        "Get-NetNeighbor -InterfaceAlias 'vEthernet (Default Switch)' -AddressFamily IPv4 "
        "| Where-Object { $_.LinkLayerAddress -eq '02-00-00-00-00-10' "
        "-and $_.State -notin 'Incomplete','Unreachable' } "
        "| Sort-Object { $_.State -ne 'Permanent' } | Select-Object -ExpandProperty IPAddress -First 1"
    )
    result = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", query],
                            capture_output=True, timeout=10)
    address = result.stdout.decode("ascii").strip()
    if not address:
        saved = json.loads((VM / "host-status.json").read_text(encoding="utf-8-sig"))
        if saved["phase"] != "Guest address" or saved["vm"] != "HoloSync-Guest":
            raise RuntimeError("No management address. Check HoloSync-Guest in Hyper-V.")
        address = saved["detail"]
    ip = ipaddress.IPv4Address(address)
    if not ip.is_private or ip.is_loopback or ip in ipaddress.ip_network("198.51.100.0/24"):
        raise RuntimeError("Refusing non-management address")
    return str(ip)


def ssh_command(ip):
    key = (VM / "identity-path.txt").read_text(encoding="utf-8-sig").strip()
    ssh = ["ssh.exe", "-T", "-i", key, "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes",
           "-o", "StrictHostKeyChecking=yes", "-o", "HostKeyAlias=holosync-guest",
           "-o", f'UserKnownHostsFile="{(VM / "known_hosts").as_posix()}"',
           "-o", "ConnectTimeout=5", "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=2",
           "operator@" + ip]
    return ssh


def run_calibration(args, emit):
    from holosync import rizon_ots_session as cal
    from holosync.rizon_natnet import RizonNatNet
    from holosync.station_init import read_json, station_edit

    def resolve(value):
        if value != "latest":
            return Path(value).resolve()
        recent = sorted(cal.ROOT.glob("20*/measurements.json"))
        if not recent:
            raise ValueError("No previous calibration in this station")
        return recent[-1].parent

    if args.solve_ots:
        return cal.solve_folder(resolve(args.solve_ots), emit)
    if args.apply_ots:
        path = cal.apply_folder(resolve(args.apply_ots))
        emit(f"Activated measured base registration: {path}")
        return 0
    with RizonNatNet(name=args.marker, rigid_body_id=args.rigid_body_id, server_ip=args.motive_ip,
                     client_ip=args.motive_ip, multicast=args.multicast) as source:
        row = cal.wait_tracked(source, emit)
        if args.mode == "check-ots":
            return 0
        meta = cal.identity(row, read_json(cal.DEFAULT_STATION)["ots_reference_id"])
        ssh = ssh_command(guest_address())
        folder = resolve(args.resume) if args.resume else cal.ROOT / cal.timestamp()
        if args.resume and not (folder / "measurements.json").is_file():
            raise ValueError("No measurements.json in the requested session")
        emit(f"Calibration folder: {folder}")
        with station_edit(folder / "measurements.json"):
            data = cal.load_or_create(folder, meta, bool(args.resume))
            segment = cal.timestamp()
            emit(f"Saved {len(data['samples'])}/20. Keep each new pose still for 3-5 s; wait for SAVED.")
            emit("Vary rotation about multiple axes. Last 5 are held out. STOP requested automatically at 20.")
            with (folder / (segment + ".jsonl")).open("x", encoding="utf-8", buffering=1) as stream:
                recorder = cal.Recorder(source, data, folder, segment, stream, emit)
                with console_keys() as key:
                    result = supervise(ssh, emit, key, args.enable, capture=recorder)
            count = len(data["samples"])
            if result:
                emit(f"Session ended with code {result}; {count}/20 saved. Check the controller locally.")
                return result
            if count < 20:
                options = (["--multicast"] if args.multicast else []) + [
                    "--marker", args.marker, "--rigid-body-id", str(meta["rigid_body_id"]),
                    "--motive-ip", args.motive_ip]
                if args.enable:
                    options.append("--enable")
                emit(f'Partial session {count}/20. To resume with the same setup:')
                emit(f'.\\.venv\\Scripts\\python.exe tools\\rizon_vm.py --calibrate-ots {subprocess.list2cmdline(options)} --resume "{folder}"')
                return 0
    return cal.solve_folder(folder, emit)


def marker_mount(folder, identity):
    """Re-fit the immutable source, including a rejected mount only for diagnosis."""
    from holosync import rizon_ots_session as cal
    from holosync.rizon_model import check_model, reference_geometry
    from holosync.station_init import read_json
    if folder == "latest":
        reports = sorted(cal.ROOT.glob("20*/registration.json"))
        if not reports:
            raise ValueError("No hand-eye report for this station")
        directory = reports[-1].parent
    else:
        directory = Path(folder).resolve()
    report = read_json(directory / "registration.json")
    fit = cal.joint_registration(read_json(directory / "measurements.json"))
    if report.get("source_sha256") != fit["source_sha256"]:
        raise ValueError("Hand-eye report and raw measurements differ")
    for field in ("robot_serial", "ots_reference_id", "marker_name", "rigid_body_id"):
        if fit[field] != identity[field]:
            raise ValueError(f"Hand-eye {field} mismatch. Check EE mounting, definition and station.")
    model = reference_geometry(directory, fit)
    reference = fit if model is None else dict(fit, model_geometry=model)
    check_model(reference, dict(identity, name=identity["marker_name"]))
    return dict(directory=str(directory), **{k: fit[k] for k in (
        "source_sha256", "quality_status", "reasons", "flange_from_marker")})


def run_probe(args, emit):
    from holosync import rizon_ots_session as cal
    from holosync.rizon_natnet import RizonProbeNatNet
    from holosync.station_init import read_json
    emit("Motive only. No RDK, SSH, arm commands or digital outputs.")
    with RizonProbeNatNet(name=args.marker, rigid_body_id=args.rigid_body_id,
                          probe_name=args.probe_name, probe_id=args.probe_id,
                          server_ip=args.motive_ip, client_ip=args.motive_ip,
                          multicast=args.multicast) as source:
        row = cal.wait_tracked(source, emit)
        emit(f"PROBE TRACKED {row['probe_name']} ID={row['probe_id']} "
             f"model={row['probe_model_hash'][:12]} same frame={row['frame']}")
        if args.mode == "check-probe":
            return 0
        from holosync.rizon_probe_capture import capture_tcp
        station = read_json(cal.DEFAULT_STATION)
        if station.get("robot", {}).get("robot_serial") not in (None, "", cal.SERIAL):
            raise ValueError("Station references another robot serial")
        identity = cal.identity(row, station["ots_reference_id"])
        meta = {k: identity[k] for k in ("robot_serial", "marker_name", "rigid_body_id",
                                        "model_hash", "ots_reference_id", "axes")}
        if "model_geometry" in identity:
            meta["model_geometry"] = identity["model_geometry"]
        meta.update({k: row[k] for k in ("probe_name", "probe_id", "probe_model_hash")})
        tip = [0., 0., 0.] if args.probe_tip_at_pivot else args.probe_tip_mm
        meta.update(tool_id=args.tool_id or "gripper_v1", probe_tip_mm=tip,
                    probe_tip_at_pivot=args.probe_tip_at_pivot)
        mount = None
        if args.marker_registration:
            ref = marker_mount(args.marker_registration, identity)
            meta["marker_registration"] = ref
            mount = ref["flange_from_marker"]
            emit(f"Hand-eye {ref['quality_status']}: {ref['directory']}")
            for why in ref["reasons"]:
                emit(f"WARNING: {why}. Flange estimate for diagnosis only.")
        else:
            emit("Marker coordinates only. No --marker-registration provided.")
        folder = cal.ROOT.parent / "rizon_tcp" / cal.timestamp()
        emit(f"TCP folder: {folder}")
        emit("Secure arm, tool and cube before probing. View the exposed face from outside.")
        def progress(line):
            emit(line)
            if line.startswith("SAVED P"):
                cal.notify_saved()

        with console_keys() as key:
            return capture_tcp(source, row, folder, key, progress, args.cube_size_mm, mount, meta, tip)


def run_grasp(args, emit):
    from holosync import rizon_ots_session as cal
    from holosync.rizon_ball import preflight
    from holosync.rizon_grasp_session import Recorder, analyze_folder, write_rows
    from holosync.rizon_natnet import RizonBallNatNet
    from holosync.station_init import write_json
    from tools.check_rizon_grasp import load_chain

    root = cal.ROOT.parent / "grasp_validation"
    if args.mode == "analyze-grasp":
        if args.analyze_grasp == "latest":
            runs = sorted(root.glob("20*/manifest.json"))
            if not runs:
                raise ValueError("No live grasp validation recorded")
            folder = runs[-1].parent
        else:
            folder = Path(args.analyze_grasp).resolve()
        analyze_folder(folder, emit)
        return 0
    if args.mode == "grasp-demo":
        from holosync.rizon_grasp_fixture import generate
        meta, ots, robot = generate()
        folder = root.parent / "grasp_validation_demo" / cal.timestamp()
        folder.mkdir(parents=True)
        emit(f"SIMULATION ONLY. No VM or hardware. Folder: {folder}")
        write_json(folder/"manifest.json", dict(meta, kind="single_ball_validation_v1", source="simulation"))
        write_rows(folder/"ots.jsonl", ots)
        write_rows(folder/"flange.jsonl", robot)
        write_json(folder/"session.json", dict(outcome="simulation"))
        analyze_folder(folder, emit)
        return 0
    ref, fit = load_chain()
    if args.marker != ref["marker_name"] or args.rigid_body_id not in (None, ref["rigid_body_id"]):
        raise ValueError("Expected the selected grasp reference's EE marker name and ID")
    emit(f"Tool={ref['tool_id']} | hand-eye={fit['quality_status']} (diagnosis only). No IO writes.")
    emit("Use one unobstructed independent ball on the held cube. Do not add it to Rizon4_EE.")
    with RizonBallNatNet(name=args.marker, rigid_body_id=ref["rigid_body_id"],
                         server_ip=args.motive_ip, client_ip=args.motive_ip,
                         multicast=args.multicast) as source:
        seed = preflight(source, ref, emit)
        if args.mode == "check-grasp":
            cal.notify_saved()
            emit("Motive preflight only. No connection to the VM or robot.")
            return 0
        folder = root / cal.timestamp()
        folder.mkdir(parents=True)
        emit(f"Capture folder: {folder}")
        manifest = dict(kind="single_ball_validation_v1", ref=ref, seed=seed, source="live",
                        handeye_status=fit["quality_status"], handeye_sha256=fit["source_sha256"],
                        flange_from_marker=fit["flange_from_marker"], ots_from_robot=fit["ots_from_robot"],
                        enable_authorized=args.enable, pose_units="m", quaternion_order="xyzw")
        write_json(folder/"manifest.json", manifest)
        emit("Existing FreeDrive plan. No gripper keys. Secure the load. Aim for 20 distinct holds in 120 s.")
        ssh = ssh_command(guest_address())
        with (folder/"ots.jsonl").open("x", encoding="utf8", buffering=1) as ots, \
                (folder/"flange.jsonl").open("x", encoding="utf8", buffering=1) as robot, console_keys() as key:
            recorder = Recorder(source, manifest, ots, robot, emit, on_hold=cal.notify_saved)
            outcome = "unconfirmed"
            def observe(line):
                nonlocal outcome
                if line == "FD STOP_CONFIRMED":
                    outcome = "stop_confirmed"
                elif line == "FD NOT_STARTED":
                    outcome = "not_started"
                emit(line)
            result = supervise(ssh, observe, key, enable=args.enable, capture=recorder)
            write_json(folder/"session.json", dict(outcome=outcome, exit_code=result))
            if result or outcome != "stop_confirmed":
                emit(f"Session outcome: {outcome}. Raw files retained. No automatic restart.")
                return result or (0 if outcome == "not_started" else 3)
            recorder.drain()
    if not (folder/"flange.jsonl").stat().st_size:
        emit("Stopped before first measurement.")
        return 0
    analyze_folder(folder, emit)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = parser.add_mutually_exclusive_group(required=True)
    for mode, help_text in (
        ("network", "Check route, ping and MAC only"),
        ("fixture", "Synthetic ROS data without contacting the controller"),
        ("read-once", "Read one RDK sample"),
        ("record-tcp", "Archive 20 same-read flange/TCP pairs without applying them. Requires --tool-id"),
        ("fixture-tcp", "Archive 20 synthetic pairs from the VM without contacting the robot"),
        ("check-freedrive", "Read plan availability and ten samples without enabling"),
        ("freedrive-test", "Interactive offline FreeDrive test, no RDK"),
        ("freedrive", "Real PLAN-FreeDriveAuto, requires typed START"),
        ("gripper-only", "P powers DO1, C switches DO9, G switches DO8. Requires idle, stopped robot and START"),
        ("gripper-test", "Offline IO console against VM fixture only"),
        ("check-probe", "Check simultaneous Motive tracking of EE and probe without RDK"),
        ("calibrate-tcp", "Measure the four corners of the exposed cube face using Motive only"),
        ("check-ots", "Check local Motive tracking only. No VM or robot connection"),
        ("calibrate-ots", "Collect 15+5 stationary poses in FreeDrive. Requires typed START"),
        ("check-grasp", "Passive Motive-only check of the EE and one independent ball"),
        ("validate-grasp", "Log a single grip in supervised FreeDrive. Requires START. No IO"),
        ("grasp-demo", "Offline synthetic ball and flange validation with plots"),
    ):
        modes.add_argument("--" + mode, action="store_const", const=mode, dest="mode", help=help_text)
    modes.add_argument("--solve-ots", metavar="DIR", help="Offline solve again from DIR or latest")
    modes.add_argument("--apply-ots", metavar="DIR", help="Verify and activate accepted report in DIR or latest")
    modes.add_argument("--analyze-grasp", metavar="DIR", help="Offline analysis of a grasp folder or latest live session")
    parser.add_argument("--marker", default="Rizon4_EE", help="Exact Motive rigid body name")
    parser.add_argument("--rigid-body-id", type=int, help="Additional Motive streaming ID check")
    parser.add_argument("--motive-ip", default="127.0.0.1", help="Local Motive interface IP")
    parser.add_argument("--multicast", action="store_true", help="Use multicast instead of unicast")
    parser.add_argument("--resume", nargs="?", const="latest", metavar="DIR",
                        help="Continue an incomplete session (default: most recent)")
    parser.add_argument("--enable", action="store_true", help="Permit brake release on typed START")
    parser.add_argument("--tool-id", help="Operator label for the mounted tool, not supplied by the controller")
    parser.add_argument("--gripper", action="store_true", help="Allow P, C and G in FreeDrive only")
    parser.add_argument("--first-do8", choices=("high", "low"), help="Absolute first G level (default high)")
    parser.add_argument("--first-do9", choices=("high", "low"), help="Absolute first C level (default high)")
    parser.add_argument("--probe-name", help="Exact Motive name (default: unique name containing Probe)")
    parser.add_argument("--probe-id", type=int, help="Probe streaming ID")
    tips = parser.add_mutually_exclusive_group()
    tips.add_argument("--probe-tip-at-pivot", action="store_true", help="Confirm calibrated pivot at tip")
    tips.add_argument("--probe-tip-mm", type=float, nargs=3, metavar=("X", "Y", "Z"),
                      help="Known tip position in probe rigid-body coordinates")
    parser.add_argument("--marker-registration", metavar="DIR", help="Hand-eye folder or latest for diagnostic flange result")
    parser.add_argument("--cube-size-mm", type=float, help="Measured cube edge, default 30")
    args = parser.parse_args(argv)
    if args.analyze_grasp is not None:
        if not args.analyze_grasp.strip():
            parser.error("Provide a grasp validation folder or latest")
        args.mode = "analyze-grasp"
    if args.gripper and args.mode not in ("freedrive", "freedrive-test"):
        parser.error("--gripper requires --freedrive or --freedrive-test")
    if (args.first_do8 or args.first_do9) and not (args.gripper or args.mode in ("gripper-only", "gripper-test")):
        parser.error("--first-do8/--first-do9 require gripper IO")
    if args.mode not in ("calibrate-tcp", "check-probe") and (args.probe_name is not None or args.probe_id is not None):
        parser.error("Probe selection requires --check-probe or --calibrate-tcp")
    if args.mode == "calibrate-tcp":
        if not args.probe_tip_at_pivot and args.probe_tip_mm is None:
            parser.error("Confirm Motive tip with --probe-tip-at-pivot or supply --probe-tip-mm X Y Z")
        if args.cube_size_mm is None:
            args.cube_size_mm = 30.
        if not math.isfinite(args.cube_size_mm) or args.cube_size_mm <= 0 or not all(
                math.isfinite(x) for x in args.probe_tip_mm or ()):
            parser.error("Use finite tip offsets and a positive finite cube size in mm")
    elif args.probe_tip_at_pivot or args.probe_tip_mm or args.cube_size_mm is not None or args.marker_registration is not None:
        parser.error("Tip, cube and marker registration options require --calibrate-tcp")
    if args.tool_id is not None and (args.mode not in ("record-tcp", "fixture-tcp", "calibrate-tcp")
                                     or not args.tool_id.strip() or not args.tool_id.isprintable()):
        parser.error("--tool-id requires a printable, nonempty label with a TCP mode")
    if args.mode == "record-tcp" and args.tool_id is None:
        parser.error("--record-tcp requires --tool-id")
    if args.enable and args.mode not in ("freedrive", "calibrate-ots", "validate-grasp"):
        parser.error("--enable requires --freedrive, --calibrate-ots or --validate-grasp")
    if args.resume is not None and (not args.resume or args.mode != "calibrate-ots"):
        parser.error("--resume requires --calibrate-ots and a valid folder")
    if args.solve_ots is not None or args.apply_ots is not None:
        if not (args.solve_ots or args.apply_ots):
            parser.error("Provide a session folder")
        args.mode = "solve-ots" if args.solve_ots else "apply-ots"
    directory = ROOT / "artifacts/rizon_sessions"
    directory.mkdir(exist_ok=True, parents=True)
    path = directory / (datetime.now().strftime("%Y%m%d_%H%M%S_%f_") + args.mode + ".log")
    print(f"Log: {path}", flush=True)
    # Passive probing never connects to the VM, so the guest's RDK session
    # lock alone cannot prevent a second local console from actuating the tool.
    guard = nullcontext()
    if args.mode in ("calibrate-tcp", "calibrate-ots", "freedrive", "gripper-only", "validate-grasp"):
        from holosync.station_init import station_edit
        guard = station_edit(directory / "rizon_control_or_probe")
    with path.open("x", encoding="utf-8") as log, guard:
        def emit(line):
            print(line, file=log, flush=True)
            print(line, flush=True)
        if args.mode in ("check-grasp", "validate-grasp", "analyze-grasp", "grasp-demo"):
            return run_grasp(args, emit)
        if args.mode in ("calibrate-tcp", "check-probe"):
            return run_probe(args, emit)
        if args.mode.endswith("-ots"):
            emit(f"mode={args.mode} enable_authorized={args.enable}")
            return run_calibration(args, emit)
        if args.mode in ("record-tcp", "fixture-tcp"):
            from holosync.rizon_tcp import SERIAL, make_record
            from holosync.station_init import DEFAULT_STATION, read_json
            if args.mode == "record-tcp" and DEFAULT_STATION.exists():
                configured = read_json(DEFAULT_STATION).get("robot", {}).get("robot_serial")
                if configured not in (None, "", SERIAL):
                    raise ValueError("The station references another robot serial")
            emit(f"tool_id={args.tool_id or 'OFFLINE_TOOL'} (operator label). No tool settings will be applied.")
        ip = guest_address()
        ssh = ssh_command(ip)
        emit(f"Ubuntu VM management={ip} mode={args.mode} enable_authorized={args.enable}")
        if args.mode in ("freedrive", "freedrive-test", "gripper-only", "gripper-test"):
            with console_keys() as key:
                return supervise(ssh, emit, key, args.enable, args.mode.endswith("-test"),
                                 gripper=args.gripper, io_only=args.mode.startswith("gripper-"),
                                 first_high=args.first_do9 != "low", first_do8_high=args.first_do8 != "low")
        result = subprocess.run([*ssh, "bash -s -- " + args.mode],
                                input=GUEST.read_text(encoding="utf-8").encode(), timeout=45,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        output = result.stdout.decode("utf-8", "replace")
        emit(output.rstrip())
        if result.returncode == 0 and args.mode in ("record-tcp", "fixture-tcp"):
            record = make_record(output, args.tool_id or "OFFLINE_TOOL", fixture=args.mode == "fixture-tcp")
            dest = path.with_suffix(".json")
            with dest.open("x", encoding="utf-8") as stream:
                json.dump(record, stream, ensure_ascii=False, indent=2, allow_nan=False)
            emit(f"Archive: {dest}")
            emit(f"{record['status']}. T_flange_tcp (m, xyzw) = {record['T_flange_tcp']}")
            for warning in record["warnings"]:
                emit("WARNING: " + warning)
            if args.mode == "record-tcp" and DEFAULT_STATION.is_file():
                try:
                    from tools.rizon_station_route import recorded_home_delta
                    delta = recorded_home_delta(record)
                    if delta:
                        emit(delta)
                except (ImportError, OSError, KeyError, TypeError, ValueError) as error:
                    emit(f"Stack9 Home comparison unavailable | {error}")
        return result.returncode


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, subprocess.TimeoutExpired) as exc:
        sys.exit(f"Rizon: {exc}")
