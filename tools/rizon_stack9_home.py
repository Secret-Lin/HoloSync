"""Return the empty gripper to the surveyed Stack9 observation Home only."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from holosync.rizon_tcp import make_record
from holosync.spatial import RigidTransform
from holosync.stack9_home_arm import verify_home_arm
from holosync.stack9_station_profile import LAYOUT, context
from holosync.station_init import DEFAULT_STATION, read_json, write_json
from tools import rizon_vm, stack9_link
from tools.rizon_home_first import near
from tools.rizon_stack9_session import stack9_home_control
from tools.rizon_station_route import poses, route
from tools.rizon_three_pick import run_home_stage


def read_stationary(folder, tool_id):
    """Use the existing read-only reader. Never load an earlier session as a start."""
    cmd = [*rizon_vm.ssh_command(rizon_vm.guest_address()), "bash -s -- record-tcp"]
    job = subprocess.run(cmd, input=rizon_vm.GUEST.read_text(encoding="utf8").encode(),
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=45)
    text = job.stdout.decode("utf8", "replace")
    (folder/"reader.log").write_text(text, encoding="utf8")
    if job.returncode:
        raise RuntimeError("Read-only RDK check failed. See reader.log")
    record = make_record(text, tool_id, fixture=False)
    write_json(folder/"record-tcp.json", record)
    return record


def review(record, home):
    # The controller sends the joint vector alongside the same TCP_PAIR.
    last = record["samples"][-1]
    raw = record["raw_output"].rsplit("guest_read_time_ns=", 1)[-1].splitlines()
    if (record["source"] != "rdk" or len(raw) < 2 or not raw[1].startswith("q_rad=")
            or int(raw[0]) != last["guest_read_time_ns"]
            or any(flag not in last["raw_status"] for flag in
                   (" connected=true ", " fault=false ", " busy=false ", " estop_released=true "))):
        raise ValueError("Missing matched joints or robot not idle and ready for inspection")
    q = json.loads(raw[1].split("=", 1)[1])
    tcp = RigidTransform(**last["T_base_tcp"])
    flange = RigidTransform(**last["T_base_flange"])
    profile = poses(stack9=True)
    if home != profile.home:
        raise ValueError("Surveyed Home mismatch")
    if near(tcp, home, .002, .25):
        return dict(already_home=True, motion_authorized=False)
    steps = route(profile, tcp, False, measured=True, open_at_home=True)
    assessment = verify_home_arm(q, tcp, steps, flange=flange)
    if assessment.get("verified") is not True:
        raise ValueError("No verified route")
    return dict(already_home=False, steps=[kind for kind, _ in steps], **assessment)


def run(folder, *, live, enable):
    with stack9_home_control(folder):
        robot = read_json(DEFAULT_STATION)["robot"]
        (_, home, _), _ = context(read_json(LAYOUT), robot["gripper_geometry"])
        print("HOME ONLY | Reading 20 stationary samples. No enable or motion yet.", flush=True)
        record = read_stationary(folder, robot["configured_tcp"]["tool_id"])
        result = review(record, home)
        write_json(folder/"preview.json", result)
        if result["already_home"]:
            print("ALREADY HOME | No motion or gripper IO.")
            return 0
        print("HOME CHECK PASSED | Model only. No live obstacle, cable or person detection.", flush=True)
        if not live:
            return 0
        # V18 segment 1 includes the live post-NRT arm review. Segment 2
        # would operate the jaws. Never enter it or bind a stacking task.
        with stack9_link.batch_link(folder, allow_enable=enable, single_nrt=True,
                                    open_at_home=True, home_only=True) as link:
            receipt = run_home_stage(folder/"home", allow_enable=enable, stack9_home=home,
                                     station_return=True)
            if (not receipt["complete"] or receipt["status"] != "STOP_CONFIRMED"
                    or receipt["stack9_authorized"] or link.number != 1 or link.expected):
                raise RuntimeError(receipt.get("entry_diagnostic") or receipt.get("stop_reason")
                                   or "No verified Home stop. Check controller locally.")
            stack9_link.require_stopped()
    print("HOME ONLY COMPLETE | STOP_CONFIRMED | No gripper IO or stacking.")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Read-only. Check the current pose and route.")
    mode.add_argument("--run", action="store_true", help="Read-only check, then supervised START for Home only.")
    parser.add_argument("--enable", action="store_true", help="Allow brake release after START if needed.")
    args = parser.parse_args(argv)
    if args.enable and not args.run:
        parser.error("--enable requires --run")
    folder = ROOT/"artifacts/rizon_sessions"/datetime.now().strftime("%Y%m%d_%H%M%S_%f_stack9_home")
    folder.mkdir(parents=True)
    print("Session:", folder, flush=True)
    try:
        return run(folder, live=args.run, enable=args.enable)
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, subprocess.TimeoutExpired) as exc:
        print(f"HOME BLOCKED | {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
