"""Measure the open gripper's closing axis once per rigid tool and marker mounting.

Motive only. With the arm and open jaws stationary, isolated and secured, touch
corresponding accessible inside-face features at the same local depth and lateral
position. Do not reach into an energized closing mechanism. Confirm the calibrated
probe pivot is at its tip. Hold each contact for one second and tap Space. U undoes
the last contact, Enter writes a new file, and Esc or Ctrl+C cancels. The flange
need not be vertical. No robot connection, digital outputs or active config writes.
"""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from holosync.rizon_jaws import capture_jaws, check_opening
from holosync.rizon_natnet import RizonProbeNatNet
from holosync.rizon_ots_session import notify_saved, timestamp, wait_tracked
from holosync.station_init import station_edit, write_json
from tools.check_rizon_grasp import load_chain
from tools.rizon_session import console_keys


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--opening-mm", type=float, required=True,
                        help="Measured separation in mm of the two corresponding inside contact faces")
    parser.add_argument("--probe-tip-at-pivot", action="store_true", required=True,
                        help="Confirm the probe pivot is calibrated at its physical tip")
    parser.add_argument("--rigid-body-id", type=int, help="Confirm the registered EE streaming ID")
    parser.add_argument("--probe-id", type=int, help="Probe streaming ID (default: unique Probe)")
    parser.add_argument("--probe-name", help="Exact probe rigid body name")
    parser.add_argument("--motive-ip", default="127.0.0.1", help="Local Motive interface")
    parser.add_argument("--multicast", action="store_true", help="Use multicast NatNet streaming")
    args = parser.parse_args(argv)
    check_opening(args.opening_mm)
    ref, fit = load_chain()
    if args.rigid_body_id not in (None, ref["rigid_body_id"]):
        parser.error("EE ID differs from the selected grasp reference")
    print(f"Motive only | tool={ref['tool_id']} | original hand-eye={fit['quality_status']}")
    print("Keep the arm and open jaws isolated and fixed. Do not reach into energized jaws.")

    def progress(line):
        print(line, flush=True)
        if line.startswith("SAVED P"):
            notify_saved()

    with station_edit(ROOT / "artifacts/rizon_sessions/rizon_control_or_probe"), \
            console_keys(single_press=True) as key, \
            RizonProbeNatNet(name=ref["marker_name"], rigid_body_id=ref["rigid_body_id"],
                             probe_name=args.probe_name, probe_id=args.probe_id,
                             server_ip=args.motive_ip, client_ip=args.motive_ip,
                             multicast=args.multicast) as source:
        row = wait_tracked(source, progress)
        progress(f"Probe {row['probe_name']} ID={row['probe_id']} | frame={row['frame']}")
        data = capture_jaws(source, row, ref, fit, args.opening_mm, key, progress,
                            probe_tip_at_pivot=args.probe_tip_at_pivot)
        if data is None:
            print("Cancelled. No jaw registration written.")
            return 1
        target = ROOT / "configs/station.local.registrations" / f"rizon-jaws-{timestamp()}.json"
        write_json(target, data)
    print("Closing axis in flange XY:", data["closing_axis_flange"])
    print("Jaw registration:", target)
    print("Use this file only with the unchanged tool, EE mounting and grasp reference.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        sys.exit(f"Jaw measurement failed: {exc}")
    except KeyboardInterrupt:
        sys.exit("Cancelled.")
