"""Initialize or reuse a fixed OTS workcell from local measurements and headset captures."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from holosync.station_init import (DEFAULT_STATION, INPUT_ERRORS, check_station, create_station, parse_worlds,
                                  station_edit, write_json)
from holosync.station_headset import apply_headset_capture


def save_headset(path, device, capture, mode, world):
    before = path.read_bytes()
    station = json.loads(before.decode("utf-8-sig"))
    if not isinstance(station, dict) or type(station.get("schema_version")) is not int or station["schema_version"] != 1:
        raise ValueError("Unsupported station schema")
    specs = [s for s in station.get("headsets", []) if isinstance(s, dict) and s.get("device_id") == device]
    if len(specs) != 1:
        raise ValueError(f"Set exactly one matching headset device_id in the station: {device}")
    changes = apply_headset_capture(specs[0], path.parent, ots_reference_id=station.get("ots_reference_id"),
                                    session=capture, mode=mode, world_id=world)
    if path.read_bytes() != before:
        raise ValueError("The station was edited during calibration. Its current file has been preserved.")
    specs[0].update(changes)
    write_json(path, station, replace=True)
    return changes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--station", type=Path, default=DEFAULT_STATION, help="Local station manifest")
    parser.add_argument("--create", action="store_true", help="Create a new station and blank worksheets")
    parser.add_argument("--apply", action="store_true", help="Fit completed workcell, camera and robot worksheets")
    parser.add_argument("--world", metavar="DEVICE_ID=WORLD_ID", action="append",
                        help="Current running headset world's ID; repeat for each participating device")
    parser.add_argument("--headset", metavar="DEVICE_ID", help="Update one headset from its offline OTS capture")
    parser.add_argument("--capture", type=Path, help="Newly recorded capture directory for --headset")
    parser.add_argument("--mode", choices=("calibrate", "register"), help="Fit a mount or refresh a headset session")
    parser.add_argument("--camera-tags", metavar="SENSOR_ID", help="Prepare a camera worksheet from captured Tag images")
    parser.add_argument("--layout", type=Path, help="Measured Tag layout in the station workcell")
    parser.add_argument("--frames", type=Path, nargs="+", help="Saved D435i calibration frame.npz files")
    parser.add_argument("--json", action="store_true", help="Print full structured registration status")
    args = parser.parse_args(argv)
    for items, message in (((args.headset, args.capture, args.mode), "--headset, --capture and --mode belong together"),
                           ((args.camera_tags, args.layout, args.frames), "--camera-tags, --layout and --frames belong together")):
        if any(items) and not all(items):
            parser.error(message)
    if args.create and (args.apply or args.headset or args.camera_tags or args.world):
        parser.error("--create only creates a new station")
    if args.headset and args.camera_tags:
        parser.error("Choose one sensor acquisition at a time")
    path = args.station.resolve()
    try:
        worlds = parse_worlds(args.world)
        updates = {}
        if args.create or args.apply or args.headset or args.camera_tags:
            with station_edit(path):
                if args.create:
                    create_station(path)
                    if args.json:
                        print(json.dumps({"created": str(path)}, ensure_ascii=False))
                    else:
                        print(f"Created station and measurement worksheets: {path}")
                        print("Fill the station's OTS revision, installed devices and measured geometry. Run init again to check progress.")
                    return 0
                if args.camera_tags:
                    from holosync.station_measurements import prepare_camera_tags
                    updates["camera"] = prepare_camera_tags(path, args.camera_tags, args.layout, args.frames)
                if args.apply:
                    from holosync.station_measurements import apply_measurements
                    updates["measurements"] = apply_measurements(path)
                if args.headset:
                    updates["headset"] = save_headset(path, args.headset, args.capture, args.mode, worlds.get(args.headset))
        result = check_station(path, current_worlds=worlds)
        result["updates"] = updates
        errors = updates.get("measurements", {}).get("errors", [])
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        else:
            if updates.get("headset"):
                target = (path.parent / updates["headset"]["registration"]).resolve()
                print(f"Copy {target} into the running headset's app data as registration.json.")
            for name, entries in updates.get("measurements", {}).items():
                for item in entries:
                    print(f"{name}: {item}")
            if "camera" in updates:
                print(f"Prepared camera measurements: {updates['camera']}")
            for row in result["checks"]:
                print(f'[{row["state"]}] {row["component"]}: {row["detail"]}')
                if row["next_step"]:
                    print(f'    {row["next_step"]}')
            print(f'Local registrations: static_ready={result["static_ready"]}, ready={result["ready"]}')
        return 2 if errors else 0 if result["ready"] else 1
    except INPUT_ERRORS as exc:
        print(f"Station init failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
