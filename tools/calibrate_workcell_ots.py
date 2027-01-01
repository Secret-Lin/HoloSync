"""Fit workcell-to-OTS point pairs and bind an accepted calibration to a task session."""
import argparse
import json
import math
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from holosync.workcell_registration import (
    WorkcellRegistrationError, calibrate_workcell, make_bridge, measurement_template, revalidate_report,
)


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--template", action="store_true", help="write incomplete measurement JSON")
    mode.add_argument("--input", type=Path, help="measured point-pair JSON")
    mode.add_argument("--report", type=Path, help="revalidate a saved report and bind to a new task session")
    parser.add_argument("--output", type=Path, help="new template/calibration report path")
    parser.add_argument("--bridge-output", type=Path, help="new device workcell_to_ots.json")
    parser.add_argument("--session-id", help="exact color_sort_session_id from current backend snapshot")
    expiry = parser.add_mutually_exclusive_group()
    expiry.add_argument("--expires-unix-seconds", type=float, help="UTC Unix expiry, strictly in the future")
    expiry.add_argument("--valid-hours", type=float, help="bridge lifetime from now; default 8 hours")
    parser.add_argument("--max-rms-mm", type=float, help="fit/validation RMS limit for --input only; default 5 mm")
    parser.add_argument("--max-error-mm", type=float, help="fit/validation maximum limit for --input only; default 10 mm")
    args = parser.parse_args(argv)
    if args.report:
        if args.output or not args.bridge_output:
            parser.error("--report requires --bridge-output and must not overwrite/rewrite the offline report")
        if args.max_rms_mm is not None or args.max_error_mm is not None:
            parser.error("--report preserves and rechecks its recorded limits; new limits require --input and a new report")
    elif not args.output:
        parser.error("--template and --input require --output")
    if args.template and (args.bridge_output or args.session_id):
        parser.error("an incomplete template cannot produce a bridge")
    if args.bridge_output and not args.session_id:
        parser.error("--bridge-output requires the current --session-id")
    if not args.bridge_output and (args.session_id or args.expires_unix_seconds is not None or args.valid_hours is not None):
        parser.error("session and expiry options require --bridge-output")
    outputs = [p for p in (args.output, args.bridge_output) if p is not None]
    if any(p.exists() for p in outputs) or len({str(p.resolve()).casefold() for p in outputs}) != len(outputs):
        parser.error("output paths must be distinct new files; existing files are never overwritten")
    try:
        if args.template:
            _write(args.output, measurement_template())
            print(f"Incomplete measurement template: {args.output}")
            return 0
        if args.input:
            payload = json.loads(args.input.read_text(encoding="utf-8-sig"))
            report = calibrate_workcell(payload, max_rms_mm=5. if args.max_rms_mm is None else args.max_rms_mm,
                                        max_error_mm=10. if args.max_error_mm is None else args.max_error_mm)
            report["source_file"] = str(args.input.resolve())
        else:
            saved = json.loads(args.report.read_text(encoding="utf-8-sig"))
            report = revalidate_report(saved)
        bridge = None
        if args.bridge_output:
            now = time.time()
            hours = 8. if args.valid_hours is None else args.valid_hours
            if not math.isfinite(hours) or hours <= 0:
                raise WorkcellRegistrationError("valid-hours must be finite and positive")
            expires = args.expires_unix_seconds if args.expires_unix_seconds is not None else now + hours * 3600
            bridge = make_bridge(report, session_id=args.session_id, expires_unix_seconds=expires, now=now)
        if args.output:
            _write(args.output, report)
        if bridge is not None:
            _write(args.bridge_output, bridge)
    except (WorkcellRegistrationError, ValueError, OSError) as exc:
        parser.exit(2, f"Workcell registration rejected: {exc}\n")
    print(f"{report['quality_status']}: fit RMS={report['fit']['rms_mm']:.3f} mm, held-out RMS={report['validation']['rms_mm']:.3f} mm")
    if args.output:
        print(f"Offline report: {args.output}")
    if bridge is not None:
        print(f"Session-bound device bridge: {args.bridge_output}; expires={bridge['expires_unix_seconds']:.0f} UTC Unix seconds")
    print("No scale fitted. Numerical acceptance does not establish real-space accuracy or validate the headset registration.")
    return 0 if report["quality_status"] == "accepted" else 2


if __name__ == "__main__":
    raise SystemExit(main())
