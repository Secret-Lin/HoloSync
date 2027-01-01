"""Fit static Rizon-to-OTS point pairs offline, or check an existing local registration."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from holosync.rizon_registration import calibrate_rizon, load_registration, measurement_template


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--template", action="store_true", help="write an incomplete point-pair worksheet")
    mode.add_argument("--input", type=Path, help="fit measured point pairs with separate validation targets")
    mode.add_argument("--check", type=Path, help="recalculate and verify an existing registration")
    parser.add_argument("--output", type=Path, help="new JSON file for template or report")
    parser.add_argument("--max-rms-mm", type=float, help="fit and validation RMS limit (default 5 mm)")
    parser.add_argument("--max-error-mm", type=float, help="fit and validation maximum limit (default 10 mm)")
    args = parser.parse_args(argv)
    if bool(args.output) == bool(args.check):
        parser.error("--template and --input require --output; --check takes no output")
    if not args.input and (args.max_rms_mm is not None or args.max_error_mm is not None):
        parser.error("new limits apply to --input only")
    try:
        if args.check:
            report = load_registration(args.check)
        else:
            if args.output.exists():
                parser.error("output exists; choose a new filename")
            if args.template:
                report = measurement_template()
            else:
                data = json.loads(args.input.read_text(encoding="utf-8-sig"))
                report = calibrate_rizon(data, max_rms_mm=5 if args.max_rms_mm is None else args.max_rms_mm,
                                         max_error_mm=10 if args.max_error_mm is None else args.max_error_mm)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf8") as stream:
                json.dump(report, stream, indent=2, allow_nan=False)
                stream.write("\n")
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Rizon registration rejected: {exc}\n")
    if args.template:
        print(f"Incomplete measurement worksheet: {args.output}")
        return 0
    print(f"{report['quality_status']}: {report['source_frame']} -> ots_world; "
          f"fit RMS {report['fit']['rms_mm']:.3f} mm; held-out RMS {report['validation']['rms_mm']:.3f} mm; "
          f"held-out max {report['validation']['max_mm']:.3f} mm")
    return 0 if report["quality_status"] == "accepted" else 2


if __name__ == "__main__":
    raise SystemExit(main())
