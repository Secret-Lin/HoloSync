"""Fit measured depth-optical/workcell correspondences; never opens hardware."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from holosync.color_sort_calibration import CameraCalibrationError, calibrate_camera, measurement_template


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="JSON measured correspondences with explicit fit/validation split")
    parser.add_argument("--output", type=Path, required=True, help="new JSON report/template; existing files are never overwritten")
    parser.add_argument("--template", action="store_true", help="write an intentionally incomplete measurement template")
    parser.add_argument("--max-rms-mm", type=float, default=5.)
    parser.add_argument("--max-error-mm", type=float, default=10.)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("output already exists; preserve it and choose a new path")
    if args.template and args.input:
        parser.error("--template cannot be combined with --input")
    if not args.template and args.input is None:
        parser.error("provide --input or --template")
    try:
        if args.template:
            report = measurement_template()
        else:
            payload = json.loads(args.input.read_text(encoding="utf-8-sig"))
            report = calibrate_camera(payload, max_rms_mm=args.max_rms_mm, max_error_mm=args.max_error_mm)
            report["source_file"] = str(args.input.resolve())
            report["report_path"] = str(args.output.resolve())
            if "camera_config_patch" in report:
                report["camera_config_patch"]["calibration"]["report_path"] = str(args.output.resolve())
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
    except (CameraCalibrationError, ValueError, OSError) as exc:
        parser.exit(2, f"Calibration rejected: {exc}\n")
    if args.template:
        print(f"Incomplete measurement template: {args.output}; replace blanks with measured data.")
        return 0
    print(f"{report['quality_status']}: fit RMS={report['fit']['rms_mm']:.3f} mm, "
          f"held-out RMS={report['validation']['rms_mm']:.3f} mm; report={args.output}")
    print("No scale fitted. Numerical acceptance does not certify physical accuracy.")
    return 0 if report["quality_status"] == "accepted" else 2


if __name__ == "__main__":
    raise SystemExit(main())
