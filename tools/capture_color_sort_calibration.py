"""Acquire one calibration RGB-D frame, or extract a measured optical point offline.

For 3D point sampling, select pixels on depth_pixels_rgb.png. The separate raw
color image and its associated SDK geometry support board-corner PnP.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from holosync.color_sort_hardware import CAMERA_FRAME, GlobalTimeMapper, RealSenseCamera


class StationaryCalibrationClock(GlobalTimeMapper):
    """Single fixed board and camera; SDK system-time frames share the host epoch."""
    def map(self, timestamp_ms, domain):
        if domain in ("system_time", "timestamp_domain.system_time"):
            return self._map_host_epoch_ms(timestamp_ms)
        return super().map(timestamp_ms, domain)


def checked_depth_pixel(points, depth, u, v, *, max_depth_span_m=.005):
    """Sample a raw depth optical point after checking its 3x3 neighborhood."""
    if type(u) is not int or type(v) is not int:
        raise ValueError("pixel u/v must be integer raw-depth pixel indices")
    if not np.isfinite(max_depth_span_m) or max_depth_span_m <= 0:
        raise ValueError("depth edge threshold must be finite and positive")
    if points.ndim != 3 or points.shape[2] != 3 or depth.shape != points.shape[:2]:
        raise ValueError("organized points and depth dimensions disagree")
    if not 1 <= u < points.shape[1] - 1 or not 1 <= v < points.shape[0] - 1:
        raise ValueError("pixel must have a complete 3x3 neighborhood inside the depth image")
    patch = points[v-1:v+2, u-1:u+2]
    depths = depth[v-1:v+2, u-1:u+2]
    if (not np.isfinite(patch).all() or not np.isfinite(depths).all()
            or np.any(depths <= .01) or np.any(np.abs(patch[:, :, 2] - depths) > .0001)):
        raise ValueError("selected point/neighborhood has a depth hole or invalid RGB projection; select an interior surface")
    span = float(np.ptp(depths))
    if span > max_depth_span_m:
        raise ValueError("selected neighborhood crosses a depth edge; no cross-surface averaging is allowed")
    return points[v, u].tolist(), span


def extract_optical_point(path, u, v, *, max_depth_span_m=.005):
    """Return the center pixel only; reject holes and 3x3 depth discontinuities."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        if str(data["source_frame"].item()) != CAMERA_FRAME:
            raise ValueError("input must contain raw RealSense depth optical points")
        points = np.asarray(data["points_depth_optical_m"], dtype=float)
        depth = np.asarray(data["depth_m"], dtype=float)
        serial = str(data["serial"].item())
        point, span = checked_depth_pixel(points, depth, u, v, max_depth_span_m=max_depth_span_m)
    return {
        "source_frame": CAMERA_FRAME, "serial": serial, "camera_units": "m", "pixel_uv": [u, v],
        "camera": point, "sampling": "single center depth pixel; 3x3 validity/edge check only; no averaging",
        "maximum_neighborhood_depth_span_m": span,
        "source_capture": str(path.resolve()), "source_capture_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "workcell_coordinate_required": True,
        "note": "Survey this exact visible surface point in workcell_z_up; do not substitute cube center or color-camera pixels.",
    }


def capture(args):
    if args.output.exists():
        raise ValueError("output folder already exists; choose a new folder")
    if not args.serial.isdigit():
        raise ValueError("provide the actual RealSense serial number")
    if not 1 <= args.warmup_seconds <= 30 or not args.warmup_seconds < args.timeout_seconds <= 120:
        raise ValueError("require 1 <= warmup_seconds < timeout_seconds <= 120")
    for profile in (args.depth_profile, args.color_profile):
        if any(value <= 0 for value in profile):
            raise ValueError("profiles must contain positive width height fps")
    acquisition = {"max_rgb_depth_skew_s": .035, "max_frame_age_s": .5,
                   "max_clock_offset_change_s": .02}
    spec = {"sensor_id": "calibration-camera", "serial": args.serial,
            "depth_profile": args.depth_profile, "color_profile": args.color_profile}
    stationary = getattr(args, "stationary_target", False)
    mapper = StationaryCalibrationClock(.02) if stationary else GlobalTimeMapper(.02)
    camera = RealSenseCamera(spec, acquisition, mapper)
    started = time.monotonic()
    failures = []
    frame = None
    try:
        device = camera.start()
        while time.monotonic() - started < args.timeout_seconds:
            try:
                candidate = camera.read(include_native_color=True)
                if stationary and candidate.metadata["depth_timestamp_domain"] != candidate.metadata["color_timestamp_domain"]:
                    raise ValueError("RGB and depth clocks must have the same domain for a stationary capture")
                if time.monotonic() - started >= args.warmup_seconds:
                    frame = candidate
                    break
            except (ValueError, RuntimeError) as exc:
                failures.append(str(exc))
        if frame is None:
            raise RuntimeError("No valid RGB-D frame after warmup: " + (failures[-1] if failures else "timeout"))
    finally:
        camera.close()
    from PIL import Image
    args.output.mkdir(parents=True, exist_ok=False)
    data_path = args.output / "frame.npz"
    native = frame.metadata
    np.savez_compressed(data_path, rgb=frame.rgb, depth_m=frame.depth,
                        points_depth_optical_m=frame.points_optical,
                        source_frame=np.asarray(CAMERA_FRAME), serial=np.asarray(device["serial"]),
                        device_name=np.asarray(device["name"]), native_color_rgb=frame.native_color_rgb,
                        native_color_source_frame=np.asarray("realsense_color_optical"),
                        sdk_color_intrinsics_json=np.asarray(json.dumps(native["sdk_color_intrinsics"], allow_nan=False)),
                        sdk_depth_intrinsics_json=np.asarray(json.dumps(native["sdk_depth_intrinsics"], allow_nan=False)),
                        depth_to_color_rotation=np.asarray(native["depth_to_color_rotation"]),
                        depth_to_color_translation_m=np.asarray(native["depth_to_color_translation_m"]),
                        observed_at_s=frame.observed_at_s)
    Image.fromarray(frame.rgb).save(args.output / "depth_pixels_rgb.png")
    Image.fromarray(frame.native_color_rgb).save(args.output / "native_color_rgb.png")
    record = {"device": device, "frame": frame.metadata, "source_frame": CAMERA_FRAME,
              "stationary_target": stationary,
              "timestamp_semantics": ("SDK-reported system time mapped to host monotonic; static-board geometry only; "
                                      "exposure synchronization unverified" if native["depth_timestamp_domain"].endswith("system_time")
                                      else "SDK global frame timestamp mapped to host monotonic estimate; not independently verified exposure time"),
              "output_rgb": "depth_pixels_rgb.png", "output_points": "frame.npz",
              "output_native_color": "native_color_rgb.png",
              "optical_extrinsic_convention": "p_color_m = depth_to_color_rotation @ p_depth_m + depth_to_color_translation_m",
              "capture_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
              "calibration_provided": False, "task_server_started": False,
              "instructions": "Read pixel u,v on depth_pixels_rgb.png. Use the point subcommand. Independently survey the exact surface target in workcell_z_up."}
    (args.output / "capture.json").write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Saved raw-depth calibration view: {args.output / 'depth_pixels_rgb.png'}")
    print("This is a measurement capture, not a completed calibration.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    grab = modes.add_parser("capture", help="open one actual camera and save one valid RGB-D frame")
    grab.add_argument("--serial", required=True)
    grab.add_argument("--depth-profile", nargs=3, type=int, default=[1280, 720, 15], metavar=("WIDTH", "HEIGHT", "FPS"))
    grab.add_argument("--color-profile", nargs=3, type=int, default=[1280, 720, 15], metavar=("WIDTH", "HEIGHT", "FPS"))
    grab.add_argument("--warmup-seconds", type=float, default=3.)
    grab.add_argument("--timeout-seconds", type=float, default=30.)
    grab.add_argument("--stationary-target", action="store_true",
                      help="For a fixed camera and stationary board, also accept SDK system-time frames for geometry.")
    grab.add_argument("--output", type=Path, required=True)
    point = modes.add_parser("point", help="offline extraction from saved RAW DEPTH pixel coordinates")
    point.add_argument("--input", type=Path, required=True)
    point.add_argument("--pixel", nargs=2, type=int, required=True, metavar=("U", "V"))
    point.add_argument("--max-depth-span-mm", type=float, default=5.)
    point.add_argument("--output", type=Path, help="optional new JSON; otherwise print to terminal")
    args = parser.parse_args(argv)
    try:
        if args.mode == "capture":
            capture(args)
        else:
            result = extract_optical_point(args.input, *args.pixel, max_depth_span_m=args.max_depth_span_mm / 1000.)
            text = json.dumps(result, indent=2, allow_nan=False)
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                with args.output.open("x", encoding="utf-8") as stream:
                    stream.write(text + "\n")
            print(text)
    except (ValueError, KeyError, OSError, RuntimeError, ImportError) as exc:
        parser.exit(2, f"Calibration capture/point rejected: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
