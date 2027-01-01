"""View the latest single-camera cube detections in a desktop window.

With --output, save diagnostic snapshots instead. NPZ files contain the detector inputs (depth-projected RGB, metric
depth and original depth-optical points), not the device's encoded raw streams.
The anonymous detections use the instantaneous camera optical frame. They must
not be accumulated as a stationary world when the camera moves.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from holosync.color_sort_hardware import CameraFrame, GlobalTimeMapper, RealSenseCamera, list_realsense_devices
from holosync.color_sort_rgb import color_masks, detect_colored_cubes
from tools.color_cube_plane_evidence import exclude_coplanar_colors

FRAME = "realsense_depth_optical"
OPTICAL_TO_GL = np.diag([1., -1., -1.])
PALETTE = {"red": (248, 74, 69), "green": (62, 210, 112), "blue": (84, 151, 250)}


def check_frame(frame):
    if frame.rgb.dtype != np.uint8 or frame.rgb.ndim != 3 or frame.rgb.shape[2] != 3 or min(frame.rgb.shape[:2]) < 1:
        raise ValueError("RGB must be an H x W x 3 uint8 array")
    if frame.depth.shape != frame.rgb.shape[:2] or frame.points_optical.shape != (*frame.depth.shape, 3):
        raise ValueError("Depth and organized optical points must match the RGB sampling grid")
    if not math.isfinite(frame.focal_px) or frame.focal_px <= 0:
        raise ValueError("A finite positive focal length is required")
    if not math.isfinite(frame.observed_at_s) or not math.isfinite(frame.received_at_s) or not isinstance(frame.metadata, dict):
        raise ValueError("Capture timestamps and metadata must be finite/explicit")
    good = np.isfinite(frame.depth) & (frame.depth > 0)
    if np.any(good & (~np.isfinite(frame.points_optical).all(axis=2)
                      | (np.abs(frame.points_optical[:, :, 2] - frame.depth) > 1e-4))):
        raise ValueError("Metric depth must match original depth-optical positive Z samples")


def check_max_depth(max_depth_m):
    if max_depth_m is not None and (not math.isfinite(max_depth_m) or not 0 < max_depth_m <= 10):
        raise ValueError("--max-depth-m must be finite and in (0, 10] metres")


def analyze(frame, cube_size_m, *, mode="replay", max_depth_m=None):
    check_frame(frame)
    if not math.isfinite(cube_size_m) or not .01 <= cube_size_m <= .15:
        raise ValueError("Measure the cube edge: supported preview range is 10..150 mm")
    check_max_depth(max_depth_m)
    # The rotation cancels the detector's GL input convention, so the result is
    # original depth-optical XYZ. This is an explicit local frame, not T_world_camera.
    masks = color_masks(frame.rgb)
    depth = frame.depth
    working_masks = masks
    if max_depth_m is not None:
        in_range = np.isfinite(depth) & (depth > 0) & (depth <= max_depth_m)
        depth = np.where(in_range, depth, np.nan)
        working_masks = {color: mask & in_range for color, mask in masks.items()}
    detector_rgb, excluded = exclude_coplanar_colors(
        frame.rgb, depth, frame.points_optical, working_masks, cube_size_m)
    detections = detect_colored_cubes(
        detector_rgb, depth, frame.focal_px, np.zeros(3), OPTICAL_TO_GL,
        cube_size=cube_size_m, optical_points_gl=frame.points_optical @ OPTICAL_TO_GL,
        allow_upright_columns=False, infer_column_axis=True)
    counts = {color: 0 for color in PALETTE}
    for item in detections:
        counts[item["color"]] += 1
    return {"schema_version": 1, "mode": mode, "frame_id": FRAME, "units": "m",
            "reference_semantics": "instantaneous camera optical frame: X right, Y down, Z forward",
            "stationary_world": False, "world_registration_applied": False,
            "upright_column_model_enabled": False, "infer_column_axis": True, "backend_submission": False,
            "sensor_id": frame.sensor_id, "sequence": frame.sequence,
            "observed_at_s": frame.observed_at_s, "received_at_s": frame.received_at_s,
            "cube_size_m": cube_size_m, "max_depth_m": max_depth_m,
            "detections": detections, "counts": counts,
            "mask_pixels": {color: int(mask.sum()) for color, mask in masks.items()},
            "coplanar_background_components": excluded,
            "valid_depth_pixels": int(np.count_nonzero(np.isfinite(frame.depth) & (frame.depth > 0))),
            "source_metadata": frame.metadata}


def save_frame(path, frame):
    check_frame(frame)
    if Path(path).exists():
        raise ValueError("Capture path exists; choose a new output directory")
    np.savez_compressed(path, schema_version=np.array(1), frame_id=np.array(FRAME),
        rgb=frame.rgb, depth_m=frame.depth, points_depth_optical_m=frame.points_optical,
        focal_px=np.array(frame.focal_px), sensor_id=np.array(frame.sensor_id), sequence=np.array(frame.sequence),
        observed_at_s=np.array(frame.observed_at_s), received_at_s=np.array(frame.received_at_s),
        metadata_json=np.array(json.dumps(frame.metadata, allow_nan=False)))


def load_frame(path):
    with np.load(path, allow_pickle=False) as saved:
        required = {"schema_version", "frame_id", "sensor_id", "observed_at_s", "received_at_s", "sequence",
                    "rgb", "depth_m", "points_depth_optical_m", "focal_px", "metadata_json"}
        if not {"schema_version", "frame_id"}.issubset(saved.files):
            raise ValueError("Replay is not a preview capture: explicit depth-optical schema metadata is missing")
        if int(saved["schema_version"]) != 1 or str(saved["frame_id"]) != FRAME:
            raise ValueError("Replay requires explicit depth-optical frame and schema_version=1")
        if not required.issubset(saved.files):
            raise ValueError("Replay capture is missing detector inputs: " + str(sorted(required.difference(saved.files))))
        frame = CameraFrame(str(saved["sensor_id"]), float(saved["observed_at_s"]), float(saved["received_at_s"]),
            int(saved["sequence"]), saved["rgb"].copy(), saved["depth_m"].copy(),
            saved["points_depth_optical_m"].copy(), float(saved["focal_px"]), json.loads(str(saved["metadata_json"])))
    check_frame(frame)
    return frame


def _center_pixels(frame, report, masks):
    """Project via measured camera rays, including the SDK's lens distortion."""
    valid = np.isfinite(frame.depth) & (frame.depth > 0)
    if report.get("max_depth_m") is not None:
        valid &= frame.depth <= report["max_depth_m"]
    for color, mask in masks.items():
        detections = [item for item in report["detections"] if item["color"] == color]
        if not detections:
            continue
        rows, cols = np.nonzero(mask & valid)
        points = frame.points_optical[rows, cols]
        for item in detections:
            center = np.asarray(item["position"])
            if center[2] <= 0:
                continue
            # Only compare measured samples in this cube's physical neighborhood.
            nearby = np.flatnonzero(np.max(np.abs(points - center), axis=1) <= report["cube_size_m"])
            if not len(nearby):
                continue
            rays = points[nearby, :2] / points[nearby, 2:3]
            offset = rays - center[:2] / center[2]
            index = nearby[np.argmin(np.einsum("ij,ij->i", offset, offset))]
            yield color, int(cols[index]), int(rows[index])


def render_preview(frame, report, *, show_masks=True):
    """Show measured counts and one marker per supported detection."""
    masks = color_masks(frame.rgb)
    width = 640 if show_masks else 800
    height = max(1, round(frame.rgb.shape[0] * width / frame.rgb.shape[1]))
    left = cv2.resize(frame.rgb, (width, height), interpolation=cv2.INTER_AREA)
    image = np.full((height + 132, width * (2 if show_masks else 1), 3), [12, 20, 28], np.uint8)
    image[52:52 + height, :width] = left
    def text(value, x, y, color=(225, 235, 245), scale=.55):
        cv2.putText(image, value, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
    text("RGB-D detections", 15, 32, scale=.78)
    limit = report.get("max_depth_m")
    text("Full depth range" if limit is None else f"Measured depth <= {limit:g} m", 280, 32, scale=.62)
    if show_masks:
        mask_rgb = np.zeros_like(frame.rgb)
        for color, value in PALETTE.items():
            mask_rgb[masks[color]] = value
        image[52:52 + height, width:] = cv2.resize(mask_rgb, (width, height), interpolation=cv2.INTER_NEAREST)
        text("Color masks", width + 15, 32, scale=.78)
    for color, col, row in _center_pixels(frame, report, masks):
        x = int((col + .5) * width / frame.rgb.shape[1])
        y = 52 + int((row + .5) * height / frame.rgb.shape[0])
        cv2.circle(image, (x, y), 4, (18, 18, 18), 3, cv2.LINE_AA)
        cv2.circle(image, (x, y), 4, (255, 255, 255), 1, cv2.LINE_AA)
        letter = color[0].upper()
        anchor = (min(x + 7, width - 15), max(y + 4, 65))
        cv2.putText(image, letter, anchor, cv2.FONT_HERSHEY_SIMPLEX, .48, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(image, letter, anchor, cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 255, 255), 1, cv2.LINE_AA)
    y = height + 85
    text(f"Total   {len(report['detections'])}", 15, y, scale=.85)
    for index, (color, value) in enumerate(PALETTE.items()):
        text(f"{color.capitalize()}   {report['counts'][color]}", 170 + 160 * index, y, value, .85)
    provenance = "Synthetic test" if frame.metadata.get("source_kind") == "synthetic_test" else report["mode"]
    text(f"{provenance}   |   Frame {frame.sequence}   |   Cube edge {report['cube_size_m'] * 1000:g} mm",
         15, y + 30)
    return image


def write_result(folder, frame, report, index):
    stem = f"capture_{index:06d}"
    save_frame(folder / (stem + ".npz"), frame)
    (folder / (stem + ".json")).write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    image = render_preview(frame, report)
    success, encoded = cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    if not success:
        raise RuntimeError("Could not encode preview")
    (folder / (stem + ".png")).write_bytes(encoded.tobytes())
    pending = folder / "latest.pending.png"
    pending.write_bytes(encoded.tobytes()); pending.replace(folder / "latest.png")
    (folder / "index.html").write_text("""<!doctype html><meta charset="utf-8"><title>Local cube detector preview</title>
<style>body{background:#0c141c;color:#dfeaf6;font:16px sans-serif;margin:20px}img{max-width:100%}</style>
<h2>Single-camera detector preview</h2><p>Camera-local coordinates only. No OTS registration or task-state inference.</p>
<img id="preview" src="latest.png" alt="RGB, masks and anonymous local detections">
<script>setInterval(()=>{document.getElementById('preview').src='latest.png?t='+Date.now()},1000)</script>
""", encoding="utf-8")


class PreviewWindow:
    """One reusable desktop window. Pillow/Tk also works with headless OpenCV."""
    def __init__(self, title="HoloSync | RealSense cube detection"):
        import tkinter as tk
        from PIL import Image, ImageTk

        self.root = tk.Tk()
        self.root.title(title)
        self.root.configure(bg="#0c141c")
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        for key in ("<Escape>", "<KeyPress-q>", "<KeyPress-Q>"):
            self.root.bind(key, lambda event: self.close())
        self.image_label = tk.Label(self.root, bg="#0c141c", borderwidth=0,
                                    highlightthickness=0, padx=0, pady=0)
        self.image_label.pack()
        self.status = tk.Label(self.root, text="Waiting for RGB-D", bg="#0c141c", fg="#dfeaf6",
                               font=("Segoe UI", 11), anchor="w", padx=12, pady=6)
        self.status.pack(fill="x")
        self._image, self._image_tk = Image, ImageTk
        self._photo = None
        self._closed = False

    def waiting(self, message):
        self.image_label.configure(image="")
        self._photo = None
        self.status.configure(text=message)

    def show(self, image_rgb, status="Latest accepted frame    |    Q or Esc to close"):
        image = self._image.fromarray(image_rgb)
        image.thumbnail((max(100, self.root.winfo_screenwidth() - 50),
                         max(100, self.root.winfo_screenheight() - 120)), self._image.Resampling.LANCZOS)
        if self._photo is None or image.size != (self._photo.width(), self._photo.height()):
            self._photo = self._image_tk.PhotoImage(image, master=self.root)
            self.image_label.configure(image=self._photo)
        else:
            self._photo.paste(image)
        self.status.configure(text=status)

    def pump(self):
        if not self._closed:
            self.root.update()
        return not self._closed

    def close(self):
        if not self._closed:
            self._closed = True
            self.root.destroy()


def wait_preview(seconds, window):
    if window is None:
        time.sleep(seconds)
        return True
    deadline = time.monotonic() + seconds
    while window.pump():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return True
        time.sleep(min(.03, remaining))
    return False


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list-devices", action="store_true", help="inventory only; does not start streams")
    parser.add_argument("--serial", help="RealSense serial; optional only when exactly one camera is connected")
    parser.add_argument("--input", type=Path, help="replay a capture_*.npz without opening hardware")
    parser.add_argument("--cube-size-mm", type=float, help="measured physical cube edge; required for detection")
    parser.add_argument("--max-depth-m", type=float, help="optional upper bound on measured optical Z in metres (up to 10)")
    parser.add_argument("--output", type=Path, help="save reproducible snapshots to a new folder instead of opening the window")
    parser.add_argument("--profile", type=int, nargs=3, default=[640, 480, 30], metavar=("WIDTH", "HEIGHT", "FPS"))
    parser.add_argument("--frames", type=int, help="stop after N accepted frames; default continuous live, one in save mode")
    parser.add_argument("--period", type=float, help="pause between frames in seconds; default 0 live or 0.5 in save mode")
    args = parser.parse_args(argv)
    if args.list_devices:
        if args.input or args.serial:
            parser.error("--list-devices is separate from capture/replay")
        print(json.dumps(list_realsense_devices(), indent=2))
        return 0
    if args.cube_size_mm is None or not math.isfinite(args.cube_size_mm) or not 10 <= args.cube_size_mm <= 150:
        parser.error("--cube-size-mm requires the measured edge in 10..150 mm")
    try:
        check_max_depth(args.max_depth_m)
    except ValueError as exc:
        parser.error(str(exc))
    if args.period is None:
        args.period = .5 if args.output else 0.
    if (args.frames is not None and args.frames < 1) or not math.isfinite(args.period) or args.period < 0 or any(v <= 0 for v in args.profile):
        parser.error("frames/profile must be positive and period finite/nonnegative")
    if args.input and (args.serial or args.frames not in (None, 1)):
        parser.error("replay uses one NPZ input and no serial")
    folder = args.output
    if folder is not None:
        folder.mkdir(parents=True, exist_ok=False)
    limit = args.frames if args.frames is not None else (1 if folder is not None else None)
    camera = None
    window = None
    try:
        if args.input:
            frame = load_frame(args.input)
            report = analyze(frame, args.cube_size_mm / 1000, max_depth_m=args.max_depth_m)
            if folder is None:
                window = PreviewWindow()
                window.show(render_preview(frame, report, show_masks=False))
                print(f"Replay | counts={report['counts']}", flush=True)
                while window.pump():
                    time.sleep(.03)
            else:
                write_result(folder, frame, report, 0)
        else:
            devices = list_realsense_devices()
            serial = args.serial or (devices[0]["serial"] if len(devices) == 1 else None)
            if serial is None or serial not in {device["serial"] for device in devices}:
                raise ValueError("Select an attached camera with --serial (see --list-devices)")
            spec = {"sensor_id": "preview-camera", "serial": serial,
                    "depth_profile": args.profile, "color_profile": args.profile}
            acquisition = {"max_rgb_depth_skew_s": .035, "max_frame_age_s": .5}
            if folder is None:
                window = PreviewWindow()
                window.waiting("Starting camera and warming timestamps    |    Q or Esc to close")
                if not window.pump():
                    return 0
            camera = RealSenseCamera(spec, acquisition, GlobalTimeMapper(.02))
            print(json.dumps(camera.start(), indent=2))
            if not wait_preview(3., window):
                return 0
            if folder is not None:
                print(f"Preview: {folder.resolve() / 'index.html'}", flush=True)
            index = 0
            previous_counts = None
            while limit is None or index < limit:
                # With global time enabled the SDK may take several seconds
                # after opening USB streams to produce its first current frame.
                deadline = time.monotonic() + (30 if index == 0 else 10)
                last_reason = None
                while True:
                    if window is not None and not window.pump():
                        return 0
                    try:
                        frame = camera.read()
                        break
                    except ValueError as exc:
                        reason = str(exc)
                        if reason != last_reason:
                            print(f"Waiting for a fresh RGB-D frame: {reason}", flush=True)
                            last_reason = reason
                        if window is not None:
                            window.waiting(f"Waiting for a fresh RGB-D frame: {reason}")
                        if time.monotonic() >= deadline:
                            raise RuntimeError(f"No acceptable RGB-D frame: {exc}") from exc
                report = analyze(frame, args.cube_size_mm / 1000, mode="real_camera_local_preview",
                                 max_depth_m=args.max_depth_m)
                if window is not None:
                    window.show(render_preview(frame, report, show_masks=False))
                    if not window.pump():
                        return 0
                else:
                    write_result(folder, frame, report, index)
                if previous_counts != report["counts"]:
                    print(f"Frame {frame.sequence} | counts={report['counts']} | total={len(report['detections'])}",
                          flush=True)
                    previous_counts = report["counts"]
                index += 1
                if (limit is None or index < limit) and not wait_preview(args.period, window):
                    return 0
    except KeyboardInterrupt:
        return 0
    finally:
        try:
            if camera is not None:
                camera.close()
        finally:
            if window is not None:
                window.close()
    if folder is not None:
        print(f"Preview: {folder.resolve() / 'index.html'}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"Preview stopped: {exc}", file=sys.stderr)
        raise SystemExit(2)
