"""Generate a camera measurement worksheet from fixed AprilGrid and surveyed tag centers."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from holosync.color_sort_calibration import calibrate_camera
from holosync.native_tag_points import NativeTagPoints
from tools.capture_color_sort_calibration import CAMERA_FRAME, checked_depth_pixel


DICTIONARIES = ("DICT_APRILTAG_16h5", "DICT_APRILTAG_25h9", "DICT_APRILTAG_36h10", "DICT_APRILTAG_36h11")
BOARD_FRAME = "bottom_left_pattern_corner_x_right_y_up_z_above_print"


def layout_template():
    return {
        "schema_version": 1, "source_kind": "measured_points", "dictionary": "",
        "method": "planar_pnp", "marker_border_bits": 1,
        "board_frame": BOARD_FRAME, "tag_size_mm": 55.0, "tag_gap_mm": 16.5,
        "id_rows_top_to_bottom": [[None] * 6 for _ in range(6)],
        "auxiliary_tags": [], "fit_ids": [], "validation_ids": [],
        "independent_validation": False, "measurement_description": "",
        "instructions": [
            "Choose the confirmed OpenCV AprilTag dictionary: " + ", ".join(DICTIONARIES) + ".",
            "Read IDs row by row, left to right, viewing the printed face with workcell +Y pointing up in the drawing.",
            "Workcell origin is the lower-left outer black-pattern corner of the entire grid, not the plate edge.",
            "The fixed board print surface defines Z=0. Keep the board, cameras and all targets still across frames.",
            "Each auxiliary_tags row: {id: integer, center_workcell_mm: [x,y,z]}. Survey centers relative to this board.",
            "planar_pnp uses >=4 well-spread grid IDs for fit and >=3 separate grid IDs for measured validation.",
            "For planar_pnp, observation_image=native_color reads original RGB tag corners and the measured local depth. The default depth_pixels_rgb reads tags on the depth pixel grid.",
            "For depth_point_pairs also survey raised targets to obtain >=4 noncoplanar fit centers.",
            "Reserve validation IDs before acquisition. Held-out elevated targets can additionally test working height.",
            "Use only selected IDs that can be seen over the recorded views, and define all selected targets in advance.",
        ],
    }


def targets_from_layout(layout):
    if (not isinstance(layout, dict) or type(layout.get("schema_version")) is not int or layout["schema_version"] != 1
            or layout.get("board_frame") != BOARD_FRAME):
        raise ValueError("Expected a v1 layout with the declared board-frame orientation")
    name = layout.get("dictionary")
    if name not in DICTIONARIES:
        raise ValueError("Set dictionary to the confirmed AprilTag family of the physical board")
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))
    rows = layout.get("id_rows_top_to_bottom")
    if not isinstance(rows, list) or len(rows) != 6 or any(not isinstance(r, list) or len(r) != 6 for r in rows):
        raise ValueError("Provide the full 6x6 physical ID layout")
    if layout.get("tag_size_mm") != 55.0 or layout.get("tag_gap_mm") != 16.5:
        raise ValueError("This 6x6 board requires 55 mm tag size and 16.5 mm clear gap")
    centers = {}

    def add(marker_id, xyz):
        if type(marker_id) is not int or not 0 <= marker_id < dictionary.bytesList.shape[0] or marker_id in centers:
            raise ValueError(f"Missing, duplicate or out-of-dictionary target ID: {marker_id}")
        if (not isinstance(xyz, list) or len(xyz) != 3 or not all(type(v) in (int, float) for v in xyz)
                or not np.isfinite(xyz).all()):
            raise ValueError(f"Invalid center_workcell_mm for ID {marker_id}")
        centers[marker_id] = xyz

    for row, row_ids in enumerate(rows):
        for col, marker_id in enumerate(row_ids):
            add(marker_id, [27.5 + 71.5 * col, 27.5 + 71.5 * (5-row), 0.0])
    extra = layout.get("auxiliary_tags")
    if not isinstance(extra, list) or not all(isinstance(tag, dict) for tag in extra):
        raise ValueError("Expected auxiliary_tags containing surveyed centers")
    for tag in extra:
        add(tag.get("id"), tag.get("center_workcell_mm"))
    selected = {}
    for split, minimum in (("fit", 4), ("validation", 3)):
        ids = layout.get(split + "_ids")
        if not isinstance(ids, list) or len(ids) < minimum:
            raise ValueError(f"Reserve at least {minimum} distinct {split} target IDs")
        for marker_id in ids:
            if type(marker_id) is not int or marker_id not in centers or marker_id in selected:
                raise ValueError(f"Unknown, duplicate or overlapping selected ID: {marker_id}")
            selected[marker_id] = split
    description = layout.get("measurement_description")
    if layout.get("independent_validation") is not True or not isinstance(description, str) or not description.strip():
        raise ValueError("Confirm pre-reserved validation IDs and document the surveyed fixture")
    if layout.get("source_kind") not in ("measured_points", "synthetic_test"):
        raise ValueError("Unknown layout source_kind")
    return dictionary, centers, selected


def tag_center(corners):
    """Projective center is the diagonal intersection, including when viewed obliquely."""
    pts = np.column_stack((corners.reshape(4, 2), np.ones(4)))
    center = np.cross(np.cross(pts[0], pts[2]), np.cross(pts[1], pts[3]))
    if abs(center[2]) < 1e-10:
        raise ValueError("Degenerate tag corner geometry")
    return center[:2] / center[2]


def normalized_tag_center(corners, points):
    """Interpolate SDK deprojected optical rays, then intersect diagonals in the undistorted plane."""
    rays = []
    for u, v in corners.reshape(4, 2):
        x, y = int(np.floor(u)), int(np.floor(v))
        patch = points[y:y+2, x:x+2]
        if patch.shape != (2, 2, 3) or not np.isfinite(patch).all() or np.any(patch[:, :, 2] <= .01):
            raise ValueError("Missing SDK optical rays at a detected corner")
        xy = patch[:, :, :2] / patch[:, :, 2:]
        dx, dy = float(u-x), float(v-y)
        rays.append((1-dy)*((1-dx)*xy[0,0]+dx*xy[0,1]) + dy*((1-dx)*xy[1,0]+dx*xy[1,1]))
    return tag_center(np.asarray(rays))


def measure_tag_points(layout, frames, sensor_id, serial):
    """Extract the measured worksheet without making an acceptance decision."""
    dictionary, targets, selected = targets_from_layout(layout)
    method = layout.get("method", "depth_point_pairs")
    if method not in ("depth_point_pairs", "planar_pnp"):
        raise ValueError("Choose planar_pnp or depth_point_pairs")
    observation_image = layout.get("observation_image", "depth_pixels_rgb")
    if observation_image not in ("native_color", "depth_pixels_rgb"):
        raise ValueError("Unknown observation_image in tag layout")
    if observation_image == "native_color" and method != "planar_pnp":
        raise ValueError("Native RGB observations require planar_pnp")
    if not isinstance(serial, str) or not serial.isdigit() or not sensor_id or not sensor_id.strip():
        raise ValueError("Set the actual serial number and sensor ID")
    params = cv2.aruco.DetectorParameters()
    border_bits = layout.get("marker_border_bits", 1)
    if type(border_bits) is not int or border_bits not in (1, 2):
        raise ValueError("marker_border_bits must be 1 or 2 for the printed tags")
    params.markerBorderBits = border_bits
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(dictionary, params)
    captures = []
    hashes = set()
    focal = None
    samples = {marker_id: [] for marker_id in selected}
    for path in map(Path, frames):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in hashes:
            raise ValueError("Duplicate capture; use distinct recorded frames")
        hashes.add(digest)
        if layout["source_kind"] == "measured_points" or method == "planar_pnp":
            record = json.loads((path.parent / "capture.json").read_text(encoding="utf-8-sig"))
            if (not isinstance(record, dict) or record.get("capture_sha256") != digest
                    or record.get("source_frame") != CAMERA_FRAME or not isinstance(record.get("device"), dict)
                    or record["device"].get("serial") != serial):
                raise ValueError(f"Capture record/serial/hash mismatch for {path}")
            if method == "planar_pnp":
                intr = record.get("frame", {}).get("sdk_depth_intrinsics", {})
                values = [intr.get("fx"), intr.get("fy")]
                if not all(type(n) in (float, int) and np.isfinite(n) and n > 0 for n in values):
                    raise ValueError("Expected recorded SDK depth intrinsics for planar PnP")
                if focal is not None and focal != values:
                    raise ValueError("Mixed depth stream intrinsics across calibration frames")
                focal = values
        with np.load(path, allow_pickle=False) as data:
            if str(data["source_frame"].item()) != CAMERA_FRAME or str(data["serial"].item()) != serial:
                raise ValueError(f"Wrong serial or optical frame in {path}")
            rgb, depth, points = (data[k] for k in ("rgb", "depth_m", "points_depth_optical_m"))
            if (rgb.dtype != np.uint8 or rgb.shape != (*depth.shape, 3) or depth.ndim != 2
                    or points.shape != (*depth.shape, 3)):
                raise ValueError("Expected depth-pixel RGB with matching organized optical points and depth")
            native = NativeTagPoints(data, points, depth) if observation_image == "native_color" else None
            gray = cv2.cvtColor(native.rgb if native is not None else rgb, cv2.COLOR_RGB2GRAY)
            corners, ids, _ = detector.detectMarkers(gray)
            seen = set()
            rejected = {}
            for quad, code in zip(corners, [] if ids is None else ids.flatten()):
                marker_id = int(code)
                if marker_id not in selected:
                    continue
                if marker_id in seen:
                    raise ValueError(f"Ambiguous duplicate decoded ID {marker_id} in {path}")
                seen.add(marker_id)
                if native is not None:
                    try:
                        sample = native.measure(quad)
                    except ValueError as exc:
                        rejected[marker_id] = str(exc)
                    else:
                        samples[marker_id].append(dict(frame=len(captures), **sample))
                    continue
                uv = tag_center(quad)
                u, v = (round(float(x)) for x in uv)
                try:
                    xyz, _ = checked_depth_pixel(points, depth, u, v)
                    ray = normalized_tag_center(quad, points) if method == "planar_pnp" else None
                except ValueError as exc:
                    rejected[marker_id] = str(exc)
                    continue
                sample = {"frame": len(captures), "center_uv": uv.tolist(), "pixel_uv": [u, v], "optical_m": xyz}
                if ray is not None:
                    sample["normalized_ray_xy"] = ray.tolist()
                samples[marker_id].append(sample)
            captures.append({"source": str(path.resolve()), "sha256": digest,
                             "selected_tags_detected": sorted(seen), "depth_rejections": rejected})

    missing = [marker_id for marker_id, values in samples.items() if not values]
    if missing:
        reasons = {i: next((c["depth_rejections"][i] for c in captures if i in c["depth_rejections"]),
                           "not detected in the recorded views") for i in missing}
        raise ValueError(f"No valid measured center for preselected IDs: {reasons}")
    output = {
        "schema_version": 1, "sensor_id": sensor_id, "serial": serial, "source_frame": CAMERA_FRAME,
        "target_frame": "workcell_z_up", "camera_units": "m", "workcell_units": "mm",
        "source_kind": layout["source_kind"], "measurement_description": layout["measurement_description"],
        "independent_validation": True, "points": [], "tag_layout": layout, "capture_evidence": captures,
    }
    if method == "planar_pnp":
        output["calibration_method"] = "apriltag_planar_pnp"
        output["sdk_depth_focal_pixels"] = focal
    for marker_id, values in samples.items():
        xyz = np.asarray([v["optical_m"] for v in values])
        median = np.median(xyz, axis=0)
        if np.max(np.linalg.norm(xyz - median, axis=1)) > .005:
            raise ValueError(f"Tag {marker_id}: repeated centers differ from the median by more than 5 mm")
        row = {"id": f"tag-{marker_id}", "split": selected[marker_id], "camera": median.tolist(),
               "workcell": targets[marker_id], "measurements": values}
        if method == "planar_pnp":
            row["normalized_ray_xy"] = np.median([v["normalized_ray_xy"] for v in values], axis=0).tolist()
        output["points"].append(row)
    return output


def prepare_points(layout, frames, sensor_id, serial):
    output = measure_tag_points(layout, frames, sensor_id, serial)
    # Use the same checks here as the registration installer.
    result = calibrate_camera(output)
    if not result["numerical_checks_passed"]:
        raise ValueError(f"Calibration residuals failed: fit {result['fit']}, validation {result['validation']}")
    return output


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--template", action="store_true")
    mode.add_argument("--layout", type=Path)
    p.add_argument("--frames", type=Path, nargs="+", help="frame.npz files from capture_color_sort_calibration.py")
    p.add_argument("--sensor-id")
    p.add_argument("--serial")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    if args.template and any((args.frames, args.sensor_id, args.serial)):
        p.error("Use acquisition arguments with --layout only")
    if args.layout and not all((args.frames, args.sensor_id, args.serial)):
        p.error("--layout requires --frames --sensor-id and --serial")
    try:
        if args.output.exists():
            raise ValueError("Output already exists; use a new filename")
        if args.template:
            out = layout_template()
        else:
            layout = json.loads(args.layout.read_text(encoding="utf-8-sig"))
            out = prepare_points(layout, args.frames, args.sensor_id, args.serial)
        args.output.parent.mkdir(exist_ok=True, parents=True)
        with args.output.open("x", encoding="utf8") as fp:
            json.dump(out, fp, indent=2, allow_nan=False)
            fp.write("\n")
    except (OSError, KeyError, ValueError, cv2.error) as exc:
        p.exit(2, f"AprilTag measurements rejected: {exc}\n")
    print(f"{'Incomplete tag layout' if args.template else 'Checked camera point worksheet'}: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
