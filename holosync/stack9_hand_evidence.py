"""Stopped-review diagnostics for Stack9. These observations never clear a path.

A candidate is projected into its contributing RGB views. Two independent
observations are reported: local OpenPose response and optical depth support
for the proposed cube. Neither a hand response nor absent/inconsistent depth
means an obstacle has disappeared. No track or safety state is changed here.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
from threading import Lock
import time

import cv2
import numpy as np

from .parallel_depth import DepthProjector
from .spatial import RigidTransform
from .stack9_event_frames import load_event_frames


# Only the local, known OpenPose graphs are supported. OpenCV 5 no longer
# imports Caffe. Map their five operators to ONNX in memory so the same DNN
# runtime can be used without downloading models or caching derived weights.
_ROOT = (
    Path(__file__).resolve().parents[1] / "from_ubuntu/src/src/openpose_ros2/openpose_ros2/openpose/models"
)
_MODELS = {
    "hand": (
        "hand/pose_iter_102000.caffemodel",
        (224, 224),
        "f313aa5ef031ac91606e1a0383daa14be241a6e1a91c1155283dd28503c79c2d",
        "d722796d87f251aadf8eb1af9dca03b3732e8a1d1bb524961a29c8e5073a8251",
    ),
    "body": (
        "pose/body_25/pose_iter_584000.caffemodel",
        (640, 360),
        "44e3d7ebd8c8b62d4366d67127f1b562611a9e8fd0f4f3cdeeb4bb4a6ed12be6",
        "44d6ed3a5268d8d41ca59b3a040491277d876975c3234d82cf7ec0539b4b1f61",
    ),
}


def _number(data, i):
    value = 0
    for shift in range(0, 70, 7):
        byte = data[i]
        i += 1
        value |= (byte & 0x7F) << shift
        if byte < 128:
            return value, i
    raise ValueError("invalid varint")


def _fields(data):
    """Yield length-delimited fields in the two pinned Caffe protobufs."""
    i = 0
    while i < len(data):
        tag, i = _number(data, i)
        field, wire = divmod(tag, 8)
        if wire == 0:
            _, i = _number(data, i)
        elif wire in (1, 5):
            i += 8 if wire == 1 else 4
        elif wire == 2:
            size, i = _number(data, i)
            yield field, data[i : i + size]
            i += size
        else:
            raise ValueError("invalid wire type")


def _weights(data):
    """Caffe NetParameter.layer -> LayerParameter.blobs -> BlobProto."""
    weights = {}
    for key, layer in _fields(memoryview(data)):
        if key != 100:
            continue
        blobs = []
        for tag, value in _fields(layer):
            if tag == 1:
                name = bytes(value).decode()
            if tag != 7:
                continue
            fields = dict(_fields(value))
            dims = dict(_fields(fields[7]))[1]
            shape = []
            i = 0
            while i < len(dims):
                n, i = _number(dims, i)
                shape.append(n)
            blobs.append(np.frombuffer(fields[5], dtype="<f4").reshape(shape))
        if blobs:
            weights[name] = blobs
    return weights


def _var(x):
    return bytes([x]) if x < 128 else bytes([128 | (x & 127)]) + _var(x >> 7)


def _v(n, x):
    return _var(n * 8) + _var(x)


def _b(n, x):
    if isinstance(x, str):
        x = x.encode()
    return _var(n * 8 + 2) + _var(len(x)) + x


def _value(n, c, h, w):
    dims = b"".join(_b(1, _v(1, k)) for k in (1, c, h, w))
    return _b(1, n) + _b(2, _b(1, _v(1, 1) + _b(2, dims)))


def _attr(name, values):
    if isinstance(values, int):
        return _b(5, _b(1, name) + _v(3, values) + _v(20, 2))
    return _b(5, _b(1, name) + b"".join(_v(8, v) for v in values) + _v(20, 7))


def _onnx(spec, weights, size):
    """ONNX ModelProto (opset 11), static NCHW, Caffe graph in file order."""

    nodes = []
    tensors = []
    producers = {"image": "image"}
    channels = 22 if "Mconv7_stage6" in weights else 78
    for block in re.split(r"(?m)^layer\s*\{", re.sub(r"#.*", "", spec))[1:]:
        def first(field):
            return re.search(r"\b" + field + r':\s*"([^"]+)"', block)[1]

        name, kind = first("name"), first("type")
        params = {
            k: int(v) for k, v in re.findall(r"\b(kernel_size|stride|pad|axis|dilation):\s*(\d+)", block)
        }
        op = {
            "Pooling": "MaxPool",
            "ReLU": "Relu",
            "PReLU": "PRelu",
            "Convolution": "Conv",
            "Concat": "Concat",
        }[kind]
        inputs = [producers[x] for x in re.findall(r'\bbottom:\s*"([^"]+)"', block)]
        for idx, arr in enumerate(weights.get(name, [])):
            key = name + "_w" + str(idx)
            inputs.append(key)
            if kind == "PReLU":
                arr = arr.reshape(-1, 1, 1)
            tensor = b"".join(_v(1, n) for n in arr.shape) + _v(2, 1) + _b(8, key) + _b(9, arr.tobytes())
            tensors.append(_b(5, tensor))
        node = b"".join(_b(1, n) for n in inputs) + _b(2, name) + _b(3, name) + _b(4, op)
        if kind in ("Convolution", "Pooling"):
            node += (
                _attr("kernel_shape", [params["kernel_size"]] * 2)
                + _attr("pads", [params.get("pad", 0)] * 4)
                + _attr("strides", [params.get("stride", 1)] * 2)
            )
        elif kind == "Concat":
            node += _attr("axis", 1)
        nodes.append(_b(1, node))
        producers[first("top")] = name
    w, h = size
    graph = (
        b"".join(nodes)
        + _b(2, "pose")
        + b"".join(tensors)
        + _b(11, _value("image", 3, h, w))
        + _b(12, _value(name, channels, h // 8, w // 8))
    )
    return _v(1, 7) + _b(7, graph) + _b(8, _v(2, 11))


def _load_model(kind):
    filename, size, model_hash, spec_hash = _MODELS[kind]
    path = _ROOT / filename
    spec = path.with_name("pose_deploy.prototxt").read_bytes()
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != model_hash or hashlib.sha256(spec).hexdigest() != spec_hash:
        raise ValueError("Unsupported local OpenPose model or graph")
    packed = _onnx(spec.decode(), _weights(data), size)
    del data
    return cv2.dnn.readNetFromONNX(np.frombuffer(packed, np.uint8))


class HandModels:
    """Lazy CPU inference. Reuse at a stopped review, outside motion control."""

    def __init__(self):
        self._nets = {}
        self._lock = Lock()

    def _peaks(self, kind, rgb):
        with self._lock:
            if kind not in self._nets:
                self._nets[kind] = _load_model(kind)
            net = self._nets[kind]
            blob = cv2.dnn.blobFromImage(rgb, 1 / 256, _MODELS[kind][1], (128, 128, 128), swapRB=True)
            net.setInput(blob)
            maps = net.forward()[0]
        # OpenPose stage peaks are evidence, not calibrated probabilities.
        peaks = {}
        for index, channel in enumerate(maps[: 21 if kind == "hand" else 25]):
            _, score, _, (x, y) = cv2.minMaxLoc(channel)
            if math.isfinite(score) and score >= 0.14:
                peaks[index] = (
                    (x + 0.5) * rgb.shape[1] / channel.shape[1],
                    (y + 0.5) * rgb.shape[0] / channel.shape[0],
                    score,
                )
        return peaks

    def observe(self, rgb, uv):
        u, v = uv
        # Candidate-centred hand crop, ~255 px at 1080p. A body elsewhere
        # in the image alone cannot label a cube on the work surface.
        side = max(31, round(min(rgb.shape[:2]) * 0.235)) | 1
        patch = cv2.getRectSubPix(rgb, (side, side), (u, v))
        hand = {
            i: (x + u - side // 2, y + v - side // 2, s)
            for i, (x, y, s) in self._peaks("hand", patch).items()
            if 0 <= x + u - side // 2 < rgb.shape[1] and 0 <= y + v - side // 2 < rgb.shape[0]
        }
        body = self._peaks("body", rgb)
        near = {i for i, (x, y, s) in body.items() if math.hypot(x - u, y - v) < side * 0.55}
        fingers = {(i - 1) // 4 for i in hand if i}
        spread = max(
            (math.hypot(x - a, y - b) for x, y, _ in hand.values() for a, b, _ in hand.values()), default=0
        )
        possible_hand = (
            len(hand) >= 5
            and len(fingers) >= 2
            and spread > side * 0.12
            and any(math.hypot(x - u, y - v) < side * 0.40 for x, y, _ in hand.values())
        )
        return {
            "model": "OpenPose hand + BODY_25",
            "hand_crop_side_px": side,
            "hand_keypoints": hand,
            "body_keypoints": body,
            "nearby_body_indices": sorted(near),
            "possible_hand": possible_hand,
            "possible_person": bool(near and len(body) >= 3),
        }


def _project(config, sensor, xyz_mm, rgb, meta):
    spec = next((c for c in config["cameras"] if c["sensor_id"] == sensor), None)
    if spec is None or (spec.get("serial") and spec["serial"] != meta.get("serial")):
        raise ValueError("Camera identity mismatch")
    k = meta["sdk_color_intrinsics"]
    size = [k["width"], k["height"]]
    if (
        list(spec["color_profile"][:2]) != size
        or rgb.shape != (size[1], size[0], 3)
        or rgb.dtype != np.uint8
        or min(k["fx"], k["fy"]) <= 0
        or any(k["coeffs"])
        or not all(math.isfinite(k[key]) for key in ("fx", "fy", "ppx", "ppy"))
    ):
        raise ValueError("Invalid native RGB profile")
    work = RigidTransform(**config["world_reference"]["ots_from_workcell"])
    camera = work.compose(RigidTransform(**spec["T_workcell_camera"])).inverse()
    r, t = np.asarray(meta["depth_to_color_rotation"]), np.asarray(meta["depth_to_color_translation_m"])
    if (
        r.shape != (3, 3)
        or not np.allclose(r.T @ r, np.eye(3), atol=1e-5)
        or np.linalg.det(r) < 0
        or t.shape != (3,)
    ):
        raise ValueError("Invalid imager extrinsics")
    x, y, z = r @ camera.point(np.asarray(xyz_mm) * 0.001) + t
    if not np.isfinite([x, y, z]).all() or z <= 0:
        raise ValueError("Candidate behind imager or invalid")
    u, v = k["fx"] * x / z + k["ppx"], k["fy"] * y / z + k["ppy"]
    if not (0 <= u < size[0] and 0 <= v < size[1]):
        raise ValueError("Candidate outside image")
    return (float(u), float(v)), float(z * 1000)


def _depth_report(depth, meta, uv, z_mm, side, max_skew):
    if depth is None:
        return {"status": "missing"}
    captured = meta.get("depth_capture_monotonic_s")
    if captured is None:
        return {"status": "untimed"}
    skew = abs(captured - meta["color_capture_monotonic_s"])
    if not math.isfinite(skew) or skew > max_skew:
        return {"status": "skew"}
    k = meta["sdk_color_intrinsics"]
    if depth.dtype == np.uint16:
        depth = DepthProjector().project(depth, meta)
    if not np.issubdtype(depth.dtype, np.floating) or depth.shape != (k["height"], k["width"]):
        raise ValueError("Expected native Z16 or RGB-grid optical Z metres")
    u, v = uv
    # A small disk avoids mixing side faces and background at the silhouette.
    radius = max(2.0, 0.35 * min(k["fx"], k["fy"]) * side / z_mm)
    x0, y0 = max(0, int(u - radius)), max(0, int(v - radius))
    patch = depth[y0 : int(v + radius) + 1, x0 : int(u + radius) + 1]
    yy, xx = np.ogrid[: patch.shape[0], : patch.shape[1]]
    valid = ((xx + x0 - u) ** 2 + (yy + y0 - v) ** 2 <= radius**2) & np.isfinite(patch) & (patch > 0)
    values = patch[valid] * 1000.0
    # Diagnostic support interval for a visible cube surface, allowing all
    # orientations and a 9 mm registration tolerance. No control threshold.
    low, high = z_mm - math.sqrt(3) * side / 2 - 9.0, z_mm + 9.0
    status = "insufficient"
    near, far = int(np.count_nonzero(values < low)), int(np.count_nonzero(values > high))
    support = int(values.size) - near - far
    if values.size >= 4:
        for name, count in (("supported", support), ("nearer", near), ("farther", far)):
            if count >= values.size * 2 / 3:
                status = name
                break
    median = float(np.median(values)) if values.size else None
    return {
        "status": status,
        "n": int(values.size),
        "nearer": near,
        "farther": far,
        "inside": support,
        "interval_mm": [low, high],
        "radius_px": radius,
        "median_z_mm": median,
        "measured_minus_predicted_mm": median - z_mm if median is not None else None,
        "depth_capture_monotonic_s": captured,
        "rgb_depth_skew_ms": skew * 1000,
    }


def _consistency(views, max_skew):
    rows = [v for v in views if v.get("depth", {}).get("status") in {"supported", "nearer", "farther"}]
    if len(rows) < 2:
        return "insufficient"
    captures = [v["color_capture_monotonic_s"] for v in rows]
    captures.extend(v["depth"]["depth_capture_monotonic_s"] for v in rows)
    if max(captures) - min(captures) > max_skew:
        return "insufficient"
    support = sum(v["depth"]["status"] == "supported" for v in rows)
    if support == len(rows):
        return "supported"
    return "mixed" if support else "contradicted"


def _capture_times(track):
    # RGB intersections and single-camera RGB-D store source times separately.
    # In single RGB-D observations source_capture_at_s is the depth time.
    # Never substitute that time, fusion time or PC receipt time.
    times = dict(track.get("image_capture_times_s") or {})
    for sensor, obs in (track.get("camera_observations") or {}).items():
        if obs.get("color_capture_at_s") is not None:
            times.setdefault(sensor, obs["color_capture_at_s"])
    return times


def diagnose_candidate(config, track, frames, *, models=None, cube_side_mm=29.5):
    """Report only. RGB is uint8 RGB. Depth is native Z16, RGB optical Z in m, or None.

    Keys of frames are sensor IDs, values are (rgb, depth, capture metadata).
    Pass a shared HandModels instance to avoid reloads, or False for depth only.
    A temporally adjacent diagnosis cannot be treated as exact-frame evidence.
    """
    start = time.perf_counter()
    models = HandModels() if models is None else models
    acq = config.get("acquisition", {})
    views = {}
    times = _capture_times(track)
    sensors = track.get("sensors") or list(times)
    for sensor in dict.fromkeys(sensors):
        view = views[sensor] = {"framing": "unavailable"}
        if sensor not in frames:
            view["reason"] = "no_image"
            continue
        try:
            rgb, depth, meta = frames[sensor]
            offset = float(meta["color_capture_monotonic_s"] - times[sensor])
            if not math.isfinite(offset) or abs(offset) > acq.get("max_frame_age_s", 0.5):
                raise ValueError("No temporally related exposure")
            uv, z_mm = _project(config, sensor, track["xyz_mm"], rgb, meta)
            view.update(
                framing="exact" if offset == 0 else "adjacent",
                offset_ms=offset * 1000,
                uv=uv,
                expected_z_mm=z_mm,
                color_capture_monotonic_s=meta["color_capture_monotonic_s"],
                color_frame_number=meta.get("color_frame_number"),
            )
        except (ValueError, TypeError, AttributeError, KeyError, IndexError) as exc:
            view["reason"] = str(exc)[:160]
            continue
        try:
            view["depth"] = _depth_report(
                depth, meta, uv, z_mm, cube_side_mm, acq.get("max_rgb_depth_skew_s", 0.035)
            )
        except (ValueError, TypeError, AttributeError, KeyError, IndexError) as exc:
            view["depth"] = {"status": "invalid", "reason": str(exc)[:160]}
        if models is not False:
            try:
                view["pose"] = models.observe(rgb, uv)
            except (OSError, ValueError, RuntimeError, cv2.error, KeyError, IndexError, MemoryError) as exc:
                view["model_error"] = str(exc)[:180]
    seen = [v for v in views.values() if v["framing"] != "unavailable"]
    exact = [v for v in seen if v["framing"] == "exact"]
    if not seen:
        framing = "unavailable"
    elif len(seen) != len(views):
        framing = "partial"
    else:
        framing = "exact" if len(exact) == len(seen) else "adjacent"
    if any(v.get("pose", {}).get("possible_hand") for v in seen):
        classification = "possible_hand"
    elif any(v.get("pose", {}).get("possible_person") for v in seen):
        classification = "possible_person"
    elif seen:
        classification = "possible_hand_or_object"
    else:
        classification = "unverified"
    skew = acq.get("max_camera_skew_s", 0.035)
    consistency = _consistency(seen, skew)
    return {
        "classification": classification,
        "framing": framing,
        "views": views,
        "depth_consistency": consistency,
        "exact_depth_consistency": _consistency(exact, skew),
        "summary": f"{classification}, {framing} RGB, depth {consistency}. Obstacle retained.",
        "elapsed_ms": (time.perf_counter() - start) * 1000,
        "motion_authorized": False,
        "entry_authorized": False,
    }


def load_archived_views(session, track, *, phase="nearest"):
    """Prefer event exposures. Before/after request strictly bracketing frames."""
    if phase not in {"nearest", "before", "after", "exact"}:
        raise ValueError("phase must be nearest, before, after or exact")
    folder = Path(session) / "images"
    times = _capture_times(track)
    frames = (
        load_event_frames(folder, dict(track, image_capture_times_s=times))
        if phase in {"nearest", "exact"}
        else {}
    )
    for sensor, capture in times.items():
        if sensor in frames or not re.fullmatch(r"[\w-]+", sensor):
            continue
        path = folder / sensor / "frames.jsonl"
        if not path.is_file():
            continue
        best = None
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
                dt = row["source"]["color_capture_monotonic_s"] - capture
                if row["sensor_id"] != sensor or not math.isfinite(dt) or not row.get("native_rgb"):
                    continue
                if (
                    (phase == "before" and dt >= 0)
                    or (phase == "after" and dt <= 0)
                    or (phase == "exact" and dt != 0)
                ):
                    continue
                if best is None or abs(dt) < best[0]:
                    best = abs(dt), row
            except (TypeError, KeyError, ValueError):
                continue
        if best is None or best[0] > 0.5:
            continue
        row = best[1]
        bgr = cv2.imread(str(path.parent / Path(row["native_rgb"]).name))
        if bgr is None:
            continue
        z16 = None
        if row.get("depth_mm"):
            z16 = cv2.imread(str(path.parent / Path(row["depth_mm"]).name), cv2.IMREAD_UNCHANGED)
        frames[sensor] = (
            cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
            z16,
            dict(row["source"], depth_units_m=0.001),
        )
    return frames
