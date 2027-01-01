"""Align measured Quest environment depth with passthrough RGB in the headset's local world."""
from __future__ import annotations

import io
import struct
from collections import deque
from dataclasses import dataclass
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from .headset_local import HeadsetTelemetry, finite
from .hl2_rgbd import HL2RGBDFrame, detect_frame
from .color_sort_rgb import color_masks
from tools.preview_quest_camera import parse_frame


SENSOR_ID = "quest-rgbd"
UNITY_TO_PROTOCOL = np.diag([1., 1., -1.])
OPTICAL_TO_UNITY = np.diag([1., -1., 1.])
Y_UP_TO_Z_UP = np.array([[1., 0., 0., 0.], [0., 0., -1., 0.],
                          [0., 1., 0., 0.], [0., 0., 0., 1.]])


class QuestTelemetry(HeadsetTelemetry):
    """Fence the native Unity camera pose to its matching Quest application world."""

    def __init__(self, host, device_id=None):
        super().__init__(host, device_id)
        self.reason = "Waiting for tracked Quest telemetry"
        self.head_poses = deque(maxlen=96)

    def accept_pose(self, message, source, now):
        if (not isinstance(message, dict) or message.get("pose_frame_id") != "unity_center_eye"
                or type(message.get("tracking_valid")) is not bool):
            return False
        ready = message["tracking_valid"]
        previous = self.pose
        same = previous is not None and self._identity(previous) == self._identity(message)
        if ready:
            bound = (previous["sensor_world_bound_time"] if same and previous["tracking_valid"]
                     else message.get("query_time"))
        else:
            bound = 0.
        accepted = super().accept_pose(dict(message, sensor_world_revision=1, sensor_world_ready=ready,
            sensor_world_id=message.get("world_id") if ready else "", sensor_world_bound_time=bound), source, now)
        if not accepted:
            return False
        if not same or not ready or not previous["tracking_valid"]:
            self.head_poses.clear()
        xyz = message.get("position_unity")
        xyzw = message.get("rotation_unity_xyzw")
        if ready and _finite_vector(xyz, 3) and _finite_vector(xyzw, 4) and abs(np.linalg.norm(xyzw) - 1.) <= .005:
            self.head_poses.append((message["query_time"], np.array(xyz), Rotation.from_quat(xyzw)))
        else:
            self.head_poses.clear()
        return True

    def rgb_camera_world_pose(self, meta, payload, exposure):
        """Return a legacy pose override in the renderer's Unity world, or use the native exposure pose."""
        if "camera_pose_space" in meta:
            if meta["camera_pose_space"] != "unity_world":
                raise ValueError("Unsupported Quest camera pose space")
            return None
        # Older clients applied the tracking-space transform twice to the RGB camera.
        # Reconstruct it from independent Unity centre-eye telemetry and this lens's
        # calibrated offset. query_time and exposure are both device Stopwatch seconds.
        before = after = None
        for sample in reversed(self.head_poses):
            if sample[0] <= exposure:
                before = sample
                if sample[0] == exposure:
                    after = sample
                break
            after = sample
        if before is None or after is None or after[0] - before[0] > .100001:
            raise ValueError("Waiting for centre-eye poses bracketing the legacy Quest RGB exposure")
        gap = after[0] - before[0]
        fraction = (exposure - before[0]) / gap if gap else 0.
        pos = before[1] + fraction * (after[1] - before[1])
        # Shortest-arc interpolation, also when the sender changes quaternion sign.
        delta = before[2].inv() * after[2]
        rot = before[2] * Rotation.from_rotvec(fraction * delta.as_rotvec())
        lens = struct.unpack_from("<7f", payload, 92)
        if not np.isfinite(lens).all() or abs(np.linalg.norm(lens[3:]) - 1.) > .005:
            raise ValueError("Invalid Quest RGB lens calibration")
        center = pos + rot.apply(lens[:3])
        orientation = rot * Rotation.from_quat(lens[3:])
        return (*center.tolist(), *orientation.as_quat().tolist())


def _finite_vector(values, size):
    return isinstance(values, (list, tuple)) and len(values) == size and all(finite(v) for v in values)


def capture_times(meta, number, state, received, *, rgb_only=False, rgb_only_mode=False):
    context = state.context(received)
    if (meta.get("cmd") != "holosync_camera_frame" or type(meta.get("frame_id")) is not int
            or meta["frame_id"] != number or meta.get("tracking_valid") is not True
            or meta.get("device_id") != context.device_id or meta.get("local_world_id") != context.world_id
            or meta.get("session_id") != state.pose["session_id"]
            or type(meta.get("sensor_world_revision")) is not int or meta["sensor_world_revision"] != context.revision):
        raise ValueError("QCAM frame metadata, tracking, or world identity mismatch")
    rgb, depth, tx = (meta.get(k) for k in ("capture_device_time_s", "depth_capture_device_time_s", "transmit_device_time_s"))
    if rgb_only and (not finite(depth) or depth != 0):
        raise ValueError("RGB-only frame claims a depth timestamp")
    if rgb_only or rgb_only_mode:
        depth = rgb  # Single physical exposure for both ends of the time fence.
    if not all(finite(x) and x > 0 for x in (rgb, depth, tx)):
        raise ValueError("RGB or depth capture timestamp unavailable")
    if min(rgb, depth) < context.bound_device_time_s or max(rgb, depth) > tx + .002:
        raise ValueError("RGB-D capture outside current tracked interval")
    if abs(depth - rgb) > .15:
        raise ValueError("RGB and depth differ by more than 150 ms")
    mapper = state.mapper(received)
    observed = mapper(min(depth, rgb))
    if not 0 <= received - observed <= .5 or mapper(max(depth, rgb)) > received:
        raise ValueError("RGB-D capture is stale or in the future")
    return context, observed, rgb, depth


def _native_depth(raw, header):
    flags = struct.unpack_from(">i", header, 36)[0]
    if flags & 6 != 6:
        raise ValueError("SDK reprojection or depth conversion unavailable")
    matrix = np.frombuffer(header, dtype=">f4", count=16, offset=120).reshape(4, 4)
    a, b = struct.unpack_from(">ff", header, 184)
    if not np.isfinite(matrix).all() or not np.isfinite([a, b]).all() or abs(a) < 1e-9:
        raise ValueError("Invalid SDK reprojection or depth conversion")
    try:
        inverse = np.linalg.inv(matrix.astype(float))
    except np.linalg.LinAlgError as error:
        raise ValueError("Singular depth reprojection") from error
    with np.errstate(divide="ignore", invalid="ignore"):
        ndc_z = raw.astype(float) * (2. / 65535.) - 1.
        metric = a / (ndc_z + b)
        valid = (raw != 0) & (metric >= .15) & (metric <= 3.) & (abs(ndc_z) <= 1.001)
        h, w = raw.shape
        y, x = np.indices((h, w), dtype=float)
        clip = np.stack(((x + .5) * (2. / w) - 1., (y + .5) * (2. / h) - 1.,
                         ndc_z, np.ones_like(ndc_z)), axis=-1)
        homogeneous = clip @ inverse.T
        valid &= abs(homogeneous[..., 3]) > 1e-8
        world = np.zeros_like(homogeneous[..., :3])
        np.divide(homogeneous[..., :3], homogeneous[..., 3:], out=world, where=valid[..., None])
    return world, valid


def _read_camera(payload, packet, camera_world_pose=None):
    width, height = packet.size
    if min(width, height) < 2:
        raise ValueError("RGB-D resolution outside supported range")
    with Image.open(io.BytesIO(packet.jpeg), formats=("JPEG",)) as image:
        if image.size != packet.size:
            raise ValueError("JPEG dimensions differ from QCAM")
        image.draft("RGB", (max(1, width // 2), max(1, height // 2)))
        pixels = np.asarray(image.convert("RGB"))
    fx, fy, cx, cy = struct.unpack_from("<4f", payload, 40)
    cam_pose = struct.unpack_from("<7f", payload, 64) if camera_world_pose is None else camera_world_pose
    if len(cam_pose) != 7:
        raise ValueError("Invalid QCAM camera pose")
    position, quat = np.array(cam_pose[:3]), np.array(cam_pose[3:])
    if (not np.isfinite([fx, fy, cx, cy, *position, *quat]).all()
            or min(fx, fy) <= 0 or not (0 <= cx <= width and 0 <= cy <= height)
            or abs(np.linalg.norm(quat) - 1.) > .005):
        raise ValueError("Invalid QCAM camera pose or intrinsics")
    rotation = Rotation.from_quat(quat).as_matrix()
    # QCAM v1 preserves the SDK bottom-up principal point; decoded JPEG rows
    # and our optical points use top-down integer pixel centres.
    return pixels, (fx, fy, cx, height - 1. - cy), position, rotation


@dataclass(frozen=True, eq=False)
class QuestDepthProjection:
    """Decoded RGB and nearest measured optical Z in metres on its top-down pixel grid."""

    rgb: np.ndarray
    depth_z_rgb: np.ndarray  # +inf where no depth sample projects to this RGB pixel


def _decode_projected_frame(payload, context, observed, received, rgb_time, depth_time, *, camera_world_pose=None):
    packet = parse_frame(payload)
    if not packet.depth_size:
        raise ValueError("QCAM arrived without measured depth")
    if max(packet.depth_size) > 2048:
        raise ValueError("Depth resolution outside supported range")
    width, height = packet.size
    pixels, (fx, fy, cx, cy), position, rotation = _read_camera(payload, packet, camera_world_pose)
    start = 136 + len(packet.jpeg)
    header = memoryview(payload)[start:start + 200]
    dw, dh = packet.depth_size
    raw = np.frombuffer(payload, dtype="<u2", offset=start + 200).reshape(dh, dw)
    fmt = struct.unpack_from(">i", header, 24)[0]
    if fmt != 3:
        raise ValueError("Expected timestamp-qualified native DPT2 format 3")
    world, valid = _native_depth(raw, header)
    unity = (world - position) @ rotation
    z = unity[..., 2]
    valid &= np.isfinite(unity).all(axis=-1) & (z >= .15) & (z <= 3.)
    safe_z = np.where(valid, z, 1.)
    u = fx * np.where(valid, unity[..., 0], 0.) / safe_z + cx
    v = cy - fy * np.where(valid, unity[..., 1], 0.) / safe_z
    h, w = pixels.shape[:2]
    ix = np.floor((u + .5) * (w / width)).astype(int)
    iy = np.floor((v + .5) * (h / height)).astype(int)
    valid &= (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
    # When two depth texels project to one RGB sample, keep the visible surface.
    nearest = np.full((h, w), np.inf, np.float32)
    np.minimum.at(nearest, (iy[valid], ix[valid]), z[valid])
    valid[valid] &= z[valid] <= nearest[iy[valid], ix[valid]] + .005
    if np.count_nonzero(valid) < 12:
        raise ValueError("No usable depth in the passthrough camera field of view")
    rgb = np.zeros((dh, dw, 3), dtype=np.uint8)
    rgb[valid] = pixels[iy[valid], ix[valid]]
    optical = np.where(valid[..., None], unity * [1., -1., 1.], 0.)
    pose = np.eye(4)
    pose[:3, :3] = UNITY_TO_PROTOCOL @ rotation @ OPTICAL_TO_UNITY
    pose[:3, 3] = UNITY_TO_PROTOCOL @ position
    frame = HL2RGBDFrame(SENSOR_ID, context.device_id, context.world_id, context.revision,
        packet.number, observed, received, depth_time, rgb_time, rgb, optical[..., 2],
        optical, pose, min(fx * dw / width, fy * dh / height),
        {"observation_method": "quest_rgbd", "depth_format": fmt,
         "valid_points": int(np.count_nonzero(valid)), "depth_size": [dw, dh]})
    return frame, QuestDepthProjection(pixels, nearest)


def decode_frame(payload, context, observed, received, rgb_time, depth_time, *, camera_world_pose=None):
    frame, _ = _decode_projected_frame(payload, context, observed, received, rgb_time, depth_time,
                                       camera_world_pose=camera_world_pose)
    return frame


def _detect_frame_in_quest_world(frame, cube_size):
    detections = detect_frame(frame, cube_size, Y_UP_TO_Z_UP, allow_upright_columns=True)
    for detection in detections:
        detection["position"] = (Y_UP_TO_Z_UP[:3, :3].T @ detection["position"]).tolist()
    return detections


def detect_quest(payload, cube_size, context, observed, received, rgb_time, depth_time, *, camera_world_pose=None):
    frame = decode_frame(payload, context, observed, received, rgb_time, depth_time,
                         camera_world_pose=camera_world_pose)
    return frame, _detect_frame_in_quest_world(frame, cube_size)


def detect_quest_with_preview(payload, cube_size, context, observed, received, rgb_time, depth_time, *, camera_world_pose=None):
    """Return detections and the RGB projection used to select their measured points."""
    frame, projection = _decode_projected_frame(payload, context, observed, received, rgb_time, depth_time,
                                                camera_world_pose=camera_world_pose)
    return frame, _detect_frame_in_quest_world(frame, cube_size), projection


_HEX = np.array([[1,-1,-1], [1,1,-1], [-1,1,-1], [-1,1,1], [-1,-1,1], [1,-1,1]], float)
_CUBE = np.array([[x,y,z] for x in (-1.,1.) for y in (-1.,1.) for z in (-1.,1.)])
_FACE = np.array([[-1.,1.,0.], [1.,1.,0.], [1.,-1.,0.], [-1.,-1.,0.]])


def _silhouette_center(contour, image_shape, K, side):
    """Fit either the six-edge outline of a cube or a nearly front-on square face."""
    h, w = image_shape
    x, y, bw, bh = cv2.boundingRect(contour)
    if min(bw, bh) < 12 or min(x, y) < 2 or x+bw >= w-1 or y+bh >= h-1:
        return None
    hull = cv2.convexHull(contour)
    area = cv2.contourArea(hull)
    if area < 130 or cv2.contourArea(contour) < .92 * area:
        return None
    poly = cv2.approxPolyDP(hull, .018 * cv2.arcLength(hull, True), True).reshape(-1, 2).astype(float)
    if len(poly) not in (4, 6) or cv2.contourArea(poly.astype("f")) < .94 * area:
        return None
    lengths = np.linalg.norm(poly - np.roll(poly, 1, axis=0), axis=1)
    if len(poly) == 4:
        if min(lengths) < .87 * max(lengths):
            return None
        model = _FACE * (side / 2)
        flags = cv2.SOLVEPNP_IPPE_SQUARE
    else:
        if min(lengths) < 3:
            return None
        model = _HEX * (side / 2)
        flags = cv2.SOLVEPNP_SQPNP
    best = None
    outlines = [poly]
    if len(poly) == 4:
        # A single rounded JPEG corner can tilt an IPPE square by tens of
        # degrees at 15–25 pixels across. Fit the straight sides as a second
        # candidate only when the measured hull nearly fills the rectangle.
        rect = cv2.minAreaRect(hull)
        rect_area = rect[1][0] * rect[1][1]
        if area >= .97 * rect_area:
            outlines.append(cv2.boxPoints(rect).astype(float))
    for corners in (ordered for shape in outlines for ordered in (shape, shape[::-1].copy())):
        try:
            solutions, rotations, positions, _ = cv2.solvePnPGeneric(model, corners, K, None, flags=flags)
        except cv2.error:
            # Degenerate contours cannot support this pose, even if their
            # polygonal approximation happened to have four or six vertices.
            continue
        if not solutions:
            continue
        for rvec, tvec in zip(rotations, positions):
            rmat, _ = cv2.Rodrigues(rvec)
            center = tvec.ravel()
            if len(poly) == 4:
                normal = rmat[:, 2]
                towards = center / max(np.linalg.norm(center), 1e-9)
                if abs(normal @ towards) < .97:
                    continue
                center = center + np.sign(normal @ towards) * normal * side / 2
            if not .15 < center[2] < 1.25:
                continue
            # All eight projected corners must reproduce the observed outline.
            projected, _ = cv2.projectPoints(_CUBE * (side / 2), rvec, center, K, None)
            pred = cv2.convexHull(projected.astype("f"))
            intersect, _ = cv2.intersectConvexConvex(hull.astype("f"), pred)
            iou = intersect / max(1., area + cv2.contourArea(pred) - intersect)
            if iou >= .90 and (best is None or iou > best[0]):
                best = iou, center.copy()
    return None if best is None else best[1]


_SUPPORT_ANGLES = np.arange(32) * (2 * np.pi / 32)
_SUPPORT_NORMALS = np.column_stack((np.cos(_SUPPORT_ANGLES), np.sin(_SUPPORT_ANGLES)))
# A cube repeats after a quarter turn about gravity.
_CUBE_YAWS = np.deg2rad(np.arange(0, 90, 1.5))


def _upright_cube_fit(hull, K, side, up):
    """Fit a gravity-aligned metric cube to the supporting lines of its image hull."""
    # Each 2D supporting line back-projects to a plane through the camera. For
    # a given yaw the 3D centre's distance from each plane equals the support
    # of the rotated half-cube. All three centre coordinates are then linear.
    points = hull.reshape(-1, 2)
    supports = np.max(_SUPPORT_NORMALS @ points.T, axis=1)
    planes = np.column_stack((_SUPPORT_NORMALS * [K[0, 0], K[1, 1]],
                              _SUPPORT_NORMALS @ K[:2, 2] - supports))
    seed = np.array([1., 0., 0.]) if abs(up[0]) < .9 else np.array([0., 0., 1.])
    horizontal = np.cross(up, seed)
    horizontal /= np.linalg.norm(horizontal)
    lateral = np.cross(up, horizontal)
    cos, sin = np.cos(_CUBE_YAWS)[:, None], np.sin(_CUBE_YAWS)[:, None]
    axis_x = cos * horizontal + sin * lateral
    axis_z = -sin * horizontal + cos * lateral
    radii = (side / 2) * (abs(planes @ up)[:, None] + abs(planes @ axis_x.T) + abs(planes @ axis_z.T))
    centers = np.linalg.lstsq(planes, -radii, rcond=None)[0].T
    valid = (centers[:, 2] > .15) & (centers[:, 2] < 1.25)
    if not np.any(valid):
        return None
    # The linear residual divided by optical Z is the approximate error in pixels.
    errors = np.sqrt(np.mean((planes @ centers.T + radii) ** 2, axis=0))
    scores = np.full_like(errors, np.inf)
    scores[valid] = errors[valid] / centers[valid, 2]
    index = np.argmin(scores)
    center = centers[index]
    axes = np.array([axis_x[index], up, axis_z[index]])
    corners = center + (_CUBE * (side / 2)) @ axes
    projected = corners @ K.T
    prediction = cv2.convexHull((projected[:, :2] / projected[:, 2:]).astype(np.float32))
    intersection, _ = cv2.intersectConvexConvex(hull.astype(np.float32), prediction)
    iou = intersection / max(1., cv2.contourArea(hull) + cv2.contourArea(prediction) - intersection)
    if iou < .85:
        return None
    return center, iou


def _arrow_rgb_center(contour, mask, K, side, up=(0., -1., 0.)):
    """Estimate a centre for an isolated solid cube in the interactive RGB-only test."""
    h, w = mask.shape
    x, y, bw, bh = cv2.boundingRect(contour)
    if min(bw, bh) < 12 or min(x, y) < 2 or x + bw >= w - 1 or y + bh >= h - 1:
        return None
    hull = cv2.convexHull(contour)
    area = cv2.contourArea(hull)
    if area < 150 or cv2.contourArea(contour) < .85 * area:
        return None
    # RETR_EXTERNAL also returns the outline of rings. Verify that the interior
    # contains the same colour before treating a contour as a solid face.
    interior = np.zeros((bh, bw), np.uint8)
    cv2.fillConvexPoly(interior, hull - np.array([x, y], np.int32), 1)
    if np.count_nonzero(mask[y:y+bh, x:x+bw] & interior) < .82 * np.count_nonzero(interior):
        return None
    upright = _upright_cube_fit(hull, K, side, np.asarray(up))
    if upright is not None:
        center, iou = upright
        return center, .62 if iou >= .95 else .57
    # A lifted cube can tilt away from gravity. Keep the existing independent
    # corner fit when its complete projected silhouette agrees with the mask.
    center = _silhouette_center(contour, mask.shape, K, side)
    return None if center is None else (center, .62)


def detect_quest_rgb(payload, cube_size, context, observed, received, rgb_time, _unused_depth_time, *,
                     rgb_only_mode=False, camera_world_pose=None):
    packet = parse_frame(payload)
    if packet.depth_size and not rgb_only_mode:
        raise ValueError("RGB size estimate requested for packet claiming measured depth")
    image, (fx, fy, cx, cy), position, rotation = _read_camera(payload, packet, camera_world_pose)
    w, h = packet.size
    sy, sx = image.shape[0] / h, image.shape[1] / w
    K = np.array([[fx*sx, 0., (cx+.5)*sx-.5], [0., fy*sy, (cy+.5)*sy-.5], [0., 0., 1.]])
    # Unity world up, expressed in the exposure's optical (+y down) frame.
    up = rotation[1] @ OPTICAL_TO_UNITY
    detections = []
    for color, mask in color_masks(image).items():
        contours, _ = cv2.findContours(mask.astype("B"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            if rgb_only_mode:
                fit = _arrow_rgb_center(contour, mask, K, cube_size, up)
                if fit is None:
                    continue
                center, quality = fit
            else:
                center = _silhouette_center(contour, image.shape[:2], K, cube_size)
                if center is None:
                    continue
                quality = .62
            point = UNITY_TO_PROTOCOL @ (position + rotation @ OPTICAL_TO_UNITY @ center)
            detections.append({"color": color, "position": point.tolist(), "quality": quality})
    frame = SimpleNamespace(device_id=context.device_id, world_id=context.world_id, world_revision=context.revision,
        sequence=packet.number, observed_at_s=observed, received_at_s=received, device_time_s=rgb_time,
        pv_device_time_s=rgb_time, metadata={"observation_method": "quest_rgb_known_size"})
    return frame, detections
