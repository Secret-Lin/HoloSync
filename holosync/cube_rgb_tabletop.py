"""Single-layer upright cubes from calibrated native RGB. No depth or track state.

Height is a constraint, never a measurement. The camera registration refers to
the depth optical frame, so the RGB imager needs its own center and rotation.
"""
from itertools import product

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .color_sort_rgb import color_masks, color_masks_u8


def camera_geometry(frame, camera):
    """Return native RGB, calibration matrix and T_workcell_color components."""
    meta = frame.metadata
    k = meta["sdk_color_intrinsics"]
    rgb = frame.native_color_rgb
    if rgb is None or rgb.shape != (k["height"], k["width"], 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected native RGB8 matching the color profile")
    if any(k["coeffs"]):
        raise ValueError("Tabletop geometry requires rectified pinhole RGB")
    K = np.array([[k["fx"], 0, k["ppx"]], [0, k["fy"], k["ppy"]], [0, 0, 1.]])
    mount = camera["T_workcell_camera"]
    R_dc = np.asarray(meta["depth_to_color_rotation"], dtype=float).T
    t_cd = np.asarray(meta["depth_to_color_translation_m"], dtype=float)
    if (not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0
            or R_dc.shape != (3, 3) or not np.allclose(R_dc.T @ R_dc, np.eye(3), atol=1e-5)
            or np.linalg.det(R_dc) < 0 or t_cd.shape != (3,) or not np.isfinite(t_cd).all()):
        raise ValueError("Invalid native RGB calibration")
    rotation = Rotation.from_quat(mount["rotation"]).as_matrix() @ R_dc
    origin = np.asarray(mount["position"]) - rotation @ t_cd
    return rgb, K, origin, rotation


def color_components(rgb, *, fast_color=False):
    """Yield an anonymous color and its high-chroma (u,v) pixel samples."""
    height, width = rgb.shape[:2]
    masks = color_masks_u8(rgb) if fast_color else color_masks(rgb)
    for color, mask in masks.items():
        x0 = y0 = 0
        if fast_color:
            # Only trim *empty* borders. Retain even origins so the 2x2
            # connected-component scan visits the same tiles in the same order.
            x0, y0, w0, h0 = cv2.boundingRect(mask)
            if w0*h0 < 36:
                continue
            right, bottom = x0+w0, y0+h0
            x0, y0 = x0 & ~1, y0 & ~1
            mask = mask[y0:bottom, x0:right]
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8, copy=False))
        for i in np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] >= 36) + 1:
            x, y, w, h, n = map(int, stats[i])
            x += x0
            y += y0
            if (min(x, y) == 0 or x + w == width or y + h == height
                    or max(w, h) > 2.25 * min(w, h) or n < .30 * w * h):
                continue
            v, u = np.nonzero(labels[y-y0:y-y0+h, x-x0:x-x0+w] == i)
            u += x
            v += y
            # A dark background mixed with colored edges can still pass HSV.
            chroma = np.ptp(rgb[v, u], axis=1)
            keep = chroma >= .45 * np.median(chroma)
            if np.count_nonzero(keep) >= 32:
                yield color, np.column_stack((u[keep], v[keep])).astype(float)


# A cube is invariant under quarter turns. Compare projected support widths
# at many angles, so no single noisy contour pixel defines the translation.
_ANGLES = np.linspace(0, np.pi, 24, endpoint=False)
_DIRECTIONS = np.stack((np.cos(_ANGLES), np.sin(_ANGLES)), axis=1)
_YAW = Rotation.from_euler("z", np.arange(0, 90, 3)[:, None], degrees=True).as_matrix()
_CORNERS = np.array(list(product((-.5, .5), repeat=3))) @ _YAW


def center_ray(pixels, K, origin, rotation, side, center_z):
    """Fit projected silhouette supports. Return workcell ray and relative error."""
    mid = (pixels.min(axis=0) + pixels.max(axis=0)) / 2
    ray = rotation @ np.linalg.solve(K, [*mid, 1.])
    if ray[2] >= -1e-4 or origin[2] <= center_z:
        return None
    offset = ray * ((center_z - origin[2]) / ray[2])
    projection = (offset + side * _CORNERS) @ rotation @ K.T
    if projection[:, :, 2].min() <= 0:
        return None
    uv = projection[:, :, :2] / projection[:, :, 2:] - mid
    support = uv @ _DIRECTIONS.T
    lo, hi = support.min(axis=1), support.max(axis=1)
    # Hull extrema preserve small visible corners even with holes in a face.
    hull = cv2.convexHull(pixels.astype(np.float32)).reshape(-1, 2)
    seen = (hull - mid) @ _DIRECTIONS.T
    a, b = seen.min(axis=0), seen.max(axis=0)
    width = hi - lo
    errors = np.abs((b - a) / width - 1)
    yaw = np.argmin(np.mean(errors, axis=1))
    err = float(np.mean(errors[yaw]))
    if err > .23 or np.quantile(errors[yaw], .90) > .38:
        return None
    # The projection of the physical center generally differs from the
    # midpoint of the projected extents for a perspective camera.
    shift = .5 * (a + b - lo[yaw] - hi[yaw])
    center = mid + np.linalg.lstsq(_DIRECTIONS, shift, rcond=None)[0]
    ray = rotation @ np.linalg.solve(K, [*center, 1.])
    if ray[2] >= -1e-4:
        return None
    return ray, err


def optional_xy_bounds(options):
    value = options.get("bounds_xy_m")
    if value is None:
        return None
    bounds = np.asarray(value, dtype=float)
    if bounds.shape != (4,) or not np.isfinite(bounds).all() or np.any(bounds[:2] >= bounds[2:]):
        raise ValueError("Expected finite xmin, ymin, xmax, ymax with positive extent")
    return bounds


def detect_tabletop(frame, camera, cube_size, options):
    """Intersect RGB center rays with a known center-height plane in workcell."""
    rgb, K, origin, rotation = camera_geometry(frame, camera)
    bounds = optional_xy_bounds(options)
    z = float(options["table_z_m"]) + cube_size / 2
    if not np.isfinite(z) or cube_size <= 0 or origin[2] <= z:
        raise ValueError("Expected a positive cube size and a finite support plane below the camera")
    result = []
    for color, pixels in color_components(rgb):
        fit = center_ray(pixels, K, origin, rotation, cube_size, z)
        if fit is None:
            continue
        ray, error = fit
        point = origin + ray * ((z - origin[2]) / ray[2])
        if bounds is not None and (np.any(point[:2] < bounds[:2]) or np.any(point[:2] > bounds[2:])):
            continue
        incidence = -ray[2] / np.linalg.norm(ray)
        quality = float(np.clip(.75 + .24 * incidence - .65 * error, 0., .98))
        result.append(dict(color=color, position=point.tolist(), quality=quality))
    return result
