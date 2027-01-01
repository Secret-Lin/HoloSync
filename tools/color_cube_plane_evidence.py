"""Camera-local evidence that a colored region continues into its supporting plane."""
import cv2
import numpy as np


_INNER = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_OUTER = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
_MARGIN = _OUTER.shape[0] // 2


def _on_surrounding_plane(patch, classes, patch_class, depth, points, cube_size):
    valid = np.isfinite(depth) & (depth > 0)
    if np.count_nonzero(patch & valid) < max(12, .9 * np.count_nonzero(patch)):
        return False
    face = points[patch & valid]
    if len(face) > 256:
        face = face[np.linspace(0, len(face) - 1, 256, dtype=int)]
    origin = face.mean(axis=0)
    _, singular, axes = np.linalg.svd(face - origin, full_matrices=False)
    if singular[1] < cube_size * .1:
        return False
    normal = axes[-1]
    # The surrounding surface must have approximately the *same optical depth*
    # as this plane predicts. Grazing planes make that comparison unreliable.
    if abs(normal @ origin) < .5 * np.linalg.norm(origin):
        return False
    tol = min(.002, .05 * cube_size)
    if np.quantile(abs((face - origin) @ normal), .98) > tol:
        return False

    contour = patch.astype(np.uint8)
    ring = (cv2.dilate(contour, _OUTER) > cv2.dilate(contour, _INNER))
    y, x = np.nonzero(ring)
    if not len(y):
        return False
    # Each angular sector gets its own coverage requirement. One coplanar
    # side (e.g. a cube against the wall) cannot explain the other sides.
    center_y, center_x = np.mean(np.nonzero(patch), axis=1)
    angle = np.arctan2((y - center_y) / patch.shape[0], (x - center_x) / patch.shape[1])
    sectors = (np.floor(angle * (4 / np.pi) + 8).astype(int)) % 8
    total = np.bincount(sectors, minlength=8)
    usable = valid[y, x]
    if not usable.any() or np.min(total) < 3:
        return False
    exterior = points[y[usable], x[usable]]
    ray_dot = (exterior @ normal) / exterior[:, 2]
    residual = np.abs(exterior @ normal - origin @ normal)
    close = residual <= tol * abs(ray_dot)
    support = np.bincount(sectors[usable][close], minlength=8)
    if not np.all(support >= .85 * total):
        return False
    # A decal can lie on a neutral or colored wall. Require a dominant,
    # different background class in addition to depth continuity on every
    # side; a patch enclosed by several differently colored parts can survive.
    classes_seen = np.bincount(classes[y[usable][close], x[usable][close]], minlength=4)
    classes_seen[patch_class] = 0
    return bool(classes_seen.max() >= .75 * len(y))


def exclude_coplanar_colors(rgb, depth, points, masks, cube_size):
    """Return detector RGB and number of positively identified flat regions.

    Color masks for display and recorded RGB stay untouched. A bounded color
    region touching the image border or lacking surrounding depth remains eligible.
    """
    height, width = depth.shape
    classes = np.zeros((height, width), dtype=np.uint8)
    for index, mask in enumerate(masks.values(), start=1):
        classes[mask] = index
    filtered = rgb
    excluded = 0
    for index, mask in enumerate(masks.values(), start=1):
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        for label in range(1, count):
            x, y, w, h, area = stats[label]
            if area < 12 or min(x, y, width - (x + w), height - (y + h)) < _MARGIN:
                continue
            region = np.s_[y - _MARGIN:y + h + _MARGIN, x - _MARGIN:x + w + _MARGIN]
            patch = labels[region] == label
            if _on_surrounding_plane(patch, classes[region], index, depth[region], points[region], cube_size):
                if filtered is rgb:
                    filtered = rgb.copy()
                filtered[region][patch] = 0
                excluded += 1
    return filtered, excluded
