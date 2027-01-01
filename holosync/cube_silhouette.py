"""Estimate a known-size cube center when stereo depth cannot resolve its face planes."""
import cv2
import numpy as np

from .cube_depth import CubeDepthEstimate


def silhouette_cube(points, camera_position, side, rows, columns, focal_px, depth_values):
    """Test a single connected color silhouette at its measured distance.

    The camera-local preview uses this lower-confidence estimate only after
    surface fitting. It supplies no orientation and cannot reconstruct an
    unseen layer. All dimensions are derived from this component.
    """
    depth = np.asarray(depth_values)
    if len(depth) < 64:
        return None
    distance = np.median(depth)
    side_px = focal_px * side / distance
    if side_px < 12:
        return None
    # Stereo matching at a silhouette edge can return the background depth.
    # Require a coherent majority before measuring the outline or its center.
    core = abs(depth - distance) < side
    if np.count_nonzero(core) < .80 * len(depth):
        return None
    pixels = np.column_stack((columns, rows))[core].astype(np.float32)
    rect = cv2.minAreaRect(pixels)
    width, height = np.sort(np.asarray(rect[1]) + 1)
    if (width < .65 * side_px or height < .82 * side_px or height > 1.60 * side_px
            or height > 1.65 * width):
        return None
    # A projected cube can expose several faces. Its outer silhouette still
    # encloses a compact, filled, nearly convex region with support on both sides.
    area = width * height
    if len(pixels) < .55 * area or cv2.contourArea(cv2.convexHull(pixels)) < .65 * area:
        return None
    mid = np.asarray(rect[0])
    quadrants = (pixels[:, 0] >= mid[0]).astype(int) + 2 * (pixels[:, 1] >= mid[1])
    if np.min(np.bincount(quadrants, minlength=4)) < .07 * len(pixels):
        return None

    vectors = np.asarray(points)[core] - camera_position
    ranges = np.linalg.norm(vectors, axis=1)
    near, far = np.quantile(ranges, [.10, .90])
    if near <= 0 or far - near > 1.40 * side:
        return None
    central = np.max(abs(pixels - mid), axis=1) <= .23 * width
    if np.count_nonzero(central) < 8:
        return None
    bearing = np.median(vectors[central] / ranges[central, None], axis=0)
    bearing /= np.linalg.norm(bearing)
    center = camera_position + bearing * (near + side / 2)
    spread = float(np.sqrt(np.mean((np.clip(ranges, near, far) - np.median(ranges)) ** 2)))
    return CubeDepthEstimate(center, None, spread, 0)
