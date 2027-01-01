"""Known-size cube fitting from visible depth samples, with no scene-state input.

The camera adapter supplies only back-projected pixels of one detection.  Face
planes constrain the center; an incomplete single face is rejected instead of
inventing the hidden part's center.  The result is invariant to world axes.
"""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import ConvexHull, QhullError


@dataclass(frozen=True)
class CubeDepthEstimate:
    center: np.ndarray
    rotation: np.ndarray | None  # A silhouette-only center has no measured orientation.
    rms_m: float
    face_count: int


def _planes(points, camera, tolerance):
    remaining = points.copy()
    result = []
    rng = np.random.default_rng(0)
    for _ in range(3):
        if len(remaining) < 10:
            break
        triples = rng.integers(0, len(remaining), size=(72, 3))
        normals = np.cross(remaining[triples[:, 1]] - remaining[triples[:, 0]],
                           remaining[triples[:, 2]] - remaining[triples[:, 0]])
        lengths = np.linalg.norm(normals, axis=1)
        valid = lengths > 1e-8
        if not np.any(valid):
            break
        normals = normals[valid] / lengths[valid, None]
        offsets = np.einsum('ij,ij->i', normals, remaining[triples[valid, 0]])
        distances = abs(remaining @ normals.T - offsets)
        best = np.argmax(np.sum(distances < tolerance, axis=0))
        mask = distances[:, best] < tolerance
        if np.count_nonzero(mask) < max(10, .08 * len(points)):
            break
        face = remaining[mask]
        centroid = np.mean(face, axis=0)
        _, singular, vt = np.linalg.svd(face - centroid, full_matrices=False)
        if singular[1] < .002:
            break
        normal = vt[-1]
        if normal @ (camera - centroid) < 0:
            normal = -normal
        mask = abs((remaining - centroid) @ normal) < tolerance
        face = remaining[mask]
        remaining = remaining[~mask]
        # Only retain perpendicular visible faces of one rigid cube.
        if all(abs(normal @ previous[0]) < .15 for previous in result):
            result.append((normal, face))
    return result


def _face_axes(face, normal, cube_size):
    """Find the rectangle axes of a fully visible planar face."""
    tangent = np.cross(normal, np.eye(3)[np.argmin(abs(normal))])
    tangent /= np.linalg.norm(tangent)
    basis = np.column_stack((tangent, np.cross(normal, tangent)))
    xy = face @ basis
    try:
        hull = ConvexHull(xy)
    except QhullError:
        return None
    # A partial face has insufficient observed area to infer its center safely.
    # At 320 x 240 a 4 cm cube can occupy only 6--8 pixels; pixel
    # centers span appreciably less than the physical silhouette edges.
    if hull.volume < .60 * cube_size ** 2:
        return None
    polygon = xy[hull.vertices]
    edges = np.roll(polygon, -1, axis=0) - polygon
    angles = np.arctan2(edges[:, 1], edges[:, 0])
    best = None
    for angle in angles:
        c, s = np.cos(angle), np.sin(angle)
        axes = np.array([[c, -s], [s, c]])
        projected = xy @ axes
        extent = np.ptp(projected, axis=0)
        score = float(np.prod(extent))
        if best is None or score < best[0]:
            best = score, axes, extent
    if np.min(best[2]) < .75 * cube_size or np.max(best[2]) > 1.12 * cube_size:
        return None
    return basis @ best[1]


def estimate_cube_center(world_points, camera_position, cube_size=.04,
                         plane_tolerance_m=.0007):
    """Fit a cube to visible depth surfaces, or return ``None`` if unsupported.

    No object identity, simulator pose, orientation, or tracking history enters
    this function.  Two or three visible orthogonal planes give a direct center
    estimate; a single face additionally needs a substantially complete square
    silhouette.  Small pixel discretization is tolerated.  Gross occlusion and
    merged/non-cube detections are deliberately rejected.
    """
    points = np.asarray(world_points, dtype=float)
    camera = np.asarray(camera_position, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 12:
        return None
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) < 12 or cube_size <= 0:
        return None
    if len(points) > 384:
        points = points[np.linspace(0, len(points) - 1, 384, dtype=int)]
    planes = _planes(points, camera, plane_tolerance_m)
    if not planes:
        return None
    first = planes[0][0]
    if len(planes) > 1:
        second = planes[1][0] - first * (first @ planes[1][0])
        second /= np.linalg.norm(second)
        rotation = np.column_stack((first, second, np.cross(first, second)))
    else:
        face_axes = _face_axes(planes[0][1], first, cube_size)
        if face_axes is None:
            return None
        rotation = np.column_stack((first, face_axes))
    local = points @ rotation
    center_local = np.mean([np.min(local, axis=0), np.max(local, axis=0)], axis=0)
    constrained = set()
    for normal, face in planes:
        projections = rotation.T @ normal
        axis = int(np.argmax(abs(projections)))
        sign = np.sign(projections[axis])
        center_local[axis] = np.median(face @ rotation[:, axis]) - sign * cube_size / 2
        constrained.add(axis)
    for axis in set(range(3)) - constrained:
        if np.ptp(local[:, axis]) < .80 * cube_size:
            return None
    center = rotation @ center_local
    coordinates = (points - center) @ rotation
    excess = np.maximum(abs(coordinates) - cube_size / 2, 0)
    # Distance to the solid boundary, including outside edge/corner samples.
    boundary = np.min(abs(abs(coordinates) - cube_size / 2), axis=1)
    residual = np.maximum(np.linalg.norm(excess, axis=1), boundary)
    rms = float(np.sqrt(np.mean(residual ** 2)))
    if rms > .0018 or np.quantile(residual, .95) > .003:
        return None
    return CubeDepthEstimate(center, rotation, rms, len(planes))
