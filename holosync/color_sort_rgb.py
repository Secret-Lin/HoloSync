"""Anonymous known-size cube detections from RGB and depth pixels only.

No simulator object IDs, meshes, body poses, object-count goals or target-zone
coordinates are accepted. The caller supplies camera calibration and a declared
cube size. Isolated rotated cubes use visible-plane fitting; touching, upright
same-color columns use their observed depth surfaces and the size prior.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .cube_depth import CubeDepthEstimate, _planes, estimate_cube_center
from .cube_silhouette import silhouette_cube


def color_masks(rgb):
    """Broad chromatic masks, independent of renderer geometry labels."""
    rgb = np.asarray(rgb, dtype=np.uint8)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hue, saturation, value = (hsv[:, :, channel] for channel in range(3))
    chromatic = (saturation >= 100) & (value >= 35)
    return {
        "red": chromatic & ((hue <= 9) | (hue >= 173)),
        "green": chromatic & (hue >= 39) & (hue <= 83),
        # The D435i measured the blue test block at OpenCV hue 96-97.
        "blue": chromatic & (hue >= 92) & (hue <= 135),
    }


def color_masks_u8(rgb):
    """The same inclusive HSV bands as color_masks, as native OpenCV masks.

    Avoid materializing strided per-channel NumPy comparisons and converting
    each boolean array back to uint8 for connected components and erosion.
    """
    hsv = cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2HSV)
    red = cv2.inRange(hsv, (0, 100, 35), (9, 255, 255))
    cv2.bitwise_or(red, cv2.inRange(hsv, (173, 100, 35), (179, 255, 255)), dst=red)
    return {
        "red": red,
        "green": cv2.inRange(hsv, (39, 100, 35), (83, 255, 255)),
        "blue": cv2.inRange(hsv, (92, 100, 35), (135, 255, 255)),
    }


def _fit_visible_column(points, camera_position, cube_size):
    """Fit a straight run of known-size cubes using a measured long side face.

    A single fused patch of color provides no seam between flush cubes. Its
    metric side length proposes a hypothesis, then the visible surfaces in
    each layer must fit an individual cube. No gravity or camera-up direction
    is assumed. End-on views carry no evidence about hidden layers.
    """
    # The 3-D bounding-box diagonal bounds the length along any fitted axis.
    if np.linalg.norm(np.ptp(points, axis=0)) < 1.75 * cube_size:
        return []
    sampled = points if len(points) <= 768 else points[np.linspace(0, len(points) - 1, 768, dtype=int)]
    for normal, face in _planes(sampled, camera_position, .0007):
        tangent = np.cross(normal, np.eye(3)[np.argmin(abs(normal))])
        tangent /= np.linalg.norm(tangent)
        basis = np.column_stack((tangent, np.cross(normal, tangent)))
        xy = ((face - face.mean(axis=0)) @ basis).astype(np.float32)
        rectangle = cv2.boxPoints(cv2.minAreaRect(xy))
        edges = np.diff(rectangle[:3], axis=0)
        lengths = np.linalg.norm(edges, axis=1)
        short, long = np.argsort(lengths)
        if not (.60 * cube_size <= lengths[short] <= 1.16 * cube_size
                and lengths[long] >= 1.75 * cube_size):
            continue
        axis = basis @ (edges[long] / lengths[long])
        height = points @ axis
        low, high = np.quantile(height, [.005, .995])
        length = (high - low) / cube_size
        count = round(length)
        if count < 2 or abs(length - count) > .25 or len(points) < 12 * count:
            continue
        # Pixel sampling typically shortens the two outside edges slightly.
        middle = (high + low) / 2
        estimates = []
        for index in range(count):
            center_height = middle + (index - (count - 1) / 2) * cube_size
            in_band = abs(height - center_height) <= cube_size * .51
            if np.count_nonzero(in_band) < 12 or np.ptp(height[in_band]) < .75 * cube_size:
                break
            estimate = estimate_cube_center(points[in_band], camera_position, cube_size)
            if estimate is None or abs(estimate.center @ axis - center_height) > .15 * cube_size:
                break
            if estimates:
                step = estimate.center - estimates[-1].center
                if np.linalg.norm(step - axis * cube_size) > .32 * cube_size:
                    break
            estimates.append(estimate)
        if len(estimates) == count:
            return estimates
    return []


def _fit_noisy_depth_column(points, camera_position, side):
    """Check a run of cubes against noisy visible depth in a local preview.

    Stereo depth near corners often mixes adjacent faces, with holes in the
    colored silhouette. Robust percentiles bound those edge samples. A model
    must still have enough measured samples near a camera-facing surface in
    *each* nominal cube, with broad coverage in two local dimensions.
    """
    if len(points) < 48:
        return []
    camera = np.asarray(camera_position)
    points = points[np.linspace(0, len(points) - 1, min(384, len(points)), dtype=int)]
    low, high = np.quantile(points, [.025, .975], axis=0)
    if np.linalg.norm(high - low) < 1.67 * side or np.min(high - low) > 1.75 * side:
        return []
    view = camera - np.median(points, axis=0)
    best_score = np.inf
    best = []
    for normal, face in _planes(points, camera, .0016):
        tangent = np.cross(normal, np.eye(3)[np.argmin(abs(normal))])
        tangent /= np.linalg.norm(tangent)
        across = np.cross(normal, tangent)
        # Rotations about a square face repeat every 90 degrees.
        for angle in np.deg2rad(np.arange(0, 90, 7.5)):
            axis_x = np.cos(angle) * tangent + np.sin(angle) * across
            rotation = np.column_stack((axis_x, np.cross(normal, axis_x), normal))
            local = points @ rotation
            lo, hi = np.quantile(local, [.02, .98], axis=0)
            extent = (hi - lo) / side
            length_axis = int(np.argmax(extent))
            count = round(extent[length_axis])
            if count < 2 or abs(extent[length_axis] - count) > .33:
                continue
            dimensions = np.full(3, side)
            dimensions[length_axis] *= count
            if np.any(hi - lo > dimensions + .28 * side):
                continue
            toward = view @ rotation
            sign = np.where(toward >= 0, 1., -1.)
            near = np.where(sign > 0, hi, lo)
            center = near - sign * dimensions / 2
            # Edge-on tangential directions constrain the center by silhouette.
            edge_on = abs(toward) < .16 * np.linalg.norm(view)
            center[edge_on] = (hi[edge_on] + lo[edge_on]) / 2
            center[2] = np.median(face @ normal) - sign[2] * dimensions[2] / 2
            coordinates = local - center
            visible_face_distance = abs(coordinates - sign * dimensions / 2)
            visible_face_distance[:, edge_on] = np.inf
            outside = np.maximum(abs(coordinates) - dimensions / 2, 0)
            residual = np.maximum(np.min(visible_face_distance, axis=1),
                                  np.linalg.norm(outside, axis=1))
            # Bound the body of the residual distribution and its upper tail.
            tolerance = min(.003, .10 * side)
            typical, tail = np.quantile(residual, [.72, .90])
            if typical > tolerance or tail > 2 * tolerance:
                continue
            score = float(np.sqrt(np.mean(np.minimum(residual, 2 * tolerance) ** 2)))
            if score >= best_score:
                continue
            estimates = []
            for layer in range(count):
                offset = (layer + .5 - count / 2) * side
                in_layer = abs(coordinates[:, length_axis] - offset) <= side * .53
                support = in_layer & (residual <= tolerance)
                if np.count_nonzero(support) < 25:
                    break
                observed = np.sort(np.ptp(np.quantile(local[support], [.02, .98], axis=0), axis=0))
                if observed[-2] < .62 * side or observed[-1] < .73 * side:
                    break
                cube_center = center.copy()
                cube_center[length_axis] += offset
                estimates.append(CubeDepthEstimate(rotation @ cube_center, rotation, score, 1))
            if len(estimates) == count:
                best_score, best = score, estimates
    return best


def _fit_component(points, camera_position, cube_size, allow_upright_columns=True,
                   infer_column_axis=False):
    """Return centers supported by this observed component, or nothing.

    Same-color touching cubes have no color boundary. A height that is an
    integer multiple of the known size can only be split when each reported
    band has its own substantially complete visible cube surface. Missing
    lower bands are not synthesized from a goal count or remembered identity.
    """
    if len(points) < 12:
        return []
    extent = np.ptp(points, axis=0)
    # Reject colored bodies/background before spending time on plane fitting.
    # A freely rotated cube has at most sqrt(3) times its side as axis extent.
    if np.max(extent) <= 1.8 * cube_size:
        estimate = estimate_cube_center(points, camera_position, cube_size)
        if estimate is not None:
            return [estimate]
    if infer_column_axis:
        estimates = _fit_visible_column(points, camera_position, cube_size)
        if estimates:
            return estimates
    if not allow_upright_columns:
        return []
    # Column fallback is explicitly a Z-up, upright-stack object model.
    if (max(extent[:2]) > 1.55 * cube_size or min(extent[:2]) < .15 * cube_size
            or not 1.25 * cube_size < extent[2] < 12.2 * cube_size):
        return []
    top = float(np.quantile(points[:, 2], .99))
    bottom = float(np.min(points[:, 2]))
    # Consider the partial bottom band too, but accept it only if its actual
    # samples independently support a full-size cube fit below. Pixel-edge
    # erosion otherwise removes the bottom cube of every complete stack.
    count = int(np.ceil((top - bottom) / cube_size))
    estimates = []
    for index in range(count):
        high = top - index * cube_size
        low = high - cube_size
        band = points[(points[:, 2] >= low - .0005) & (points[:, 2] <= high + .0005)]
        if len(band) < 12 or np.ptp(band[:, 2]) < .80 * cube_size:
            continue
        estimate = estimate_cube_center(band, camera_position, cube_size)
        if estimate is None:
            continue
        if abs(estimate.center[2] - (high - cube_size / 2)) > .004:
            continue
        estimates.append(estimate)
    return estimates


def _depth_connected_components(mask, depth, focal_px, cube_size, principal_point,
                                optical_points_gl=None):
    """Yield pixel-derived components without bridging unrelated same-color depths.

    Image adjacency alone can merge a blue cube with a blue person behind it.
    Connect eight-neighbor samples only when their back-projected 3-D distance
    is compatible with the local pixel footprint, capped at a quarter cube.
    This separates a depth discontinuity; it does not assign object identities,
    bridge missing pixels, or weaken any complete-surface/size fitting gate.
    """
    rows, columns = np.nonzero(mask)
    if len(rows) < 12:
        return
    cx, cy = principal_point
    z = depth[rows, columns]
    optical = (np.column_stack(((columns + .5 - cx) * z / focal_px,
                                -(rows + .5 - cy) * z / focal_px, -z))
               if optical_points_gl is None else optical_points_gl[rows, columns])
    indices = np.full(mask.shape, -1, dtype=np.int32)
    indices[rows, columns] = np.arange(len(rows), dtype=np.int32)
    sources, destinations = [], []
    height, width = mask.shape
    for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1)):
        y0, y1 = max(0, -dy), height - max(0, dy)
        x0, x1 = max(0, -dx), width - max(0, dx)
        a = indices[y0:y1, x0:x1].ravel()
        b = indices[y0 + dy:y1 + dy, x0 + dx:x1 + dx].ravel()
        valid = (a >= 0) & (b >= 0)
        a, b = a[valid], b[valid]
        allowance = np.minimum(.25 * cube_size,
                               np.maximum(.002, 3 * np.minimum(z[a], z[b]) / focal_px))
        continuous = np.linalg.norm(optical[a] - optical[b], axis=1) <= allowance
        sources.append(a[continuous])
        destinations.append(b[continuous])
    source, destination = np.concatenate(sources), np.concatenate(destinations)
    graph = coo_matrix((np.ones(len(source), dtype=np.uint8), (source, destination)),
                       shape=(len(rows), len(rows))).tocsr()
    count, labels = connected_components(graph, directed=False, return_labels=True)
    order = np.argsort(labels, kind="stable")
    sizes = np.bincount(labels, minlength=count)
    offset = 0
    for size in sizes:
        if size >= 12:
            yield optical[order[offset:offset + size]]
        offset += size


def detect_colored_cubes(rgb, depth, focal_px, camera_position, camera_rotation,
                         cube_size=.04, principal_point=None, optical_points_gl=None,
                         allow_upright_columns=True, infer_column_axis=False, *, diagnostics=None):
    """Return ``[{color, position, quality}, ...]`` in calibrated world space.

    Camera coordinates follow the MuJoCo/OpenGL optical convention: +x right,
    +y up, viewing direction -z. ``depth`` is positive optical-axis depth in
    meters. The image may come from real or simulated RGB-D; no model/data or
    segmentation-label object is part of this interface.

    A hardware SDK may provide an organized ``optical_points_gl`` array in
    metres, shape H x W x 3, to preserve unequal fx/fy and lens distortion.
    These are measured camera-local depth samples, never world object poses.
    The simulator's existing pinhole path remains unchanged when omitted.
    ``allow_upright_columns`` requires output +Z to be the physical stack-up
    direction. A camera-local preview can disable that model and instead
    request ``infer_column_axis`` to fit columns from visible long side faces.
    An optional dict collects per-color pixel, component and fit counts from
    this invocation. It is separate from the anonymous observation protocol.
    """
    rgb, depth = np.asarray(rgb), np.asarray(depth, dtype=float)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or depth.shape != rgb.shape[:2]:
        raise ValueError("RGB and depth dimensions must match")
    if not np.isfinite(focal_px) or focal_px <= 0 or cube_size <= 0:
        raise ValueError("Positive focal length and cube size are required")
    camera_position = np.asarray(camera_position, dtype=float)
    camera_rotation = np.asarray(camera_rotation, dtype=float)
    if camera_position.shape != (3,) or camera_rotation.shape != (3, 3):
        raise ValueError("Expected a calibrated camera position and rotation")
    height, width = depth.shape
    cx, cy = principal_point or (width / 2, height / 2)
    valid_depth = np.isfinite(depth) & (depth > .01) & (depth < 10.)
    if optical_points_gl is not None:
        optical_points_gl = np.asarray(optical_points_gl, dtype=float)
        if optical_points_gl.shape != (*depth.shape, 3):
            raise ValueError("Organized optical points must match RGB/depth dimensions")
        valid_depth &= (np.all(np.isfinite(optical_points_gl), axis=2)
                        & (np.abs(optical_points_gl[:, :, 2] + depth) < .0001))
    detections = []
    masks = color_masks(rgb)
    for color, color_mask in masks.items():
        mask = (color_mask & valid_depth).astype(np.uint8)
        if diagnostics is not None:
            counts = diagnostics[color] = {
                "aligned_hsv_pixels": int(np.count_nonzero(color_mask)),
                "usable_depth_pixels": int(np.count_nonzero(mask)),
                "fitted_components": 0,
                "detections": 0,
            }
        # RGB edges may contain anti-aliased/background mixtures whereas depth
        # is a single surface sample. Exclude that one-pixel silhouette band.
        # Raw measured samples retain narrow faces and holes on stereo cameras.
        # The preview's robust box fit handles mixed edge depths explicitly.
        if not infer_column_axis:
            mask = cv2.erode(mask, np.ones((3, 3), dtype=np.uint8), iterations=1)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        eligible_labels = np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] >= 12) + 1
        if diagnostics is not None:
            counts["post_erosion_pixels"] = int(np.count_nonzero(mask))
            counts["area_eligible_components"] = len(eligible_labels)
        for label in eligible_labels:
            x, y, width, height = stats[label, :4]
            component = labels[y:y+height, x:x+width] == label
            rows, columns = np.nonzero(component)
            rows += y
            columns += x
            z = depth[rows, columns]
            if infer_column_axis:
                # Small distant patches have too few samples to resolve a
                # stereo silhouette or test independent band coverage.
                projected_side = focal_px * cube_size / np.median(z)
                if projected_side < 12 or len(rows) < .35 * projected_side ** 2:
                    continue
            optical = (np.column_stack(((columns + .5 - cx) * z / focal_px,
                                        -(rows + .5 - cy) * z / focal_px, -z))
                       if optical_points_gl is None else optical_points_gl[rows, columns])
            points = optical @ camera_rotation.T + camera_position
            estimates = _fit_component(points, camera_position, cube_size,
                                       allow_upright_columns, infer_column_axis)
            if not estimates and infer_column_axis:
                # A thin streak can span multiple sides in 3-D solely from
                # stereo depth error. Require a broad *observed* side in RGB.
                xy = np.column_stack((columns, rows)).astype(np.float32)
                short_pixels, long_pixels = sorted(cv2.minAreaRect(xy)[1])
                if short_pixels >= .67 * projected_side and long_pixels >= 1.4 * projected_side:
                    estimates = _fit_noisy_depth_column(points, camera_position, cube_size)
                    if len(rows) < .48 * len(estimates) * projected_side ** 2:
                        estimates = []
                if not estimates:
                    estimate = silhouette_cube(points, camera_position, cube_size,
                                               rows, columns, focal_px, z)
                    if estimate is not None:
                        estimates = [estimate]
            if not estimates:
                # Keep valid observed columns intact: self-occlusion between
                # offset layers can create real depth jumps in a stack. Only
                # retry an entirely rejected image component by splitting
                # unrelated depths, e.g. a cube silhouette touching clothing.
                local_depth = depth[y:y+height, x:x+width]
                local_points = (optical_points_gl[y:y+height, x:x+width]
                                if optical_points_gl is not None else None)
                for separated in _depth_connected_components(
                        component, local_depth, focal_px, cube_size, (cx-x, cy-y), local_points):
                    if len(separated) == len(points):
                        continue
                    if infer_column_axis and len(separated) < .35 * projected_side ** 2:
                        continue
                    estimates.extend(_fit_component(
                        separated @ camera_rotation.T + camera_position,
                        camera_position, cube_size, allow_upright_columns, infer_column_axis))
            if diagnostics is not None and estimates:
                counts["fitted_components"] += 1
                counts["detections"] += len(estimates)
            for estimate in estimates:
                quality = float(np.clip(.88 + .03 * estimate.face_count
                                        - 15 * estimate.rms_m, .60, .98))
                if estimate.face_count == 0:
                    quality = min(.75, quality)
                detections.append({"color": color, "position": estimate.center.tolist(),
                                   "quality": quality})
    return detections
