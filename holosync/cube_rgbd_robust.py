"""Isolated upright cubes from native RGB contours and measured depth.

The colour ray constrains two coordinates. Range comes from the *observed*
surface distribution, not a ray intersection with the tabletop. Quantiles
avoid the sensitivity of the old bounding box to a single bad stereo pixel.
This model does not split a merged mask into a guessed number of objects.
"""
import cv2
import numpy as np

from .color_sort_rgb import color_masks, color_masks_u8
from .cube_rgb_tabletop import camera_geometry, color_components, center_ray, optional_xy_bounds


_QUANTILES = np.array([.18, .25, .32, .40])
_GRID = (np.arange(13) + .5) / 13 - .5
_UV = np.stack(np.meshgrid(_GRID, _GRID)).reshape(2, -1)


def _surface_offsets(direction):
    """Expected axial offsets of visible surfaces of a unit upright cube.

    Weight a face by its projected area. Marginalize over yaw instead of
    fitting a noisy orientation to stereo edges.
    """
    angles = np.arange(6) * (np.pi / 12)
    z = abs(direction[2])
    u = np.hypot(*direction[:2])
    axes = np.array([np.cos(angles)*u, np.sin(angles)*u, np.full_like(angles,z)])
    depths, weights = [], []
    for i in range(3):
        a, b, c = np.roll(axes, -i, axis=0)[:, :, None]
        depths.append(-.5*a + b*_UV[0] + c*_UV[1])
        weights.append(np.broadcast_to(a, depths[-1].shape))
    depths, weights = np.ravel(depths), np.ravel(weights)
    order = np.argsort(depths)
    cdf = np.cumsum(weights[order])
    return np.interp(_QUANTILES*cdf[-1], cdf, depths[order])


def _samples(frame, mask, K, *, fast_color=False):
    """Project only depth samples whose registered colour survived erosion."""
    if fast_color:
        left, top, width, height = cv2.boundingRect(mask)
        if not width:
            return np.empty((0, 2)), np.empty((0, 3))
        # Keep a real one-pixel halo including zeros at each trimmed edge.
        # At image boundaries cv2.erode retains its original border policy.
        right, bottom = left+width+1, top+height+1
        left, top = max(0, left-1), max(0, top-1)
        inner = cv2.erode(mask[top:bottom, left:right], np.ones((3, 3), np.uint8))
        pixels = cv2.findNonZero(inner)
        if pixels is None:
            return np.empty((0, 2)), np.empty((0, 3))
        pixels = pixels.reshape(-1, 2)
        x = pixels[:, 0] + left
        y = pixels[:, 1] + top
    else:
        inner = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8))
        y, x = np.nonzero(inner)
    points = frame.points_optical[y, x]
    z = frame.depth[y, x]
    good = np.isfinite(points).all(axis=1) & (z > .01) & (z < 10.)
    good &= np.abs(points[:, 2] - z) < .0001
    points = points[good]
    m = frame.metadata
    rgb_xyz = (points @ np.asarray(m['depth_to_color_rotation']).T
               + m['depth_to_color_translation_m'])
    rgb_xyz = rgb_xyz[rgb_xyz[:, 2] > .01]
    uvz = rgb_xyz @ K.T
    return uvz[:, :2] / uvz[:, 2:], rgb_xyz


def detect_rgbd(frame, camera, cube_size, options):
    """Return anonymous workcell detections with height estimated from depth."""
    rgb, K, origin, rotation = camera_geometry(frame, camera)
    bounds = optional_xy_bounds(options)
    support = options.get('support_constraint', False)
    table = float(options['table_z_m']) if support else None
    if (not isinstance(support, bool)
            or not np.isfinite(cube_size) or cube_size <= 0
            or (support and (not np.isfinite(table) or origin[2] <= table))):
        raise ValueError("Expected a positive cube size and valid support settings")
    samples = {}
    fast = options.get("fast_color", False)
    masks = color_masks_u8(frame.rgb) if fast else color_masks(frame.rgb)
    detections = []
    for color, pixels in color_components(rgb, fast_color=fast):
        if color not in samples:
            samples[color] = _samples(frame, masks[color], K, fast_color=fast)
        uv, xyz = samples[color]
        lo, hi = np.min(pixels, axis=0), np.max(pixels, axis=0)
        inside = np.all((uv >= lo-.5) & (uv <= hi+.5), axis=1)
        if inside.sum() < 12:
            continue
        # A bounding box can contain pixels from an adjacent same-colour cube.
        # Keep only samples that project onto this particular component.
        roi = np.zeros(tuple((hi-lo+1).astype(int)[::-1]), np.uint8)
        roi[tuple((pixels-lo).astype(int).T[::-1])] = 1
        pixel = np.floor(uv[inside]-lo+.5).astype(int)
        pixel = np.minimum(pixel, np.array(roi.shape[::-1])-1)
        points = xyz[inside][roi[pixel[:, 1],pixel[:, 0]] > 0]
        if len(points) < 12:
            continue
        seed = np.linalg.solve(K, np.r_[(lo+hi)/2, 1.])
        z0 = float(np.median(points[:,2]))
        apparent = cube_size * np.sqrt(K[0,0]*K[1,1]) / z0
        fill = len(pixels) / apparent**2
        if not .40 <= fill <= 1.98 or np.max(hi-lo+1) > 1.97*apparent:
            continue
        z_approx = (origin + rotation @ (seed*z0))[2]
        fit = center_ray(pixels, K, origin, rotation, cube_size, z_approx)
        if fit is None:
            continue
        ray, shape_error = fit
        ray = ray/np.linalg.norm(ray)
        if ray[2] >= -1.e-4:
            continue
        ranges = points @ (rotation.T @ ray)
        correction = _surface_offsets(ray) * cube_size
        estimates = np.quantile(ranges, _QUANTILES) - correction
        distance = float(np.median(estimates))
        spread = float(np.ptp(estimates) / cube_size)
        if spread > .65 or np.mean(abs(ranges-distance) < cube_size) < .55:
            continue
        center = origin + ray*distance
        # Soft nonpenetration constraint, not a fixed center-height estimate.
        # A range measurement that drives the bottom below the support plane
        # competes with a one-sided penalty (table uncertainty 1/2 the depth
        # uncertainty). Above the plane there is no height prior at all.
        penetration = max(0., table + .5*cube_size - center[2]) if support else 0.
        if penetration > .6*cube_size or penetration > -ray[2]*1.5*cube_size:
            continue
        if penetration > 0:
            center += ray * (.8*penetration/ray[2])
        if bounds is not None and (np.any(center[:2] < bounds[:2]) or np.any(center[:2] > bounds[2:])):
            continue
        quality = float(np.clip(.97 - .4*spread - .4*shape_error
                                - .3*penetration/cube_size, .56, .97))
        detections.append(dict(color=color, position=center.tolist(), quality=quality))
    return detections
