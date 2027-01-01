"""Anonymous cube centres from calibrated multi-view native RGB.

Each colour component supplies a bearing and an angular extent. Only bearings
from different cameras can establish range; an unmatched component produces
no 3-D position. Coordinates and the physical cube edge are in workcell metres.
"""
from itertools import combinations

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .cube_rgb_tabletop import camera_geometry
from .cube_arm_evidence import crossed_emitter


_KERNEL = np.ones((3, 3), np.uint8)
_SILHOUETTE_CENTER_NOISE_EDGES = .10
_YAW = np.arange(8) * np.pi/16
_PLANAR = np.array([[-.5,-.5], [.5,-.5], [.5,.5], [-.5,.5]])
_C = np.cos(_YAW)
_S = np.sin(_YAW)
_CORNERS = np.zeros((len(_YAW), 8, 3))
_CORNERS[:, :4, 0] = _C[:,None]*_PLANAR[:,0] - _S[:,None]*_PLANAR[:,1]
_CORNERS[:, :4, 1] = _S[:,None]*_PLANAR[:,0] + _C[:,None]*_PLANAR[:,1]
_CORNERS[:, 4:] = _CORNERS[:, :4]
_CORNERS[:, :4, 2] = -.5
_CORNERS[:, 4:, 2] = .5


def table_plane_from_layout(layout, ots_from_workcell):
    """Return [nx, ny, nz, d] in workcell metres, where n @ surface = d."""
    normal = np.asarray(layout["table_normal_xyz"], float)
    points = np.asarray([s["surface_center_xyz"] for s in layout["sites"]], float)
    origin = np.asarray(ots_from_workcell["position"], float)
    if (normal.shape != (3,) or not np.isclose(np.linalg.norm(normal), 1., atol=1e-6, rtol=0)
            or origin.shape != (3,) or points.ndim != 2 or points.shape[1] != 3 or not len(points)):
        raise ValueError("Invalid surveyed surface")
    offsets = (points-origin) @ normal
    if not np.isfinite(offsets).all() or np.ptp(offsets) > .001:
        raise ValueError("Inconsistent surveyed surface points")
    n = Rotation.from_quat(ots_from_workcell["rotation"]).inv().apply(normal)
    return [*n.tolist(), float(np.mean(offsets))]


def _fit_groups(groups, regions, origins, rays, extent, size, plane):
    """Fit competing ray sets together. One row per (hypothesis, contributing view)."""
    counts = np.array([len(g) for g in groups])
    start = np.cumsum(counts)-counts
    group = np.repeat(np.arange(len(groups)), counts)
    idx = np.concatenate(groups)
    def total(values):
        return np.add.reduceat(values, start, axis=0)

    projectors = np.eye(3) - rays[idx, :, None]*rays[idx, None, :]
    rhs = np.einsum("kij,kj->ki", projectors, origins[idx])
    seed = np.linalg.solve(total(projectors), total(rhs)[..., None])[..., 0]
    delta = seed[group] - origins[idx]
    dist = np.linalg.norm(delta, axis=1)
    gradient = np.array([r["pixel_axes"] for r in regions])[idx]
    scale = extent[idx, 0] * size/dist
    uv = np.einsum("qdc,yvc->qyvd", gradient, _CORNERS)
    low, high = uv.min(axis=2), uv.max(axis=2)
    # The planar vertex furthest from the observer is on neither visible side.
    # Mask both its top and bottom corners for the side-only hypothesis.
    far = np.argmax(np.einsum("qc,yvc->qyv", delta[:, :2], _CORNERS[:, :4, :2]), axis=2)
    visible = np.arange(8) % 4 != far[:, :, None]
    side_lo = np.where(visible[:, :, :, None], uv, np.inf).min(axis=2)
    side_hi = np.where(visible[:, :, :, None], uv, -np.inf).max(axis=2)
    boxes = extent[idx, 1:3] / scale[:, None]
    full_error = np.mean((high - low - boxes[:, None])**2, axis=2)
    side_error = np.mean((side_hi - side_lo - boxes[:, None])**2, axis=2)
    # Triangulation can make two background pixels agree extremely well.
    # At that inferred range the same physical cube must also explain both
    # image extents with a common yaw. The error is normalized by one edge
    # projected at each camera; even partial side faces have their own model.
    # The projection of an upright unit cube has area at least the sum of
    # its top and one side, independent of yaw. A clipped, still densely
    # filled box can have lost most of the actual silhouette.
    area_scale = np.linalg.norm(np.cross(gradient[:, 0], gradient[:, 1]), axis=1)
    min_area = area_scale * (np.abs(rays[idx, 2]) + np.linalg.norm(rays[idx, :2], axis=1))
    coverage = np.minimum(1., extent[idx, 3] / (scale**2 * min_area))
    silhouette_error = np.minimum(full_error, side_error)
    # The combined projected area of the two vertical faces is bounded
    # independently of yaw by sqrt(2) times the horizontal bearing. A
    # silhouette with many more pixels includes the top. Allow a one-pixel
    # boundary band before discounting the side-only explanation.
    max_sides = np.sqrt(2.) * area_scale * np.linalg.norm(rays[idx, :2], axis=1)
    excess = (extent[idx, 3]-extent[idx, 1:3].sum(axis=1)) / scale**2 - max_sides
    # Use area for ranking geometric hypotheses. Ray variance already
    # accounts for the measured silhouette and coverage.
    # A thin strip of top on an oblique view is compatible with a mostly
    # side silhouette. Scale the penalty by how much the sides can explain.
    top_evidence = np.clip(excess/np.maximum(max_sides, 1e-9), 0., 1.)
    # For a sparse or reconstructed contour the bounding box need not
    # describe the visible faces. Keep its independent cross-view tests.
    incomplete = np.array([bool(r.get("needs_geometry") or r.get("fragments")) for r in regions])
    top_evidence[incomplete[idx]] = 0.
    side_penalty = (top_evidence*excess)**2
    model_error = np.minimum(full_error, side_error + side_penalty[:, None])
    yaw = np.argmin(total(model_error * coverage[:, None]**2), axis=1)[group]
    rows = np.arange(len(group)), yaw
    # Dim or partly occluded faces can be narrower in one view. Require at
    # least one informative silhouette, and reject gross disagreement in any
    # contributing view. A one-pixel edge error is substantial on tiny blobs.
    resolution = 1. / extent[idx, 1:3].min(axis=1)
    shape = model_error[rows]
    shape_uncertainty = np.sqrt(shape + resolution**2)
    valid = ((np.minimum.reduceat(shape_uncertainty, start) <= .5)
             & (np.maximum.reduceat(shape_uncertainty, start) <= .80))
    # Interpolate over the old side/full decision boundary. A pixel at a
    # silhouette edge must not flip the ray correction by a whole face.
    side_advantage = full_error[rows]-side_error[rows]-side_penalty
    side_weight = np.clip((side_advantage-.006)/.012, 0., 1.)[:, None]
    full_mid = .5*(low[rows]+high[rows])
    delta_mid = .5*(side_lo[rows]+side_hi[rows]) - full_mid
    shift = full_mid + side_weight*delta_mid
    # The predicted projected-box midpoint lies shift pixels away from the true
    # projected centre. Invert only on the plane perpendicular to each ray.
    transpose = np.swapaxes(gradient, 1, 2)
    normalized = np.linalg.solve(gradient @ transpose, shift[:, :, None])
    offset = (transpose @ normalized)[:, :, 0] * size
    # A missing fraction of an edge may displace the midpoint by half
    # that fraction. Retain a one-pixel / silhouette noise floor.
    missing = 1.-coverage
    variance = np.maximum(1./scale, _SILHOUETTE_CENTER_NOISE_EDGES)**2 + .25*(missing**2+silhouette_error[rows])
    variance += (side_weight*(1.-side_weight)*delta_mid**2).mean(axis=1)
    precision = projectors / variance[:, None, None]
    cov = np.linalg.inv(total(precision))
    weighted = total(np.einsum("kij,kj->ki", precision, origins[idx]-offset))
    center = (cov @ weighted[..., None])[..., 0]
    miss = np.einsum("kij,kj->ki", projectors, center[group]-origins[idx]+offset)
    residual = np.linalg.norm(miss, axis=1)/size
    # One Huber reweighting pass when there is an independent third ray.
    # Keep the original unweighted geometry check below, even for outliers.
    outliers = (counts[group] > 2) & (residual**2 > 1.5**2 * variance)
    if outliers.any():
        precision[outliers] *= (1.5*np.sqrt(variance[outliers])/residual[outliers])[:, None, None]
        cov = np.linalg.inv(total(precision))
        weighted = total(np.einsum("kij,kj->ki", precision, origins[idx]-offset))
        center = (cov @ weighted[..., None])[..., 0]
        miss = np.einsum("kij,kj->ki", projectors, center[group]-origins[idx]+offset)
        residual = np.linalg.norm(miss, axis=1)/size
    # Test the unconditioned rays. A plane cannot rescue a bad correspondence.
    # Weighting transfers more of the residual to the occluded view. Check
    # mutual consistency at the equal-weight solution, before reweighting.
    unweighted = seed - np.linalg.solve(total(projectors), total(
        np.einsum("kij,kj->ki", projectors, offset))[..., None])[..., 0]
    check = np.einsum("kij,kj->ki", projectors, unweighted[group]-origins[idx]+offset)
    valid &= np.maximum.reduceat(np.linalg.norm(check, axis=1)/size, start) <= np.where(counts > 2, .27, .18)
    mse = total(residual**2)/counts
    shape_mse = total(shape)/counts
    score = shape_mse + total(.25*missing**2)/counts + mse - .025*(counts-2)
    prior = np.zeros(len(groups), dtype=bool)
    if plane is not None:
        normal, d = plane[:3], plane[3]
        gap = (center @ normal - d)/size - .5
        # A cube centre below the surveyed surface cannot be a supported
        # object. Do not turn such a ray match into a tabletop detection.
        valid &= gap >= -.5
        # Soft support only for a partial view, with a second, well-seen
        # silhouette and a plausible independent range. Never snap a stack
        # layer or a raised cube to a nominal height.
        cross = cov @ normal
        innovation = cross @ normal + _SILHOUETTE_CENTER_NOISE_EDGES**2
        prior = (valid & (np.minimum.reduceat(coverage, start) < .85)
                 & (np.maximum.reduceat(coverage, start) > .9)
                 & (np.abs(gap) < .5) & (gap**2 < 6.25*innovation))
        corrected = center - cross*(size*gap/innovation)[:, None]
        reproj = np.einsum("kij,kj->ki", projectors, corrected[group]-origins[idx]+offset)
        compatible = np.linalg.norm(reproj, axis=1)/size <= .2 + .5*missing
        prior &= np.logical_and.reduceat(compatible, start)
        center[prior] = corrected[prior]
        # The centre above is already conditioned on soft table support.
        # Propagate that same rank-one update to the covariance used to
        # compare it with free-space observations. No extra graph factor.
        x = cross[prior]
        cov[prior] -= x[:, :, None]*x[:, None, :] / innovation[prior, None, None]
        score += np.minimum(.25, np.minimum(0.,gap)**2)
    return (valid, center, score, cov*size**2, np.sqrt(mse)*size,
            shape_mse, start, residual*size, scale, coverage, prior)


def _component_boxes(mask, min_area, hsv=None, *, component_masks=None):
    """Enumerate 8-connected colour components, consuming this disposable binary mask."""
    height, width = mask.shape
    # CCOMP lists every foreground island, including islands inside holes.
    # Trace outlines first to avoid allocating a whole int32 label image for each
    # colour. Only measure pixels for components whose extents could pass.
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return
    for i in np.flatnonzero(hierarchy[0, :, 3] == -1):
        contour = contours[i]
        x, y, w, h = cv2.boundingRect(contour)
        box_area = w * h
        if (box_area < min_area or max(w, h) > 3 * min(w, h)
                or x == 0 or y == 0 or x+w == width or y+h == height):
            continue
        # contourArea gives continuous polygon area. Flood the actual connected
        # pixels so holes and thin/diagonal silhouettes keep their true area.
        u, v = contour[0, 0]
        area, _, labels, _ = cv2.floodFill(mask[y:y+h, x:x+w], None, (int(u)-x, int(v)-y), 0, flags=8)
        if area < min_area or area < .25 * box_area:
            continue
        component = labels[1:-1, 1:-1]
        if hsv is not None:
            # Low-chroma attachments (shadows, compression fringes) can move
            # an extremum many pixels. Only trim if a dominant core survives.
            roi = hsv[y:y+h, x:x+w]
            chroma = cv2.multiply(roi[:,:,1], roi[:,:,2], scale=1./255)
            core = cv2.compare(chroma, .45 * cv2.mean(chroma, mask=component)[0], cv2.CMP_GE)
            cv2.bitwise_and(core, component, dst=core)
            retained = cv2.countNonZero(core)
            if max(min_area, .75*area) <= retained < area:
                dx, dy, cw, ch = cv2.boundingRect(core)
                # Keep ordinary shaded edges. Replacing the full silhouette
                # for a tiny trim can systematically bias the centre upward.
                if max((w-cw)/w, (h-ch)/h) >= .05:
                    x, y, w, h, area = x+dx, y+dy, cw, ch, retained
                    component = core[dy:dy+ch, dx:dx+cw]
        if component_masks is not None:
            component_masks.append(component.copy())
        yield x, y, w, h, area


def _fragment_pairs(boxes):
    """Offer a split silhouette as an alternative, retaining both original components."""
    for i, j in combinations(range(len(boxes)), 2):
        x, y, w, h, a = boxes[i]
        u, v, p, q, b = boxes[j]
        # A narrow occluder can split a face. Avoid pairing arbitrary
        # neighbours across empty space or growing one component by a speck.
        if min(a,b)*6 < max(a,b):
            continue
        width, height = max(x+w,u+p)-min(x,u), max(y+h,v+q)-min(y,v)
        gap = max(width-w-p, height-h-q)
        if (gap < -.25*min(w,h,p,q) or gap > .25*max(w,h,p,q) or max(width,height) > 2*min(width,height)
                or a+b < .30*width*height):
            continue
        yield (min(x,u), min(y,v), width, height, a+b), (i,j)


def region_bearing(color, box, area, K, origin, rotation, *, center=None):
    """Use identical calibrated rays for original and separated silhouettes."""
    x, y, w, h = box
    u, v = (x+(w-1)*.5, y+(h-1)*.5) if center is None else center
    optical = np.array([(u-K[0, 2])/K[0, 0], (v-K[1, 2])/K[1, 1], 1.])
    norm = np.linalg.norm(optical)
    pixel_axes = rotation[:, :2].T - optical[:2, None] * rotation[:, 2]
    pixel_axes[1] *= K[1, 1] / K[0, 0]
    return dict(color=color, origin=origin.tolist(), ray=(rotation @ optical / norm).tolist(),
                pixel_axes=pixel_axes.tolist(), focal_over_cos=float(K[0, 0]*norm),
                box=[x, y, w, h], area=area)


def extract_regions(frame, spec, cube_size, *, component_masks=None):
    """Extract full-view image evidence; components have no track identity."""
    if not np.isfinite(cube_size) or cube_size <= 0:
        raise ValueError("Expected a positive cube edge in metres")
    image, K, origin, rotation = camera_geometry(frame, spec)
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    red = cv2.inRange(hsv, (0, 100, 35), (9, 255, 255))
    cv2.bitwise_or(red, cv2.inRange(hsv, (173, 100, 35), (179, 255, 255)), dst=red)
    masks = {"red": red, "green": cv2.inRange(hsv, (39, 60, 35), (83, 255, 255)),
             "blue": cv2.inRange(hsv, (92, 95, 35), (135, 255, 255))}
    regions, alternatives = [], []
    # Original 16-pixel detection floor at fx,fy ~605 px (848x480). A
    # higher-resolution image of the same field should not admit smaller specks.
    min_area = max(16, round(16 * K[0, 0] * K[1, 1] / 605**2))
    for color, mask in masks.items():
        cv2.morphologyEx(mask, cv2.MORPH_OPEN, _KERNEL, dst=mask)
        boxes = list(_component_boxes(mask, min_area, hsv, component_masks=component_masks))
        candidates = [(box, None) for box in boxes]
        if len(boxes) < 128:
            candidates.extend(_fragment_pairs(boxes))
        for (x, y, w, h, area), parts in candidates:
            region = region_bearing(color, (x,y,w,h), area, K, origin, rotation)
            if parts is not None:
                region["fragments"] = list(parts)
                alternatives.append(region)
                continue
            if area < .4 * w * h:
                region["needs_geometry"] = True
            regions.append(region)
    # Never displace an observed component or overflow the frontend budget
    # by adding speculative unions. Fragment indices are local to each colour.
    regions.extend(sorted(alternatives, key=lambda r: -r["area"])[:max(0,128-len(regions))])
    if component_masks is not None:
        # A hypothetical join is never a single-view depth measurement.
        component_masks.extend([None]*(len(regions)-len(component_masks)))
    return regions


def _possible_pairs(left, right, origins, rays, extent, side):
    """Intersect a pair of camera component sets in one vectorized operation."""
    a, b = rays[left], rays[right]
    delta = origins[right[0]] - origins[left[0]]
    cosine = a @ b.T
    sin2 = np.maximum(1.-cosine*cosine, 1e-12)
    da = (a @ delta)[:, None]
    db = (b @ delta)[None, :]
    t = (da-cosine*db)/sin2
    s = (cosine*da-db)/sin2
    pa = origins[left[0]] + a[:, None, :]*t[:, :, None]
    pb = origins[right[0]] + b[None, :, :]*s[:, :, None]
    gap = np.linalg.norm(pa-pb, axis=2) / side
    valid = (sin2 > .12) & (t > 0) & (s > 0) & (gap < .56)
    for indices, distance, transpose in ((left, t, False), (right, s.T, True)):
        # A cube of known size cannot subtend an arbitrary area at the inferred
        # range. Partial side faces can be shorter than one full projected edge.
        scale = distance / (extent[indices, 0:1]*side)
        w = extent[indices, 1:2]*scale
        h = extent[indices, 2:3]*scale
        area = extent[indices, 3:4]*scale*scale
        # Only discard grossly implausible candidates. A one-pixel change
        # near two projected edges is ranked by silhouette fit, not vetoed.
        fits = (w > .44) & (w < 2.65) & (h > .22) & (h < 2.65) & (area > .17) & (area < 3.)
        valid &= fits.T if transpose else fits
    return {(left[i], right[j]) for i, j in zip(*np.nonzero(valid))}


def _crossed_pair(j, confirmed, groups, edges, regions, cameras, rays, origins, centers,
                  scores, start, coverage, side, depth_sensors):
    """Check whether two clipped views are already explained by *different* cubes.

    A low ray residual alone does not resolve an epipolar crossing. Each view
    must independently see a better supported cube along the same ray, at a
    different range. Do not use height, track identity or a known object count.
    """
    pair = groups[j]
    if len(pair) != 2 or len(confirmed) < 2 or max(coverage[start[j]:start[j]+2]) >= .5:
        return False
    alternatives = set()
    for i in pair:
        r = regions[i]
        if r.get("fragments") or r.get("depth_part") or r.get("depth_parts"):
            return False
        if depth_sensors is not None and cameras[i] in depth_sensors and r.get("depth"):
            # A direct range on the displaced patch deserves separate review.
            return False
        matches = []
        for k in confirmed:
            anchor = groups[k]
            if (scores[k] >= scores[j] or max(coverage[start[k]:start[k]+len(anchor)]) < .9
                    or any((min(i, a), max(i, a)) not in edges for a in anchor)):
                continue
            # The ray must intersect the alternate cube's circumsphere. Also
            # require a clearly distinct range (not a neighbouring layer).
            delta = centers[k]-origins[i]
            along = delta @ rays[i]
            if (along <= 0 or np.linalg.norm(delta-along*rays[i]) > np.sqrt(.75)*side
                    or abs((centers[j]-centers[k]) @ rays[i]) <= 2.*side):
                continue
            matches.append(k)
        if len(matches) != 1:
            return False
        k = matches[0]
        if depth_sensors is not None:
            # A synchronous independent depth fit is required for each
            # alternative. Missing depth cannot certify a disappearance.
            gaps = [np.linalg.norm(centers[k]-regions[a]["depth"]["position"])
                    for a in groups[k] if cameras[a] in depth_sensors and regions[a].get("depth")]
            if not gaps or not all(gap <= side for gap in gaps):
                return False
        alternatives.add(k)
    return len(alternatives) == 2


def _background_gaps(j, groups, regions, cameras, centers, side, depth_sensors):
    """Require two synchronous measured backgrounds. One foreground vetoes both."""
    pair = groups[j]
    if len(pair) != 2:
        return None
    gaps = {}
    for i in pair:
        r = regions[i]
        z = r.get("surface_range")
        if (cameras[i] not in depth_sensors or not z or not 12 <= z["samples"] < np.inf or
                r.get("fragments") or r.get("depth_part") or r.get("depth_parts")):
            return None
        axis = np.asarray(z["optical_axis"])
        expected = float((centers[j]-r["origin"]) @ axis)
        gap = z["nearest_z_m"]-expected
        if not (0 < expected and 2*side < gap < 10 and abs(axis @ axis - 1) < 1e-5):
            return None
        if r.get("depth") and np.linalg.norm(centers[j]-r["depth"]["position"]) <= 2*side:
            return None
        gaps[cameras[i]] = gap
    return gaps


def _background_pair(j, anchors_to_test, groups, regions, cameras, centers, side, gaps):
    """A pair can intersect precisely even if one bearing hits distant background.

    Require an independent multi-view cube along the other ray. Never use a
    height, colour or workspace cutoff.
    """
    anchors = []
    for i in groups[j]:
        r = regions[i]
        axis = np.asarray(r["surface_range"]["optical_axis"])
        ray = np.asarray(r["ray"])
        for k in anchors_to_test:
            views = {cameras[p] for p in groups[k]}
            if cameras[i] in views or len(views) < 2:
                continue
            delta = centers[k]-r["origin"]
            if (np.linalg.norm(delta-ray*(delta @ ray)) <= .5*side
                    and abs(delta @ axis-r["surface_range"]["nearest_z_m"]) <= side):
                anchors.append((i,k))
    if len(anchors) == 1:
        i,k = anchors[0]
        return dict(reason="background_ray_crossing", color=regions[i]["color"],
                    position_m=centers[j].tolist(), nearest_z_gap_m=gaps,
                    aligned_sensor=cameras[i], anchor_m=centers[k].tolist(),
                    anchor_sensors=[cameras[p] for p in groups[k]])


def _intersection_quality(rms, side):
    return float(max(0., .98-.30*rms/(.28*side)))


def _resolve_crossings(candidates, groups, regions, cameras, centers, cov, rms, shape,
                       start, coverage, side, score_centroid):
    """Defer a pair only if its two pixels belong to two independent, better fits.

    Looking for a missing third ray would reject occluded cubes. Instead require
    two mutually disjoint, complete multi-view matches, each including one of
    the pair's own components. Resolve this *before* either bearing is consumed.
    """
    anchors = {}
    for weak, _, j in candidates:
        g = groups[j]
        if (weak or len(g) < 3 or rms[j] > .15*side or shape[j] > .16
                or min(coverage[start[j]:start[j]+len(g)]) < .60
                or any(regions[i].get("fragments") or regions[i].get("depth_part")
                       or regions[i].get("depth_parts") for i in g)):
            continue
        for i in g:
            anchors.setdefault(i, []).append(j)
    if not anchors:
        return candidates

    costs = {}
    def cost(j):
        if j not in costs:
            if score_centroid is None:
                costs[j] = float(cov[j].trace())
            else:
                # Only compare competing hypotheses. The native scorer receives
                # raw covariances. No alternative factor is inserted or rescaled twice.
                obs = dict(sensors=[cameras[i] for i in groups[j]],position=centers[j].tolist(),
                           covariance_m2=cov[j].tolist(),quality=_intersection_quality(rms[j],side))
                costs[j] = score_centroid(obs)["quality_decision"]["trace_m2"]
        return costs[j]

    deferred = set()
    for weak, _, j in candidates:
        if weak or len(groups[j]) != 2:
            continue
        i,k = groups[j]
        if i not in anchors or k not in anchors:
            continue
        for a in anchors[i]:
            if k in groups[a] or np.linalg.norm(centers[a]-centers[j]) < .75*side:
                continue
            for b in anchors[k]:
                if (not set(groups[a]).isdisjoint(groups[b])
                        or np.linalg.norm(centers[b]-centers[j]) < .75*side
                        or np.linalg.norm(centers[b]-centers[a]) < .90*side):
                    continue
                if max(cost(a), cost(b)) < cost(j):
                    deferred.add(j)
                    break
            if j in deferred:
                break
    # Keep a disputed pair as a fallback if neither explanation survives.
    return [(weak, float("inf") if j in deferred else score, j) for weak,score,j in candidates]


def triangulate_views(features_by_sensor, cube_size, *, table_plane=None, claimed=None, owners=None,
                      split_tolerance_m=None, depth_sensors=None, score_centroid=None,
                      arm_pose=None, rejected_pairs=None):
    """Match same-colour bearings; depth_sensors is None only on an RGB-only pass."""
    if not np.isfinite(cube_size) or cube_size <= 0:
        raise ValueError("Expected a positive cube edge in metres")
    plane = None if table_plane is None else np.asarray(table_plane, float)
    if plane is not None and (plane.shape != (4,) or not np.isfinite(plane).all()
                              or not np.isclose(np.linalg.norm(plane[:3]), 1., atol=1e-6, rtol=0)):
        raise ValueError("Expected [nx, ny, nz, d] with unit workcell normal")
    results = []
    for color in ("red", "green", "blue"):
        regions, cameras, by_camera, components = [], [], [], []
        for sensor, features in sorted(features_by_sensor.items()):
            items = [r for r in features if r["color"] == color]
            if items:
                first = len(regions)
                components.extend(tuple(first+k for k in r.get("fragments", (i,)))
                                  for i, r in enumerate(items))
                by_camera.append(np.arange(len(regions), len(regions)+len(items)))
                regions.extend(items)
                cameras.extend([sensor]*len(items))
        if len(by_camera) < 2:
            continue
        origins = np.array([r["origin"] for r in regions])
        rays = np.array([r["ray"] for r in regions])
        extent = np.array([[r["focal_over_cos"], *r["box"][2:], r["area"]] for r in regions])
        edges = set()
        for left, right in combinations(by_camera, 2):
            edges.update(_possible_pairs(left, right, origins, rays, extent, cube_size))
        # Extend geometrically valid pairs only through mutually consistent
        # observations from additional cameras. Prefer broader agreement.
        groups = set(edges)
        pending = list(edges)
        while pending:
            group = pending.pop()
            for k in range(group[-1]+1, len(regions)):
                if all((i,k) in edges for i in group):
                    extended = (*group, k)
                    groups.add(extended)
                    pending.append(extended)
        # Preserve all strong-only solutions before offering unused bearings
        # to a sparse component. Several weak views cannot seed an object.
        weak = {i for i, r in enumerate(regions) if r.get("needs_geometry", False)}
        groups = sorted(g for g in groups if not weak.issuperset(g))
        if not groups:
            continue
        valid, centers, scores, cov, rms, shape, start, residual, scale, coverage, prior = _fit_groups(
            groups, regions, origins, rays, extent, cube_size, plane)
        split_parts = {i for parts in components if len(parts) > 1 for i in parts}
        candidates = []
        for j in np.flatnonzero(valid):
            g = groups[j]
            recovery = bool(weak.intersection(g))
            # A coloured reflection can intersect a ray from a separated
            # silhouette extremely well, but at an entirely wrong range.
            if split_tolerance_m is not None:
                parts = [regions[i] for i in g if regions[i].get("depth_part")]
                if (len(parts) != 1 or
                        np.linalg.norm(centers[j]-parts[0]["depth"]["position"]) > split_tolerance_m):
                    continue
            # Two occluded views can otherwise triangulate the left and
            # right fragments separately, making two centres for one cube.
            if (split_parts.issuperset(g)
                    and max(coverage[start[j]:start[j]+len(g)]) < .90):
                continue
            if any(len(components[i]) > 1 for i in g):
                # Joining two pieces always requires an independent, unsplit
                # cube. Both pieces must be small relative to its predicted
                # area, and the joint silhouette must agree at this range.
                if recovery or sum(len(components[i]) > 1 for i in g) != 1:
                    continue
                k = next(k for k,i in enumerate(g) if len(components[i]) > 1)
                # A single piece from another split view is not an anchor.
                if max(coverage[start[j]+p] for p in range(len(g)) if p != k) < .90:
                    continue
                extent_px = scale[start[j]+k]
                if (max(extent[i, 3] for i in components[g[k]]) > .8*extent_px**2
                        or shape[j] > .09):
                    continue
            if recovery:
                # A sparse fragment needs a majority-filled independent anchor,
                # sub-sigma ray agreement and matching projected silhouettes.
                if not any(i not in weak and 2*extent[i,3] >= extent[i,1]*extent[i,2] for i in g):
                    continue
                part = slice(start[j], start[j]+len(g))
                sigma = np.maximum(1./scale[part], _SILHOUETTE_CENTER_NOISE_EDGES)
                if np.any(residual[part] > cube_size*sigma) or shape[j] > np.mean((2*sigma)**2):
                    continue
            candidates.append((recovery, scores[j], j))
        if len(by_camera) >= 3 and split_tolerance_m is None:
            candidates = _resolve_crossings(candidates,groups,regions,cameras,centers,cov,rms,shape,
                                            start,coverage,cube_size,score_centroid)
        used, confirmed = set(), []
        for recovery, _, j in sorted(candidates):
            g = groups[j]
            consumed = {part for i in g for part in components[i]}
            if not used.isdisjoint(consumed):
                continue
            if any(np.linalg.norm(centers[j]-centers[k]) < .5*cube_size for k in confirmed):
                continue
            if _crossed_pair(j, confirmed, groups, edges, regions, cameras, rays, origins, centers,
                             scores, start, coverage, cube_size, depth_sensors):
                continue
            if color == "blue" and depth_sensors:
                rejected = crossed_emitter(j, confirmed, groups, regions, cameras, centers,
                                           cube_size, depth_sensors, arm_pose)
                if rejected:
                    if rejected_pairs is not None:
                        rejected_pairs.append(rejected)
                    continue
            used.update(consumed)
            confirmed.append(j)
        # A spurious pair can score better than the real cube. Decide only
        # after matching disjoint patches, before assigning measurement owners.
        # Two disputed pairs must never serve as each other's explanation.
        disputed = {}
        if depth_sensors and len(confirmed) > 1:
            for j in confirmed:
                gaps = _background_gaps(j,groups,regions,cameras,centers,cube_size,depth_sensors)
                if gaps:
                    disputed[j] = gaps
        anchors = [k for k in confirmed if k not in disputed]
        for j in confirmed:
            if j in disputed:
                background = _background_pair(j,anchors,groups,regions,cameras,centers,
                                              cube_size,disputed[j])
                if background:
                    if rejected_pairs is not None:
                        rejected_pairs.append(background)
                    continue
            g = groups[j]
            consumed = {part for i in g for part in components[i]}
            if claimed is not None:
                # Local references into this one batch, never track identities.
                claimed.update(id(regions[i]) for i in consumed)
            if owners is not None:
                # Associate depth alternatives only with their exact same
                # source components. Never treat a fragment as a full cube.
                for i in g:
                    for part in components[i]:
                        owners[id(regions[part])] = len(results) if len(components[i]) == 1 else None
            quality = _intersection_quality(rms[j],cube_size)
            result = dict(color=color, position=centers[j].tolist(), sensors=[cameras[i] for i in g],
                          quality=float(quality), covariance_m2=cov[j].tolist(), ray_rms_m=float(rms[j]))
            if prior[j]:
                result["table_support_used"] = True
            if len(consumed) > len(g):
                result["joined_fragment_sensors"] = [cameras[i] for i in g if len(components[i]) > 1]
            if weak.intersection(g):
                result["geometry_confirmed_sensors"] = [cameras[i] for i in g if i in weak]
            results.append(result)
    return results
