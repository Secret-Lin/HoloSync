"""Expose same-frame measured depth alongside RGB silhouette hypotheses.

This optional observation path never creates a second factor for a matched
image region. No predicted object location or target layout enters the fit.
"""
from functools import lru_cache
import math

import cv2
import numpy as np

from .cube_rgbd_robust import _QUANTILES, _surface_offsets
from .cube_arm_evidence import emitter_patch
from .cube_multiview import region_bearing, triangulate_views
from .cube_rgb_tabletop import camera_geometry


_KERNEL = np.ones((3, 3), np.uint8)


@lru_cache(maxsize=101)
def _offsets(vertical_percent):
    # The surface model marginalizes yaw. Only elevation matters.
    z = vertical_percent / 100.
    return _surface_offsets([math.sqrt(max(0., 1.-z*z)), 0., z])


def attach_depth(frame, spec, side, detections, masks, z_rgb):
    """Attach candidate measurements to the original regions within a worker.

    z_rgb is sparse optical Z in metres. Each nonzero is one actual depth
    sample, not a filled-in pixel in an upsampled depth image.
    """
    rgb, K, origin, rotation = camera_geometry(frame, spec)
    if z_rgb.shape != rgb.shape[:2] or len(detections) != len(masks):
        raise ValueError("Projected depth or component masks do not match RGB")
    for region in detections:
        region.pop("depth", None)
        region.pop("depth_parts", None)
        region.pop("emitter_patch", None)
        region.pop("surface_range", None)
    _fit_depth(detections, masks, z_rgb, K, origin, rotation, side)
    # Keep the RGB list and its fragment indices intact. These alternatives
    # are only eligible on a fresh depth exposure, after normal RGB matching.
    for region, mask in zip(detections, masks, strict=True):
        if mask is not None and not region.get("fragments") and not region.get("depth_part"):
            _surface_range(region, mask, z_rgb, rotation)
        patch = emitter_patch(rgb,z_rgb,region,mask,rotation,side)
        if patch:
            region["emitter_patch"] = patch
        if mask is None or region.get("depth") or region.get("needs_geometry") or region.get("fragments"):
            continue
        x, y, w, h = region["box"]
        if min(w,h) < 15 or region["area"] >= .8*w*h:
            continue
        z = z_rgb[y:y+h, x:x+w]
        samples = z[(mask != 0) & (z > .01) & (z < 10.)]
        if len(samples) < 24 or np.ptp(samples) <= 2*side:
            continue
        pair = _separate(region, mask, K, origin, rotation)
        if not pair:
            continue
        parts, patches = zip(*pair)
        _fit_depth(parts, patches, z_rgb, K, origin, rotation, side)
        if (all("depth" in part for part in parts)
                and math.dist(*(part["depth"]["position"] for part in parts)) > 2*side):
            region["depth_parts"] = parts


def _surface_range(region, mask, z_rgb, rotation):
    """Keep the nearest actual pixel even when a patch cannot fit a cube.

    This is optical Z, not a centre, pose or independent fusion factor.
    A foreground pixel takes precedence over any number of background ones.
    """
    x,y,w,h = region["box"]
    z = z_rgb[y:y+h, x:x+w]
    v,u = np.nonzero((mask != 0) & (z > .01) & (z < 10.))
    if (len(v) < 12 or np.ptp(u) < .4*w or np.ptp(v) < .4*h
            or not np.any((np.abs(2*u+1-w) <= .5*w) & (np.abs(2*v+1-h) <= .5*h))):
        return
    region["surface_range"] = dict(nearest_z_m=float(np.min(z[v,u])), samples=len(v),
                                   optical_axis=rotation[:,2].tolist())


def _separate(region, mask, K, origin, rotation):
    """Two substantial cores joined by a thin neck, partitioning observed pixels only."""
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT)
    distance = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
    cores = (distance > .5*distance.max()).astype(np.uint8)
    count, _, stats, centers = cv2.connectedComponentsWithStats(cores)
    if count != 3 or min(stats[1:, cv2.CC_STAT_AREA]) < .04*region["area"]:
        return
    a,b = centers[1:]
    u,v = .5*(a+b)
    y,x = np.ogrid[:mask.shape[0], :mask.shape[1]]
    first = (x-u)*(a[0]-b[0]) + (y-v)*(a[1]-b[1]) >= 0.
    left, top = region["box"][:2]
    pair = []
    for pixels in (mask*first, mask*(~first)):
        x,y,w,h = cv2.boundingRect(pixels)
        # A narrow bridge can move a bounding-box extreme many pixels.
        # Keep the actual extent for silhouette checks, not for the bearing.
        moments = cv2.moments(pixels, binaryImage=True)
        area = int(moments["m00"])
        if not area:
            return
        center = left + moments["m10"]/area, top + moments["m01"]/area
        part = region_bearing(region["color"], (left+x,top+y,w,h), area, K, origin, rotation, center=center)
        pair.append((dict(part, depth_part=True), pixels[y:y+h, x:x+w]))
    return pair


def _fit_depth(detections, masks, z_rgb, K, origin, rotation, side):
    for region, mask in zip(detections, masks, strict=True):
        if mask is None or region.get("needs_geometry") or region.get("fragments"):
            continue
        x, y, w, h = region["box"]
        if min(w,h) < 5 or region["area"] < .5*w*h:
            continue
        z = z_rgb[y:y+h, x:x+w]
        core = cv2.erode(mask, _KERNEL, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        v,u = np.nonzero((core != 0) & (z > .01) & (z < 10.))
        if len(v) < 12:
            continue
        depth = z[v,u]
        ray = np.asarray(region["ray"])
        optical = rotation.T @ ray
        if optical[2] <= 0.:
            continue
        # Estimate range to the centre, not the nearest visible face.
        ranges = depth * (optical[2] + (u+x-K[0,2])*optical[0]/K[0,0]
                           + (v+y-K[1,2])*optical[1]/K[1,1])
        estimates = np.quantile(ranges, _QUANTILES)-side*_offsets(round(min(1.,abs(ray[2]))*100))
        distance = float(np.median(estimates))
        spread = float(np.ptp(estimates))
        if spread > .4*side or distance <= side:
            continue
        # A few foreground pixels on a background plane cannot by themselves
        # establish a cube. Demand surface support distributed over the ROI.
        inside = np.abs(ranges-distance) <= side
        if (inside.sum() < max(12, .65*len(v)) or np.ptp(u[inside]) < .4*w
                or np.ptp(v[inside]) < .4*h):
            continue
        edge = region["focal_over_cos"]*side/distance
        if (not .60 <= region["area"]/edge**2 <= 2.1
                or min(w,h) < .65*edge or max(w,h) > 2.1*edge):
            continue
        # Conservative model, not a measurement calibration for this profile.
        across = max(.13*side, distance/region["focal_over_cos"])
        axial = max(.30*side, spread)
        cov = across**2*np.eye(3) + (axial**2-across**2)*np.outer(ray,ray)
        region["depth"] = dict(position=(origin+distance*ray).tolist(),
                               samples=int(inside.sum()), spread_m=spread,
                               quality=float(.80-.35*spread/side), covariance_m2=cov.tolist())


def _depth_time(f, oldest, newest, skew, earliest):
    meta = f.metadata
    when = meta.get("depth_capture_monotonic_s")
    if (meta.get("parallel_depth_status") == "ready" and when is not None and math.isfinite(when)
            and when > earliest and max(newest,when)-min(oldest,when) <= skew
            and meta.get("color_frame_number") == f.sequence and meta.get("depth_frame_number") is not None):
        return when


def consensus_depth_sensors(frames, *, skew, earliest):
    """Depth eligible to corroborate an RGB association, never a new factor.

    Apply the same exposure fence and skew budget as depth alternatives. Two
    samples can each fit the RGB interval but be too far apart from each other.
    Avoid choosing one side arbitrarily when that happens.
    """
    colors = [f.observed_at_s for f in frames]
    oldest, newest = min(colors), max(colors)
    stamps = {f.sensor_id: t for f in frames
              if f.metadata.get("color_capture_monotonic_s") == f.observed_at_s
              and (t := _depth_time(f, oldest, newest, skew, earliest)) is not None}
    if stamps and max(stamps.values()) - min(stamps.values()) > skew:
        return frozenset()
    return frozenset(stamps)


def ray_depth_checks(joint, regions, owners, frames, side, *, skew, earliest, min_quality):
    """Measure range disagreement along the *original* pair of RGB rays.

    A fitted range may contradict a crossing even when its 3D centre fails
    the table-height test. Return only scalar ranges and exposure provenance.
    Nothing here is a pose, factor, association, or update of a frame clock.
    """
    eligible = consensus_depth_sensors(frames, skew=skew, earliest=earliest)
    pairs = {i: item for i, item in enumerate(joint)
             if len(item["sensors"]) == 2 and not item.get("joined_fragment_sensors")
             and not item.get("geometry_confirmed_sensors") and not item.get("depth_split_times_s")}
    checks = {}
    if not eligible or not pairs:
        return checks
    for f in frames:
        sensor, meta = f.sensor_id, f.metadata
        if sensor not in eligible:
            continue
        matched = {}
        for region in regions[sensor]:
            index = owners.get(id(region))
            if index in pairs and sensor in pairs[index]["sensors"]:
                matched.setdefault(index, []).append(region)
        for index, owned in matched.items():
            if len(owned) != 1:
                continue
            region, item = owned[0], pairs[index]
            depth = region.get("depth")
            if (not depth or region["color"] != item["color"] or region.get("needs_geometry")
                    or region.get("fragments") or region.get("depth_part") or region.get("depth_parts")
                    or not min_quality <= depth["quality"] <= 1 or depth.get("samples", 0) < 12
                    or not 0 <= depth.get("spread_m", math.inf) <= .4*side):
                continue
            ray = np.asarray(region["ray"], dtype=float)
            origin = np.asarray(region["origin"], dtype=float)
            rgb = np.asarray(item["position"]) - origin
            fitted = np.asarray(depth["position"]) - origin
            rgb_range, measured = float(rgb @ ray), float(fitted @ ray)
            if (not math.isclose(float(ray @ ray), 1., abs_tol=1e-5)
                    or not (math.isfinite(rgb_range) and math.isfinite(measured))
                    or min(rgb_range, measured) <= 0 or np.linalg.norm(rgb-rgb_range*ray) > side/2
                    or np.linalg.norm(fitted-measured*ray) > 1e-6):
                continue
            checks.setdefault(index, {})[sensor] = dict(
                rgb_range_m=rgb_range, signed_gap_m=measured-rgb_range,
                quality=depth["quality"], samples=depth["samples"],
                color_at_s=f.observed_at_s, color_frame=f.sequence,
                depth_at_s=meta["depth_capture_monotonic_s"], depth_frame=meta["depth_frame_number"])
    return checks


def recover_touching(joint, by_sensor, owners, frames, side, plane, *, skew, earliest, tolerance):
    """Recover a missed stereo pair without displacing or reusing any matched pixel.

    Only one view is partitioned per hypothesis. Both halves have measured
    range, and each new position needs another independent RGB bearing.
    """
    times = [f.observed_at_s for f in frames]
    oldest, newest = min(times), max(times)
    for frame in frames:
        sensor = frame.sensor_id
        parts = [p for r in by_sensor[sensor] if id(r) not in owners for p in r.get("depth_parts", ())]
        if not parts or len(parts)+len(by_sensor[sensor]) > 128:
            continue
        when = _depth_time(frame, oldest, newest, skew, earliest)
        if when is None:
            continue
        parts = [p for p in parts if all(r["color"] != p["color"] or
                                         math.dist(p["depth"]["position"], r["position"]) >= .9*side
                                         for r in joint)]
        if not parts:
            continue
        colors = {p["color"] for p in parts}
        # Score competing pairs and triples together rather than accepting
        # the first camera in enumeration order.
        free = {other: [r for r in items if r["color"] in colors and id(r) not in owners
                        and not (r.get("fragments") or r.get("depth_parts") or r.get("depth_part"))]
                for other, items in by_sensor.items() if sensor != other}
        free[sensor] = parts
        paired = {}
        extra = triangulate_views(free, side, table_plane=plane, owners=paired, split_tolerance_m=tolerance)
        for i, item in enumerate(extra):
            if any(math.dist(item["position"], r["position"]) < .9*side for r in joint):
                continue
            # A different cube on the same line of sight can also satisfy
            # stereo geometry. Veto contradictory, synchronous range data
            # from the supporting view, without requiring it to have depth.
            if any(math.dist(r["depth"]["position"], item["position"]) > side
                   for f in frames if f.sensor_id != sensor
                   and _depth_time(f, min(oldest, when), max(newest, when), skew, earliest) is not None
                   for r in free[f.sensor_id] if paired.get(id(r)) == i and r.get("depth")):
                continue
            part = next(p for p in parts if paired.get(id(p)) == i)
            by_sensor[sensor].append(part)
            for key, owner in paired.items():
                if owner == i:
                    owners[key] = len(joint)
            item["depth_split_times_s"] = {sensor: when}
            joint.append(item)
            oldest, newest = min(oldest, when), max(newest, when)
            frame.observed_at_s = min(frame.observed_at_s, when)
    return oldest, newest


def _adjacent_layer(candidate, index, joint, regions, owners, side, plane):
    """Distinguish two layers despite a relative RGB vs depth range bias.

    The neighbouring RGB intersection must have its own independently fitted
    region in this same depth image. Compare those two *measured* depths,
    without snapping the candidate to a grid or borrowing its neighbour's pose.
    """
    other = joint[index]
    sensor, = candidate["sensors"]
    sources = other.get("sensors") or ()
    if (plane is None or candidate["color"] == other["color"]
            or sensor not in sources or len(set(sources)) < 2):
        return None
    partners = [r for r in regions if owners.get(id(r)) == index]
    if (len(partners) != 1 or partners[0]["color"] != other["color"]
            or partners[0].get("fragments") or partners[0].get("needs_geometry")
            or partners[0].get("depth_part")):
        return None
    paired = partners[0].get("depth")
    if (not paired or "quality" not in paired or "quality" not in other
            or not math.dist(other["position"], paired["position"]) <= .5*side):
        return None
    normal = np.asarray(plane[:3])
    if not math.isclose(np.linalg.norm(normal), 1., abs_tol=1e-6):
        return None
    p, q = np.asarray(candidate["position"]), np.asarray(other["position"])
    # Both observed heights must be close to distinct, consecutive cube
    # layers relative to the measured plane. No task site or colour order.
    a, b = ((float(x @ normal)-plane[3])/side for x in (p,q))
    if not (math.isfinite(a) and math.isfinite(b)):
        return None
    i, j = math.floor(a), math.floor(b)
    if (min(i,j) < 0 or abs(i-j) != 1
            or max(abs(a-i-.5), abs(b-j-.5)) > 1/3):
        return None
    # Require vertical alignment in both estimates. The depth/depth
    # separation must match one physical edge to within a quarter edge.
    delta = p-np.asarray(paired["position"])
    rise = float(delta @ normal)
    if not ((a-b)*(i-j) >= .6
            and np.linalg.norm((p-q)-normal*((a-b)*side)) <= side/3
            and abs(rise/side-(i-j)) <= .25
            and np.linalg.norm(delta-normal*rise) <= .25*side):
        return None
    return dict(neighbor_color=other["color"], neighbor_quality=other["quality"],
                neighbor_depth_quality=paired["quality"], rgb_depth_gap_m=math.dist(p, q),
                same_view_rise_m=rise)


def depth_options(joint, by_sensor, owners, frames, side, plane, *, skew, earliest):
    """Yield (joint index or None, depth observation) without ranking modalities."""
    normal = np.asarray(plane[:3]) if plane is not None else None
    colors = [f.observed_at_s for f in frames]
    oldest, newest = min(colors), max(colors)
    for f in frames:
        meta = f.metadata
        when = _depth_time(f, oldest, newest, skew, earliest)
        if when is None:
            continue
        for region in by_sensor[f.sensor_id]:
            depth = region.get("depth")
            if not depth or region.get("fragments") or region.get("needs_geometry"):
                continue
            key = id(region)
            if key in owners and owners[key] is None:  # part of a joined component
                continue
            p = np.asarray(depth["position"])
            if not np.isfinite(p).all() or (normal is not None and p@normal-plane[3] < .15*side):
                continue
            color = region["color"]
            candidate = dict(depth, color=color, sensors=[f.sensor_id],
                measurement_source="single_rgbd", depth_capture_at_s=when,
                color_frame_number=f.sequence, depth_frame_number=meta["depth_frame_number"])
            if key in owners:
                yield owners[key], candidate
                continue
            # A remaining camera can see the same object as a stereo pair.
            # Ambiguous bearings cannot be assigned to either object.
            ray = np.asarray(region["ray"])
            origin = np.asarray(region["origin"])
            projected = []
            for i, item in enumerate(joint):
                if item["color"] == color:
                    delta = item["position"]-origin
                    if delta@ray > 0 and np.linalg.norm(delta-ray*(delta@ray)) < .85*side:
                        projected.append(i)
            if len(projected) == 1:
                sources = joint[projected[0]].get("sensors")
                if sources and f.sensor_id not in sources:
                    yield projected[0], candidate
            elif not projected:
                near = [i for i, item in enumerate(joint) if not math.dist(item["position"], p) >= .90*side]
                if not near:
                    yield None, candidate
                elif len(near) == 1:
                    evidence = _adjacent_layer(candidate, near[0], joint, by_sensor[f.sensor_id],
                                               owners, side, plane)
                    if evidence:
                        yield None, dict(candidate, adjacent_layer=evidence)


def supplement(joint, by_sensor, claimed, frames, side, plane, *, skew, earliest):
    """Unmatched depth only, for replay of the original RGB-first policy."""
    candidates = [d for owner, d in depth_options(joint, by_sensor, dict.fromkeys(claimed), frames,
                       side, plane, skew=skew, earliest=earliest) if owner is None and "adjacent_layer" not in d]
    colors = [f.observed_at_s for f in frames]
    oldest, newest = min(colors), max(colors)
    result = []
    for candidate in sorted(candidates, key=lambda r: -r["quality"]):
        if any(math.dist(candidate["position"], r["position"]) < .90*side for r in result):
            continue
        # Keep the complete admitted exposure interval within the same skew gate.
        when = candidate["depth_capture_at_s"]
        if max(newest,when)-min(oldest,when) > skew:
            continue
        newest, oldest = max(newest,when), min(oldest,when)
        result.append(candidate)
    return result
