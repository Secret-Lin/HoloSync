"""Classify a disputed RGB pairing for a stopped review, never as free space."""
import math

import numpy as np

from .stack9_column import ColumnRules


def _times(track, origins, stamp, after, now, skew):
    sensors = set(track["sensors"])
    times = track["image_capture_times_s"]
    if (len(sensors) != 2 or len(track["sensors"]) != 2 or not sensors <= origins.keys()
            or track["measurement_source"] != "rgb_multiview" or set(times) != sensors
            or track.get("visible") is False or track.get("evidence") == "held_obstacle"
            or not all(after < t <= now and stamp-1e-6 <= t <= stamp+skew for t in times.values())):
        return None
    return times


def _gap(track, aligned, stamp, after, now, skew, expected, distance, side):
    """No range on the suspect ray is different from evidence of a foreground surface."""
    q = track["quality_decision"]
    depths = q.get("ray_depth", {})
    alternatives = q.get("alternatives", [])
    if not depths:
        return None if alternatives or "ray_depth_cohort_s" in q else "unknown"
    if set(depths) != {aligned} or q["ray_depth_cohort_s"] != stamp:
        return None
    sample = depths[aligned]
    gap = 1000*sample["signed_gap_m"]
    when = sample["depth_at_s"]
    if (sample["color_at_s"] != track["image_capture_times_s"][aligned]
            or not after < when <= now or not stamp-1e-6 <= when <= stamp+skew
            or not all(math.isfinite(sample[k]) for k in ("color_frame","depth_frame"))
            or not 12 <= sample["samples"] < math.inf or not .55 <= sample["quality"] <= 1
            or not abs(1000*sample["rgb_range_m"] - distance) <= side/2
            or not abs(gap-expected) <= side/2):
        return None
    if any(a["sensors"] != [aligned] or a.get("rejected") != "inconsistent_depth"
           or not abs(1000*a["distance_m"]-gap) <= side/2 for a in alternatives):
        return None
    return gap


def _anchor(layout, inventory, track, row, origins, after, now, skew):
    rules = ColumnRules(layout)
    tol = min(rules.height, rules.planar)
    point = np.asarray(track["xyz_mm"])
    stamp = row["observed_at_s"]
    observed = _times(track, origins, stamp, after, now, skew)
    q = track["quality_decision"]
    if (not observed or q["reason"] != "rgb_only" or track["fusion_health"] != "Degraded"
            or not (tol/1000)**2 < q["trace_m2"] < math.inf
            or (point-1000*np.asarray(layout["sites"][0]["surface_center_xyz"])) @ rules.normal
                <= 3*rules.side):
        return None
    matches = []
    for t in row["tracks"]:
        if t["color"] != track["color"] or t is track:
            continue
        anchor = np.asarray(t["xyz_mm"])
        for sensor in observed:
            origin = np.asarray(origins[sensor])
            distance = math.dist(point,origin)
            if not distance > rules.side:
                return None
            ray = (point-origin)/distance
            gap = float((anchor-point) @ ray)
            miss = math.dist(point+ray*gap,anchor)
            if gap > 2*rules.side and miss <= tol:
                matches.append((sensor,t,gap,miss,distance))
    if len(matches) != 1:
        return None
    sensor, other, gap, miss, distance = matches[0]
    pos = other["xyz_mm"]
    slots = [t for t in inventory["tracks"] if t["color"] == track["color"]
             and math.dist(t["xyz_mm"],pos) <= tol]
    if len(slots) != 1 or not any(rules.candidate(np.asarray(pos)-1000*np.asarray(s["surface_center_xyz"]),1,s.get("id"))
                                  for s in layout["sites"]):
        return None
    # The true stack must be localized without using the contentious bearing.
    times = _times(other, origins, stamp, after, now, skew)
    shared = (set(observed)-{sensor}).pop()
    decision = other["quality_decision"]
    if (not times or sensor in times or times.get(shared) != observed[shared]
            or not 0 < decision["trace_m2"] <= (tol/1000)**2
            or decision["reason"] not in ("min_variance", "rgb_only")):
        return None
    measured = _gap(track,sensor,stamp,after,now,skew,gap,distance,rules.side)
    if measured is None:
        return None
    # Require two depth fits on the independent stack when this pair has
    # none. A missing range is never counted as a background measurement.
    support = set()
    for choice in decision["alternatives"]:
        view, = choice["sensors"]
        if view not in times or not 0 <= choice["distance_m"]*1000 <= rules.side:
            return None
        if .55 <= choice["quality"] <= 1:
            support.add(view)
    if not support or (measured == "unknown" and support != set(times)):
        return None
    return dict(observed_at_s=stamp, object_id=track["object_id"], xyz_mm=track["xyz_mm"],
                color=track["color"], aligned_sensor=sensor, anchor_slot=slots[0]["object_id"],
                anchor_xyz_mm=pos, anchor_sensors=sorted(times), anchor_depth_sensors=sorted(support),
                ray_miss_mm=miss, expected_gap_mm=gap, measured_gap_mm=measured,
                motion_authorized=False)


def disputed_pair(layout, inventory, track, row, origins, *, after, now, skew):
    """Only an isolated extra middle-colour point can justify another stopped window."""
    if (not origins or not 0 < skew < math.inf or
            track.get("color") != layout["layers_bottom_to_top"][1]):
        return None
    try:
        return _anchor(layout,inventory,track,row,origins,after,now,skew)
    except (KeyError, TypeError, ValueError, ArithmeticError):
        return None
