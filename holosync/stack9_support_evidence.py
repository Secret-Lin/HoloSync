"""Read-only evidence for a named red/green review while Stack9 is stopped.

A transient still blocks the whole window. A single range contradiction can
justify waiting for new exposures, never erasing a positive observation.
The caller retains its original tracks, clock, support epoch and obstacle holds.
"""
import math

import numpy as np

from .rgb_stack9 import COLORS, site_count
from .stack9_column import ColumnRules
from .stack9_human_review import support_receipt


def _depth(track, stamp, fence, now, rules, used, offset, min_quality):
    """Check the original RGB rays, not a depth pose fitted to a held track."""
    sensors = track.get("sensors", ())
    decision = track.get("quality_decision") or {}
    rays = decision.get("ray_depth") or {}
    trace = decision.get("trace_m2", 0.)
    if (track.get("fusion_health") != "Degraded" or
            track.get("measurement_source") != "rgb_multiview" or
            len(sensors) != 2 or len(set(sensors)) != 2 or
            any(not isinstance(s, str) or not s for s in sensors) or
            decision.get("reason") != "rgb_only" or decision.get("alternatives") or
            not math.isfinite(trace) or trace <= (min(rules.planar, rules.height)/1000)**2 or
            decision.get("ray_depth_cohort_s") != stamp or not rays or
            not set(rays).issubset(sensors) or not 0 < min_quality <= 1):
        return None
    captures = track.get("image_capture_times_s", {})
    if set(captures) != set(sensors) or not all(fence < t <= now for t in captures.values()):
        return None

    # ray_depth_checks already enforces the rig quality, pixel and skew limits.
    # Check the cohort binding again. A second ray supporting RGB vetoes a wait.
    gaps = {}
    for sensor, sample in rays.items():
        color, depth = sample.get("color_at_s"), sample.get("depth_at_s", math.nan)
        signed = sample.get("signed_gap_m", math.nan) * 1000
        distance = sample.get("rgb_range_m", math.nan)
        if (color != captures[sensor] or not fence < depth <= now or
                not math.isfinite(distance) or distance <= 0 or
                not math.isfinite(signed) or signed <= rules.side/2 or
                abs(signed-offset) > rules.side/2 or
                not min_quality <= sample.get("quality", 0.) <= 1 or
                not 12 <= sample.get("samples", 0) < math.inf):
            return None
        for key in ("color_frame", "depth_frame", "color_at_s", "depth_at_s"):
            value = sample.get(key)
            if value is None or not math.isfinite(value) or (sensor, key, value) in used:
                return None
            used.add((sensor, key, value))
        gaps[sensor] = signed
    return gaps


def review_support_window(layout, receipt, rows, *, after, now, max_age_s, min_quality=.55):
    """Classify only this support's live evidence. No result authorizes motion.

    clear means no local discrepancy. transient requires a fresh, disjoint
    clean window and the independent obstacle review. conflict/invalid cannot
    be explained as a transient. Missing red alone never becomes a measurement.
    """
    samples = []
    site = None

    def result(status, reason):
        return dict(status=status, reason=reason, site=site, samples=samples,
                    motion_authorized=False, needs_clean_window=status == "transient")

    try:
        rows = list(rows)
        stamps = [r["observed_at_s"] for r in rows]
        rules = ColumnRules(layout)
        tol = min(rules.planar, rules.height)
        item, = receipt["items"]
        site = item["site"]
        checked = support_receipt(dict(scope="support", items=[receipt["prompt"]]),
                                  item, receipt["done_at_s"], tol)
        if (not checked or any(receipt[k] != v for k,v in checked.items()) or
                (item["missing_color"], item["missing_layer"]) != ("red", 1) or
                item["motion_authorized"] is not False or receipt["motion_authorized"] is not False or
                receipt["entry_authorized"] is not False or tuple(layout["layers_bottom_to_top"]) != COLORS):
            return result("invalid", "Unverified red/green support receipt")
        if (len(rows) != 7 or not all(map(math.isfinite, [after, now, max_age_s, *stamps])) or
                not max(after, item["observed_at_s"]) < stamps[0] <= stamps[-1] <= now <= stamps[0]+max_age_s or
                any(a >= b for a,b in zip(stamps, stamps[1:])) or
                any(r.get("status") in ("no_fresh_scene", "frame_mismatch") or
                    r.get("frame_id", layout["frame"]) != layout["frame"] or
                    r.get("calibration_id", layout["calibration_id"]) != layout["calibration_id"] for r in rows)):
            return result("invalid", "Need seven fresh exposures for this support")
        column, = [s for s in layout["sites"] if s["id"] == site]
        surface = 1000*np.asarray(column["surface_center_xyz"])
        red = np.asarray(item["historical_xyz_mm"])
        green = np.asarray(item["green_xyz_mm"])
        if (not rules.candidate(red-surface, 0, site) or not rules.candidate(green-surface, 1, site)
                or not rules.aligned(red, green)):
            return result("invalid", "Support outside registered column")

        tops, used = [], set()
        fence = max(after, item["observed_at_s"], now-max_age_s)
        for row in rows:
            lower, upper, handles = [], [], set()
            reds = 0
            for track in row["tracks"]:
                pos = np.asarray(track["xyz_mm"], dtype=float)
                handle = track["object_id"]
                if (pos.shape != (3,) or not np.isfinite(pos).all() or not handle or
                        handle in handles or track.get("visible") is False or
                        track.get("evidence") == "held_obstacle"):
                    return result("invalid", "Expected actual unique camera observations")
                handles.add(handle)
                reds += track["color"] == "red"
                if rules.lateral(pos-red) > rules.side:
                    continue
                if track["color"] == "red":
                    lower.append((track, pos))
                elif track["color"] == "green":
                    upper.append(pos)
                else:
                    return result("conflict", "Unexpected object at reviewed support")
            if (len(upper) != 1 or len(lower) > 1 or reds > site_count(layout) or
                    (not lower and reds == site_count(layout))):
                return result("conflict", "Ambiguous, relocated or missing support")
            top, = upper
            if (not rules.candidate(top-surface, 1, site) or not rules.aligned(red, top) or
                    any(math.dist(top, other) > tol for other in [green, *tops])):
                return result("conflict", "Green no longer matches reviewed support")
            tops.append(top)
            if not lower:
                continue
            (track, pos), = lower
            offset = math.dist(pos, red)
            if offset <= tol and rules.candidate(pos-surface, 0, site) and rules.aligned(pos, top):
                continue
            sample = dict(observed_at_s=row["observed_at_s"], object_id=track["object_id"],
                          color="red", xyz_mm=pos.tolist(), offset_mm=offset)
            samples.append(sample)
            height = float((pos-surface) @ rules.normal)
            if not tol < offset < rules.side or abs(height-rules.side/2) > rules.height:
                return result("conflict", "Unexplained red outside base band")
            gaps = _depth(track, row["observed_at_s"], fence, now, rules, used, offset, min_quality)
            if not gaps:
                return result("conflict", "Red observation lacks independent depth contradiction")
            sample["signed_gaps_mm"] = gaps
        if len(samples)*2 >= len(rows):
            return result("conflict", "Persistent red discrepancy")
        if samples:
            return result("transient", "Contradicted two-view red. Keep stopped for a new clean window")
        return result("clear", "Reviewed support consistent with current observations")
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError, IndexError):
        return result("invalid", "Malformed support evidence")
