"""Red base landing diagnostics. No control inputs, compensation or motion grants."""
from collections.abc import Mapping
from itertools import combinations
import math

import numpy as np

from .stack9_reviewed_layout import registered_layout
from .stack9_surface import qr_axes
from .workcell_registration import measurement_digest


_SITES = ("S1", "S2", "S3", "S4")
_DIRECTION = "QR right = 0 deg, positive toward QR down = 90 deg, [0,360)"
_EPS = 1.e-9  # Floating point roundoff only, not a placement threshold.


def _vector(values, length=3):
    point = np.asarray(values, dtype=float)
    if point.shape != (length,) or not np.isfinite(point).all():
        raise ValueError("Expected finite offset coordinates")
    return point


def _angle(xy):
    if math.hypot(*xy) <= _EPS:
        return None
    return round(math.degrees(math.atan2(xy[1], xy[0])), 10) % 360.


def measurement(layout, move, tracks, *, stamp, source):
    """Measure ONE placement using an already associated track or ordered window.

    The last exposure is the role used by the task. The other observations
    describe camera dispersion, not additional releases by the robot.
    """
    original = registered_layout(layout)
    site = move["site"]
    if (site not in _SITES or move["color"] != "red" or type(move["layer"]) is not int
            or move["layer"] != 1 or not isinstance(source,str) or not source.strip()
            or not math.isfinite(stamp) or stamp < 0):
        raise ValueError("Expected a timestamped red base placement")
    normal = _vector(original["table_normal_xyz"])
    center, axes = qr_axes(original["qr_corners_ots_mm"],normal)
    spec, = [item for item in original["sites"] if item["id"] == site]
    target = 1000 * _vector(spec["surface_center_xyz"]) + 500 * original["cube_side_m"] * normal
    command = 1000 * _vector(move["place_center_ots_m"])
    if not np.isfinite(target).all() or math.dist(command,target) > 1.e-6:
        raise ValueError("Red command differs from the registered base target")
    samples = [tracks] if isinstance(tracks, Mapping) else list(tracks)
    if len(samples) not in (1,7) or any(
            t.get("color") != "red" or t.get("visible") is False or t.get("evidence") == "held_obstacle"
            for t in samples):
        raise ValueError("Expected a measured red cube or seven red exposures")
    points = np.array([_vector(t["xyz_mm"]) for t in samples])
    observed = points[-1]
    delta = observed-target
    xy = axes@delta
    offsets = (points-target)@axes.T
    return dict(site=site, color="red", layer=1, source=source, observed_at_s=float(stamp),
                sample_count=len(samples), layout_digest=measurement_digest(original),
                direction_convention=_DIRECTION, target_ots_mm=target.tolist(),
                commanded_ots_mm=command.tolist(), observed_ots_mm=observed.tolist(),
                delta_ots_mm=delta.tolist(), height_error_mm=float(delta@normal),
                target_qr_mm=(axes@(target-center)).tolist(),
                observed_qr_mm=(axes@(observed-center)).tolist(), delta_qr_mm=xy.tolist(),
                planar_mm=math.hypot(*xy), angle_deg=_angle(xy),
                window_median_delta_qr_mm=np.median(offsets,axis=0).tolist(),
                motion_authorized=False)


def _group(by_site, sites):
    names = [s for s in sites if s in by_site]
    count = len(names)
    stats = dict(sites=names, count=count, mean_delta_qr_mm=None, mean_planar_mm=None,
                 scatter_rms_mm=None, max_pairwise_mm=None, direction_count=0,
                 direction_concentration=None, circular_mean_deg=None)
    if not count:
        return stats
    vectors = np.array([by_site[s] for s in names])
    radii = np.linalg.norm(vectors,axis=1)
    mean = vectors.mean(axis=0)
    mask = radii > _EPS
    stats.update(mean_delta_qr_mm=mean.tolist(), mean_planar_mm=float(radii.mean()),
                 direction_count=int(mask.sum()))
    if count >= 2:
        # Vector scatter includes changes in both magnitude and direction.
        stats.update(scatter_rms_mm=math.sqrt(float(np.mean(np.sum((vectors-mean)**2,axis=1)))),
                     max_pairwise_mm=max(math.dist(a,b) for a,b in combinations(vectors,2)))
    if stats["direction_count"] >= 2:
        resultant = (vectors[mask]/radii[mask,None]).mean(axis=0)
        stats.update(direction_concentration=min(1.,math.hypot(*resultant)),
                     circular_mean_deg=_angle(resultant))
    return stats


def summarize(records):
    """Keep the first measurement per release site, separating the earlier S1."""
    rows = list(records.values()) if isinstance(records, Mapping) else list(records)
    if len({r["layout_digest"] for r in rows}) > 1:
        raise ValueError("Cannot compare offsets from different station layouts")
    by_site = {}
    for row in sorted(rows,key=lambda r:r["observed_at_s"]):
        if (row["site"] not in _SITES or row["color"] != "red" or row["layer"] != 1
                or not math.isfinite(row["observed_at_s"]) or row["motion_authorized"] is not False):
            raise ValueError("Expected a red placement diagnostic")
        by_site.setdefault(row["site"],_vector(row["delta_qr_mm"],2))
    relative = {s:math.dist(by_site["S1"],vector) for s,vector in by_site.items()
                if s != "S1" and "S1" in by_site}
    # Compare two *fixed* hypotheses on the new releases only. No fitting
    # to those releases and no correction of future setpoints.
    comparison = None
    if relative:
        comparison = dict(sites=sorted(relative),
                          rms_vs_s1_mm=math.sqrt(sum(r*r for r in relative.values())/len(relative)),
                          rms_vs_zero_mm=math.sqrt(sum(float(by_site[s]@by_site[s])
                                                       for s in relative)/len(relative)))
    return dict(direction_convention=_DIRECTION, current=_group(by_site,_SITES[1:]),
                all=_group(by_site,_SITES), vector_distance_to_s1_mm=relative,
                prediction_comparison=comparison,
                repeated_observations=len(rows)-len(by_site), motion_authorized=False)


def format_summary(records):
    """Human-readable diagnostic summary, also valid for an incomplete trial."""
    summary = summarize(records)
    lines = []
    for name, sites in (("current","S2-S4"), ("all","S1-S4")):
        stats = summary[name]
        if stats["count"] == 0:
            continue
        x,y = stats["mean_delta_qr_mm"]
        line = (f"RED {sites} | n={stats['count']} | mean QR (right,down) "
                f"({x:+.2f},{y:+.2f}) mm | mean radius {stats['mean_planar_mm']:.2f} mm")
        if stats["count"] >= 2:
            line += (f" | scatter RMS {stats['scatter_rms_mm']:.2f} mm"
                     f" | max pair {stats['max_pairwise_mm']:.2f} mm")
        if stats["direction_concentration"] is not None:
            line += f" | direction agreement {stats['direction_concentration']:.2f}/1"
        lines.append(line)
    comparison = summary["prediction_comparison"]
    if comparison:
        lines.append(f"New releases | RMS vs S1 bias {comparison['rms_vs_s1_mm']:.2f} mm"
                     f" | RMS vs zero bias {comparison['rms_vs_zero_mm']:.2f} mm | no compensation")
    return "\n".join(lines) or "RED | No measured placements."
