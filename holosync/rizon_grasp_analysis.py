"""Offline ball consistency. Never recalibrate or write a controller transform.

X = OTS <- robot base, Y = flange <- EE rigid body. An EE-local ball
coordinate learned from the fit holds is pushed through X B(t) Y. The
measurement is the raw ball in OTS, not the center of the grasped object.
"""
from collections import Counter, deque
import math

import numpy as np

from .rizon_sampling import _angle, stable, summarize
from .spatial import RigidTransform, rotate


WINDOW_S, MIN_PAIRS, MAX_GAP_S = 1.5, 18, .18
MIN_HOLDS = 6
POSE_FIELDS = ("base_from_flange", "ots_from_marker")


def _pose(pose):
    if abs(math.hypot(*pose["rotation"]) - 1.) > .001:
        raise ValueError("Expected a normalized xyzw quaternion")
    return RigidTransform(position=pose["position"], rotation=pose["rotation"])


def _ball(row):
    p = np.asarray(row["ball_ots_m"], dtype=float)
    if p.shape != (3,) or not np.isfinite(p).all():
        raise ValueError("Expected a finite 3D ball observation in metres")
    return p


def _connected(prev, row):
    return (prev is not None and prev["valid"] and row["valid"]
            and prev["epoch"] == row["epoch"]
            and 0 < row["t_s"]-prev["t_s"] <= MAX_GAP_S)


class HoldTracker:
    """A causal pose-only selector. Ball or registration residuals never choose holds."""

    def __init__(self):
        self.window = deque()
        self.holds = []
        self.static_ranges = []
        self.status = "Waiting for a stationary pose"
        self.index = -1

    @property
    def count(self):
        return len(self.holds)

    def add(self, row):
        self.index += 1
        if not math.isfinite(row["t_s"]):
            raise ValueError("Expected a finite host time")
        if not row["valid"]:
            self.window.clear()
            self.status = row.get("reason") or "Tracking unavailable"
            return None
        if self.window and not _connected(self.window[-1], row):
            self.window.clear()
        self.window.append(row)
        while len(self.window) > 1 and row["t_s"]-self.window[1]["t_s"] >= WINDOW_S:
            self.window.popleft()
        span = row["t_s"]-self.window[0]["t_s"]
        if span < WINDOW_S or len(self.window) < MIN_PAIRS:
            self.status = f"Gathering continuous pairs ({span:.1f}/{WINDOW_S:.1f} s)"
            return None
        means, stats = {}, {}
        for name in POSE_FIELDS:
            means[name], stats[name] = summarize([r[name] for r in self.window])
            if not stable(stats[name]):
                self.status = f"Moving or unstable {name}. Hold still for 2-3 s."
                return None

        start = self.index + 1 - len(self.window)
        if self.static_ranges and start <= self.static_ranges[-1][1]:
            self.static_ranges[-1][1] = self.index
            self.status = "Stationary. Change position or orientation for another hold."
            return None
        self.static_ranges.append([start, self.index])
        for old in self.holds:
            for name, distance, angle in (("base_from_flange", .030, 8.), ("ots_from_marker", .003, 1.)):
                a, b = means[name], old[name]
                if (math.dist(a["position"], b["position"]) < distance
                        and _angle(a["rotation"], b["rotation"]) < angle):
                    self.status = f"Near hold {old['id']}. Change pose by 30 mm or 8 deg."
                    return None
        hold = dict(id=self.count+1, start_index=start, end_index=self.index,
                    start_s=self.window[0]["t_s"], end_s=row["t_s"], count=len(self.window),
                    ball_ots_m=np.mean([_ball(r) for r in self.window], axis=0).tolist(),
                    stability=stats, **means)
        self.holds.append(hold)
        self.status = f"Saved hold {hold['id']}. Change position or orientation."
        return hold


def _stats(deltas_m):
    if not len(deltas_m):
        return dict(count=0, rms_mm=None, max_mm=None, bias_xyz_mm=None, axis_rms_mm=None)
    mm = np.asarray(deltas_m)*1000.
    d = np.linalg.norm(mm, axis=1)
    return dict(count=len(d), rms_mm=float(np.sqrt(np.mean(d*d))), max_mm=float(d.max()),
                bias_xyz_mm=mm.mean(axis=0).tolist(), axis_rms_mm=np.sqrt((mm*mm).mean(axis=0)).tolist())


def _coverage(holds):
    """Report orientation diversity separately from a successful numerical fit."""
    if not holds:
        return None
    poses = [h["base_from_flange"] for h in holds]
    xyz = np.array([p["position"] for p in poses])
    rotations = np.array([[rotate(p["rotation"], axis) for axis in np.eye(3)]
                          for p in poses]).transpose(0, 2, 1)
    # For each unit tool-frame direction u, measure how far R_i u varies.
    # The minimum is zero for rotations about a single common axis.
    centered = rotations-rotations.mean(axis=0)
    least = np.linalg.svd(centered.reshape(-1, 3), compute_uv=False)[-1]/math.sqrt(len(poses))
    return dict(base_xyz_span_mm=(np.ptp(xyz, axis=0)*1000).tolist(),
                max_rotation_difference_deg=max(_angle(p["rotation"], q["rotation"])
                                                for p in poses for q in poses),
                least_axis_rms_chord=float(least))


def _runs(rows):
    """Contiguous valid spans, inclusive start and exclusive end."""
    start = None
    for i, row in enumerate(rows):
        if start is not None and not _connected(rows[i-1], row):
            yield start, i
            start = None
        if row["valid"] and start is None:
            start = i
    if start is not None:
        yield start, len(rows)


def _phases(rows, ranges):
    phase = ["transition" if r["valid"] else "invalid" for r in rows]
    for low, high in _runs(rows):
        for i in range(low, high):
            # A short baseline avoids labeling sub-millimetric pose noise as motion.
            a, b = rows[max(low, i-1)], rows[min(high-1, i+1)]
            if all(math.dist(a[k]["position"], b[k]["position"]) >= .003 or
                   _angle(a[k]["rotation"], b[k]["rotation"]) >= 1. for k in POSE_FIELDS):
                phase[i] = "motion"
    for lo, hi in ranges:
        phase[lo:hi+1] = ["static"]*(hi-lo+1)
    return phase


def _motion_lag(rows, phases, predicted_markers):
    """Shift OTS marker origin against predicted EE origin on a fixed set of times.

    This timing diagnostic uses neither fitted ball offsets nor hold residuals.
    A common DC bias is removed; flat/ambiguous profiles produce no estimate.
    """
    result = dict(status="not_estimated", lag_ms=None, grid_ms=10,
                  meaning="Compare robot(t) with OTS(t+lag). Positive means OTS appears later.",
                  applied=False, method="EE origin, demeaned position residual; no gap interpolation")
    grid = np.arange(-200, 201, 10)
    errs = []
    for lo, hi in _runs(rows):
        t = np.array([row["t_s"] for row in rows[lo:hi]])
        keep = (np.asarray(phases[lo:hi]) == "motion") & (t >= t[0]+.2) & (t <= t[-1]-.2)
        if not keep.any():
            continue
        measured = np.array([r["ots_from_marker"]["position"] for r in rows[lo:hi]])
        predicted = predicted_markers[lo:hi][keep]
        sample_times = t[keep][None, :] + grid[:, None]*.001
        shifted = np.stack([np.interp(sample_times, t, col) for col in measured.T], axis=-1)
        errs.append((predicted[None, :, :]-shifted)*1000.)
    count = sum(e.shape[1] for e in errs)
    result["motion_samples"] = count
    if count < 24:
        return dict(result, reason="Too few continuously tracked moving samples")
    err = np.concatenate(errs, axis=1)
    err -= err.mean(axis=1, keepdims=True)
    score = np.sqrt(np.mean(np.sum(err**2, axis=2), axis=1))
    i = int(np.argmin(score))
    result.update(zero_shift_rms_mm=float(score[len(grid)//2]), best_rms_mm=float(score[i]))
    if i in (0, len(grid)-1):
        return dict(result, reason="Best lag at search boundary")
    margin = float(score[np.abs(grid-grid[i]) >= 60].min()-score[i])
    if margin < max(.5, .1*score[i]):
        return dict(result, reason="Insufficient velocity variation or ambiguous timing")
    return dict(result, status="diagnostic_only", lag_ms=int(grid[i]))


def analyze(rows, ots_from_robot, flange_from_marker):
    """Return a diagnostic JSON report and a list with one plot entry per input."""
    X, Y = _pose(ots_from_robot), _pose(flange_from_marker)
    rows = list(rows)
    tracker = HoldTracker()
    size = len(rows)
    marker_local = np.zeros((size, 3))
    predicted_marker = np.zeros((size, 3))
    transforms = {}
    for i, row in enumerate(rows):
        if i and row["t_s"] < rows[i-1]["t_s"]:
            raise ValueError("Out-of-order capture time")
        tracker.add(row)
        if row["valid"]:
            measured = _pose(row["ots_from_marker"])
            marker_local[i] = measured.inverse().point(_ball(row))
            transforms[i] = X.compose(_pose(row["base_from_flange"])).compose(Y)
            predicted_marker[i] = transforms[i].position

    holds = tracker.holds
    phases = _phases(rows, tracker.static_ranges)
    warnings = ["Single ball only. No cube center or orientation validation, TCP activation or motion approval.",
                "Motion residuals are unshifted and may include timing and tracking error."]
    n = tracker.count
    nfit = n*2//3 if n >= MIN_HOLDS else n
    if n < MIN_HOLDS:
        warnings.append("Fewer than six distinct stable poses. No held-out validation.")
    coverage = _coverage(holds)
    if coverage and coverage["least_axis_rms_chord"] < .03:
        warnings.append("Limited multi-axis rotation. Base error and tool offset may be confounded.")
    split = [""]*size
    for i, hold in enumerate(holds):
        sel = slice(hold["start_index"], hold["end_index"]+1)
        hold["split"] = "fit" if i < nfit else "validation"
        split[sel] = [hold["split"]]*hold["count"]
        hold["ball_in_marker_m"] = marker_local[sel].mean(axis=0).tolist()
    # Equal weight per pose, no target labels, no hold-out samples and no refit of X or Y.
    offset = np.mean([h["ball_in_marker_m"] for h in holds[:nfit]], axis=0) if nfit else None
    robot_delta = np.zeros((size, 3))
    marker_delta = np.zeros((size, 3))
    series = []
    for i, row in enumerate(rows):
        sample = dict(t_s=row["t_s"], phase=phases[i], split=split[i], epoch=row.get("epoch"),
                      reason=row.get("reason", ""), ball_ots_m=None, predicted_ots_m=None,
                      marker_error_mm=None, robot_error_mm=None)
        if row["valid"]:
            point = _ball(row)
            sample["ball_ots_m"] = point.tolist()
            if offset is not None:
                pred = transforms[i].point(offset)
                robot_delta[i] = pred-point
                marker_delta[i] = marker_local[i]-offset
                sample.update(predicted_ots_m=list(pred), marker_error_mm=math.hypot(*marker_delta[i])*1000.,
                              robot_error_mm=math.hypot(*robot_delta[i])*1000.)
        series.append(sample)
    for hold in holds:
        sel = slice(hold["start_index"], hold["end_index"]+1)
        rd = robot_delta[sel].mean(axis=0)
        md = marker_delta[sel].mean(axis=0)
        hold.update(predicted_ots_m=(hold["ball_ots_m"]+rd).tolist(),
                    predicted_minus_measured_mm=(1000*rd).tolist(),
                    marker_error_mm=math.hypot(*md)*1000., robot_error_mm=math.hypot(*rd)*1000.,
                    marker_window_scatter=_stats(marker_local[sel]-marker_local[sel].mean(axis=0)))
    valid = [i for i, r in enumerate(rows) if r["valid"]]
    active = [i for i, p in enumerate(phases) if p == "motion"]
    spread = _stats(marker_local[valid]-marker_local[valid].mean(axis=0)) if valid else _stats([])
    def group(selected):
        return _stats([np.asarray(h["predicted_minus_measured_mm"])*.001 for h in selected])

    validation = group(holds[nfit:])
    report = dict(status="diagnostic_only" if n >= MIN_HOLDS else "insufficient_static_poses",
                  static_count=n, fit_count=nfit, validation_count=n-nfit, holds=holds,
                  validation=validation, fit=group(holds[:nfit]), warnings=warnings, coverage=coverage,
                  counts=dict(Counter(phases)), marker_local_scatter=spread,
                  ball_in_marker_m=offset.tolist() if nfit else None,
                  ball_in_flange_m=list(Y.point(offset)) if nfit else None,
                  marker_validation=_stats([np.array(h["ball_in_marker_m"])-offset for h in holds[nfit:]]),
                  motion=_stats(robot_delta[active]) if nfit else _stats([]),
                  motion_lag=_motion_lag(rows, phases, predicted_marker),
                  invalid_reasons=dict(Counter(r.get("reason") or "unknown" for r in rows if not r["valid"])),
                  protocol=dict(window_s=WINDOW_S, min_pairs=MIN_PAIRS, max_gap_s=MAX_GAP_S,
                                independent_pose_min_mm=30, independent_pose_min_deg=8,
                                robot_residual="predicted minus measured, OTS xyz",
                                marker_residual="measured minus fit offset, EE xyz",
                                split="chronological floor(2*N/3) if N>=6; first stable window per distinct hold"),
                  diagnostic_only=True, automatic_motion_authorized=False, applied=False)
    return report, series
