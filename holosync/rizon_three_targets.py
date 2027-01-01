"""Passive, stationary top-ball localization for three cubes on a surveyed plane.

NatNet and returned locations are in native OTS metres. A/B/C are temporary
labels for this lock. No marker IDs, yaw, grip state or robot commands are inferred.
"""
from collections import deque
import math
import time

import numpy as np
from .rizon_model import check_model


def _points(row):
    if not row or not row.get("pose"):
        return np.empty((0, 3))
    points = np.asarray(row["balls"], dtype=float)
    if not points.size:
        return np.empty((0, 3))
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Invalid passive marker coordinates")
    return points


def _unique_indices(observed, expected, gate_m):
    # A point inside two gates is ambiguous even when one is closer.
    inside = np.linalg.norm(expected[:, None] - observed[None, :], axis=2) <= gate_m
    return [int(np.argmax(mask)) if mask.sum() == 1 and inside[:, mask].sum() == 1 else None
            for mask in inside]


def match_targets(row, targets, *, gate_mm=5.):
    """Return {id: observed ball XYZ in m or None} at the original table locations.

    Accepts a fresh NatNet row, None, or a recorded row. Callers check freshness
    for live use. Missing/ambiguous points are never filled from a prior frame.
    A lifted ball leaving its gate does not prove that a grasp succeeded.
    """
    ids = [target["id"] for target in targets]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Expected unique target IDs")
    expected = np.asarray([target["ball_ots_m"] for target in targets], dtype=float)
    if (not math.isfinite(gate_mm) or gate_mm <= 0 or expected.shape != (len(ids), 3)
            or not np.isfinite(expected).all()):
        raise ValueError("Invalid target coordinates or association gate")
    observed = _points(row)
    indices = _unique_indices(observed, expected, gate_mm / 1000.)
    return {name: None if i is None else observed[i].tolist() for name, i in zip(ids, indices)}


class TargetConflict(ValueError):
    """A passive point contradicts the lock, as opposed to an empty neighbourhood."""


def optional_top_ball(row, letter, expected_mm, side_mm, gate_mm):
    """Use only current observations near the selected cube. Never update the locked goal."""
    points = _points(row) * 1000.
    distances = np.linalg.norm(points - expected_mm, axis=1)
    # Unlabelled points have no persistent ID. A nearby point outside the
    # acceptance gate is conflicting evidence, not proof of occlusion.
    nearby = np.flatnonzero(distances <= side_mm)
    if not len(nearby):
        return None
    if len(nearby) != 1:
        raise TargetConflict(f"{letter} top ball ambiguous: {len(nearby)} points within {side_mm:g} mm")
    i = nearby[0]
    if distances[i] > gate_mm:
        raise TargetConflict(f"{letter} top ball offset {distances[i]:.3f} mm exceeds {gate_mm:g} mm")
    return points[i]


class TargetLock:
    """Accumulate consecutive rows via add(row). Use read_target() for table.

    The reference comes from load_chain()[0]. Marker height is the distance
    from the top surface to the reflective ball's center in mm. When unknown,
    retain candidates 0–20 mm above the top. Height is only a selection gate.
    """

    def __init__(self, ref, table, *, marker_height_mm=None, tolerance_mm=2.):
        self.ref = ref
        self.normal = np.asarray(table["normal_ots"], dtype=float)
        self.origin = np.asarray(table["points_ots_mm"][0], dtype=float)
        self.side = float(table["side_mm"])
        if (self.normal.shape != (3,) or self.origin.shape != (3,)
                or not np.isfinite(self.origin).all()
                or not math.isclose(np.linalg.norm(self.normal), 1., abs_tol=1.e-6)
                or not math.isfinite(self.side) or self.side <= 0
                or not math.isclose(self.side, ref["cube_side_mm"], abs_tol=1.e-6)):
            raise ValueError("Invalid table plane or cube side inconsistent with grasp reference")
        if not math.isfinite(tolerance_mm) or tolerance_mm <= 0:
            raise ValueError("Expected positive marker-height tolerance")
        if marker_height_mm is None:
            self.bounds = (0., 20.)
        elif math.isfinite(marker_height_mm) and marker_height_mm >= 0:
            self.bounds = (marker_height_mm - tolerance_mm, marker_height_mm + tolerance_mm)
        else:
            raise ValueError("Expected nonnegative ball center height above the cube")
        self.window = deque(maxlen=1024)
        self.previous = None
        self.status = "no_frame"

    def reset(self, reason):
        self.window.clear()
        self.status = reason

    def _table_candidates(self, row):
        return self.table_candidates_mm(_points(row) * 1000.)

    def table_candidates_mm(self, points):
        heights = (points - self.origin) @ self.normal - self.side
        mask = (heights >= self.bounds[0]) & (heights <= self.bounds[1])
        return points[mask], heights[mask], len(points)

    def released_heights(self, row, targets):
        """Unordered table evidence only. Never associate a released ball by XY."""
        _, heights, _ = self._table_candidates(row)
        if len(heights) != 3:
            raise TargetConflict(f"expected 3 table-height balls, saw {len(heights)}")
        heights = np.sort(heights)
        reference = np.sort([target["marker_height_mm"] for target in targets])
        if not np.all(np.abs(heights-reference) <= 2.5):
            raise TargetConflict("top ball heights inconsistent with three cubes on the table")
        return heights

    def add(self, row, *, remaining=None):
        """Consume one row and return A/B/C dictionaries only on a stable lock."""
        if not row:
            return self.reset("no_frame")
        check_model(self.ref, row)
        t = row["host_receive_perf_s"]
        if not math.isfinite(t):
            raise ValueError("Invalid Motive receipt timestamp")
        if self.previous is not None:
            old = self.previous
            if (row["tracking_epoch"] != old["tracking_epoch"] or row["frame"] <= old["frame"]
                    or not 0 < t - old["host_receive_perf_s"] <= .05):
                self.reset("tracking_gap")
        self.previous = row
        if not row.get("pose"):
            return self.reset("ee_untracked")
        balls, _, total = self._table_candidates(row)
        return self.accumulate(t, balls, total, remaining=remaining)

    def accumulate(self, t, balls, total, *, remaining=None):
        """Fit a stationary lock from time-checked, table-gated OTS points in mm."""
        if len(balls) != 3:
            return self.reset(f"expected 3 top balls, saw {len(balls)} in height gate "
                              f"({total} total)")
        if self.window:
            indices = _unique_indices(balls, self.window[0][1], 5.)
            if None in indices:
                return self.reset("target moved or association ambiguous")
            balls = balls[indices]
        self.window.append((t, balls))
        # Host heartbeats can sample a 120 Hz stream at 20–30 Hz. Keep at
        # least 15 actual samples even when that takes longer than 0.5 s.
        while len(self.window) > 15 and t - self.window[1][0] >= .50:
            self.window.popleft()
        if len(self.window) < 15 or t - self.window[0][0] < .50:
            self.status = f"collecting {len(self.window)} frames"
            return None
        samples = np.array([v for _, v in self.window])
        mean = samples.mean(axis=0)
        deviations = np.linalg.norm(samples - mean, axis=2)
        rms = np.sqrt(np.mean(deviations**2, axis=0))
        if rms.max() > 1.5 or deviations.max() > 4.:
            self.status = "unstable top balls"
            return None
        above_table = (mean - self.origin) @ self.normal
        centers = mean - (above_table[:, None] - self.side / 2.) * self.normal
        if min(np.linalg.norm(centers[i] - centers[j]) for i, j in ((0, 1), (0, 2), (1, 2))) < self.side:
            self.status = "projected cube centers closer than one cube side"
            return None
        if remaining:
            # On re-lock only unprocessed slots have a positional identity.
            # Completed slots are anonymous obstacles, even if they cross a
            # sorting boundary or have equal projections on the original axis.
            expected = np.asarray([t["ball_ots_m"] for t in remaining])*1000.
            indices = _unique_indices(mean,expected,2.5)
            for t,i in zip(remaining,indices):
                if i is None:
                    raise ValueError(f"Unprocessed target {t['id']} moved since first lock or is ambiguous")
            order = [i for i in range(3) if i not in indices] + indices
            order_axis = None
        else:
            # Only the initial lock assigns A/B/C by the best-separated axis.
            axis = max((0, 2), key=lambda j: np.min(np.diff(np.sort(centers[:, j]))))
            order = np.argsort(centers[:, axis])
            if np.min(np.diff(centers[order, axis])) < 10.:
                return self.reset("ambiguous A/B/C ordering; stagger cubes along X or Z")
            order_axis = "XYZ"[axis]
        self.status = "locked"
        return [dict(id=letter, order_axis=order_axis, center_ots_m=(centers[i] / 1000.).tolist(),
                     ball_ots_m=(mean[i] / 1000.).tolist(),
                     marker_height_mm=float(above_table[i] - self.side),
                     rms_mm=float(rms[i]), max_mm=float(deviations[:, i].max()),
                     frames=len(samples))
                for letter, i in zip("ABC", order)]


def lock_targets(source, ref, table, emit=print, *, marker_height_mm=None,
                 tolerance_mm=2., timeout=15.):
    """Wait for a new stable snapshot. The caller owns the RizonBallNatNet context."""
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Expected positive acquisition timeout")
    lock = TargetLock(ref, table, marker_height_mm=marker_height_mm, tolerance_mm=tolerance_mm)
    start, notice = time.perf_counter(), -math.inf
    while time.perf_counter() - start < timeout:
        result = None
        for row in source.drain():
            if not 0 <= time.perf_counter() - row["host_receive_perf_s"] <= .10:
                lock.reset("stale")
                result = None
                continue
            result = lock.add(row)
        now = time.perf_counter()
        if result and 0 <= now - lock.previous["host_receive_perf_s"] <= .10:
            emit(f"TARGETS LOCKED: A/B/C, {result[0]['frames']} frames, increasing OTS {result[0]['order_axis']}")
            return result
        if now - notice >= 2.:
            emit(f"Three targets: {lock.status} | {source.diagnostic()}")
            notice = now
        time.sleep(.01)
    raise ValueError(f"No unique stable three-cube lock ({lock.status}). "
                     "Check EE tracking, table plane, height gate and loose markers.")
