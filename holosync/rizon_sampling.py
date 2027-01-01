"""Pair only overlapping, static windows. No wall-clock equivalence is assumed."""
from collections import deque
import math

import numpy as np


WINDOW = 2.0
MAX_GAP = .23
MIN_PAIRS = 20
MAX_AGE = .10
FIELDS = ("base_from_flange", "ots_from_marker")


def parse_flange(line):
    if line == "FD INVALID_FLANGE":
        return None
    fields = line.split()
    if len(fields) != 11 or fields[:2] != ["FD", "FLANGE"]:
        raise ValueError("Malformed calibration telemetry")
    seq, stamp = map(int, fields[2:4])
    values = list(map(float, fields[4:]))
    if not all(map(math.isfinite, values)) or seq < 1 or stamp <= 0:
        return None
    if not .999 <= math.hypot(*values[3:]) <= 1.001 or not 1e-6 < math.hypot(*values[:3]) < 3:
        return None
    return seq, stamp, dict(position=values[:3], rotation=values[3:])


def _angle(a, b):
    dot = abs(np.dot(a, b)) / (math.hypot(*a) * math.hypot(*b))
    return math.degrees(2*math.acos(min(1., dot)))


def summarize(poses):
    xyz = np.array([p["position"] for p in poses], dtype=float)
    q = np.array([p["rotation"] for p in poses], dtype=float)
    lengths = np.linalg.norm(q, axis=1)
    if (not np.isfinite(xyz).all() or not np.isfinite(q).all()
            or np.max(np.abs(lengths - 1)) > .001):
        raise ValueError("Nonfinite or unnormalised pose")
    q /= lengths[:, None]
    avg = np.linalg.eigh(q.T @ q)[1][:, -1]
    if avg[3] < 0:
        avg *= -1
    center = xyz.mean(axis=0)
    mm = 1000*np.linalg.norm(xyz - center, axis=1)
    deg = np.degrees(2*np.arccos(np.clip(np.abs(q @ avg), 0., 1.)))
    k = max(1, len(q)//4)
    drift_mm = 1000*np.linalg.norm(xyz[-k:].mean(axis=0)-xyz[:k].mean(axis=0))
    aligned = q * np.sign(q @ avg)[:, None]
    drift_deg = _angle(aligned[:k].mean(axis=0), aligned[-k:].mean(axis=0)) if np.max(deg) < 5 else 180.
    stats = dict(rms_mm=float(np.sqrt(np.mean(mm**2))), max_mm=float(mm.max()),
                 rms_deg=float(np.sqrt(np.mean(deg**2))), max_deg=float(deg.max()),
                 drift_mm=float(drift_mm), drift_deg=float(drift_deg))
    return dict(position=center.tolist(), rotation=avg.tolist()), stats


def stable(stats):
    return (stats["rms_mm"] <= 1 and stats["max_mm"] <= 2.5 and stats["drift_mm"] <= 1.2
            and stats["rms_deg"] <= .30 and stats["max_deg"] <= .75 and stats["drift_deg"] <= .40)


class StaticPairs:
    """Keep a rolling window until both sensors agree that the tool is stationary."""
    def __init__(self, previous):
        self.rows = deque()
        self.samples = previous
        self.status = "Waiting for stationary pose"
        self.last = None

    def reset(self, reason):
        self.rows.clear()
        self.last = None
        self.status = reason

    def add(self, pair):
        t = pair["host_s"]
        if not 0 <= t-pair["ots_s"] <= MAX_AGE or not 0 <= pair["reply_s"] <= .20:
            self.reset("Stale OTS or delayed VM telemetry")
            return
        if self.last:
            prev = self.last
            if (pair.get("tracking_epoch") != prev.get("tracking_epoch")
                    or not 0 < t-prev["host_s"] <= MAX_GAP
                    or not 0 < pair["ots_s"]-prev["ots_s"] <= MAX_GAP
                    or not 0 < (pair["guest_ns"]-prev["guest_ns"])*1e-9 <= MAX_GAP
                    or pair["seq"] != prev["seq"]+1 or pair["frame"] <= prev["frame"]):
                self.reset("Gap or repeated frame; restarting window")
        self.last = pair
        self.rows.append(pair)
        while len(self.rows) > 1 and t-self.rows[1]["host_s"] >= WINDOW:
            self.rows.popleft()
        first = self.rows[0]
        span = min(t-first["host_s"], pair["ots_s"]-first["ots_s"],
                   (pair["guest_ns"]-first["guest_ns"])*1e-9)
        if len(self.rows) < MIN_PAIRS or span < WINDOW-.10:
            return
        candidate = {"window": {"count": len(self.rows), "duration_s": span,
                                "segment": pair["segment"], "first_seq": first["seq"],
                                "last_seq": pair["seq"], "first_frame": first["frame"],
                                "last_frame": pair["frame"]}}
        for name in FIELDS:
            candidate[name], stats = summarize([row[name] for row in self.rows])
            if not stable(stats):
                self.status = f"Moving / unstable {name} ({stats['rms_mm']:.1f} mm, {stats['rms_deg']:.2f} deg RMS)"
                return
            candidate["window"][name] = stats
        p = candidate["base_from_flange"]
        for old in self.samples:
            other = old["base_from_flange"]
            if (math.dist(p["position"], other["position"]) < .030 and
                    _angle(p["rotation"], other["rotation"]) < 8):
                self.status = f"Too close to {old['id']}; change pose (>=30 mm or >=8 deg)"
                return
            mark, prior = candidate["ots_from_marker"], old["ots_from_marker"]
            if (math.dist(mark["position"], prior["position"]) < .003 and
                    _angle(mark["rotation"], prior["rotation"]) < 1):
                self.status = "Marker did not change with flange; check the selected rigid body"
                return
        i = len(self.samples)
        if i >= 20:
            raise ValueError("Session already complete")
        split, index = ("fit", i+1) if i < 15 else ("validation", i-14)
        candidate.update(split=split, id=f"{split}-{index:02d}")
        self.samples.append(candidate)
        self.reset("Pose saved. Change position and orientation")
        return candidate
