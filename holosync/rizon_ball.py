"""One independent passive ball, never a member of the end-effector model."""
from bisect import bisect_left
from collections import deque
import math
import time
import numpy as np

from .spatial import RigidTransform
from .rizon_model import check_model
from .rizon_sampling import parse_flange

# Distances are association gates, NOT accuracy/acceptance thresholds.
MIN_RADIUS = .007
MAX_RADIUS = .055
MAX_STEP = .010
MAX_FROM_SEED = .020
MAX_FRAME_GAP = .050
MAX_PAIR_SKEW = .020
MAX_READ_BRACKET = .040


def candidates(row, ref):
    if row is None:
        return [], "no_frame"
    check_model(ref, row)
    if not row.get("pose"):
        return [], "ee_untracked"
    inverse = RigidTransform(**row["pose"]).inverse()
    nearby = []
    for xyz in row["balls"]:
        if len(xyz) != 3 or not all(math.isfinite(x) for x in xyz):
            continue
        local = inverse.point(xyz)
        if MIN_RADIUS <= math.dist(local, ref["position_in_marker"]) <= MAX_RADIUS:
            nearby.append((xyz, local))
    reason = "" if len(nearby) == 1 else ("ambiguous" if nearby else "no_ball_in_gate")
    return nearby, reason


def preflight(source, ref, emit, timeout=15.):
    """Require a uniquely observed, stable ball in the EE frame before START."""
    start = time.perf_counter()
    last_log = -math.inf
    samples = deque()
    previous = None
    reason = "no_frame"
    while time.perf_counter()-start < timeout:
        rows = source.drain()
        for row in rows:
            near, reason = candidates(row, ref)
            t = row["host_receive_perf_s"]
            if previous is not None and (previous["tracking_epoch"] != row["tracking_epoch"]
                    or not 0 < t-previous["host_receive_perf_s"] <= MAX_FRAME_GAP
                    or row["frame"] <= previous["frame"]):
                samples.clear()
            previous = row
            if reason or not 0 <= time.perf_counter()-t <= .10:
                samples.clear()
                reason = reason or "stale"
                continue
            samples.append((t, near[0][1]))
            while len(samples)>1 and t-samples[1][0] >= .50:
                samples.popleft()
        now = time.perf_counter()
        if len(samples) >= 15 and now-samples[-1][0] <= .10 and samples[-1][0]-samples[0][0] >= .50:
            xyz = np.array([p for _, p in samples])
            avg = xyz.mean(axis=0)
            errors = np.linalg.norm(xyz-avg, axis=1)*1000
            if errors.max() <= 4. and np.sqrt(np.mean(errors**2)) <= 1.5:
                d = math.dist(ref["position_in_marker"], avg)*1000
                emit(f"BALL LOCKED: {previous['name']} ID={previous['rigid_body_id']} "
                     f"{len(samples)} frames, source={previous['ball_source']}, "
                     f"distance to configured TCP={d:.1f} mm, EE-local xyz_mm={np.round(avg*1000,2)}")
                return avg.tolist()
            reason = "unstable_ball"
        if now-last_log >= 2.:
            fields = f"{len(previous['balls'])} candidates in scene" if previous else ""
            emit(f"Ball check: {reason or 'collecting'} {fields} | {source.diagnostic()}")
            last_log = now
        time.sleep(.01)
    raise ValueError(f"No unique stable ball ({reason or 'tracking gap'}). Check marker visibility, "
                     "Rigid Bodies, Labeled and Unlabeled Markers. Keep other loose markers away.")


class Association:
    """Track an EE-relative neighbourhood. No point ID persistence or interpolation."""
    def __init__(self, ref, seed):
        self.ref, self.seed = ref, seed
        self.last = self.local = None
        self.epoch = self.good = 0

    def add(self, row):
        near, reason = candidates(row, self.ref)
        exposure = row.get("exposure_perf_s")
        reception = row["host_receive_perf_s"]
        exposure_ok = exposure is not None and 0 <= reception-exposure <= .2
        stamp = exposure if exposure_ok else reception
        clock = "exposure" if exposure_ok else "receipt"
        if exposure is not None and not exposure_ok:
            reason = "invalid_exposure"
        if self.last:
            prior = self.last
            if row["frame"] <= prior["frame"] or reception < prior["host_receive_perf_s"]:
                raise ValueError("Out-of-order OTS replay or restarted frame counter")
            if (row["tracking_epoch"] != prior["tracking_epoch"] or clock != prior["pair_clock"]
                    or not 0 < stamp-prior["pair_perf_s"] <= MAX_FRAME_GAP):
                self.good = 0
                self.epoch += 1
        if not reason:
            ball, local = near[0]
            if math.dist(local, self.seed) > MAX_FROM_SEED:
                reason = "outside_initial_lock"
            elif math.dist(local, self.local if self.local is not None else self.seed) > MAX_STEP:
                reason = "jump"
        if reason:
            if self.good:
                self.epoch += 1
            self.good = 0
        else:
            self.local = local
            self.good += 1
            if self.good < 4:
                reason = "reacquiring"
        out = dict(row, pair_perf_s=stamp, pair_clock=clock, ball_epoch=self.epoch,
                   ball_ots_m=None if reason else list(ball),
                   ball_marker_m=None if reason else list(local), reason=reason)
        self.last = out
        return out


def flange_sample(line, received, reply):
    packet = parse_flange(line)
    seq, ns, pose = packet or (None, None, None)
    width = None if reply is None else received-reply
    ok = width is not None and 0 <= width <= MAX_READ_BRACKET
    return dict(seq=seq, guest_ns=ns, base_from_flange=pose,
                reply_perf_s=reply, received_perf_s=received, bracket_s=width,
                read_perf_s=(received+reply)/2 if ok else received,
                reason=("invalid_flange" if not packet else "" if ok else "late_ssh"))


class Pairing:
    """Match a flange read to the nearest complete OTS frame, once, with no gap filling."""
    def __init__(self):
        self.first = self.last = self.frame = self.ball_epoch = None
        self.epoch = 0

    def add(self, robot, frames, times):
        t = robot["read_perf_s"]
        if self.first is None:
            self.first = t
        reason = robot["reason"]
        if self.last:
            prev = self.last
            if t <= prev["read_perf_s"]:
                raise ValueError("Non-increasing robot host times")
            if not reason and prev["seq"] is not None:
                gap = (robot["guest_ns"]-prev["guest_ns"])*1e-9
                if (robot["seq"] != prev["seq"]+1 or not 0 < gap <= .18
                        or t-prev["read_perf_s"] > .18):
                    reason = "robot_gap"
        self.last = robot
        j = bisect_left(times, t)
        nearest = min(frames[max(0,j-1):j+1], key=lambda f: abs(f["pair_perf_s"]-t), default=None)
        row = dict(t_s=t-self.first, seq=robot["seq"], bracket_s=robot["bracket_s"])
        if nearest is None:
            reason = reason or "no_ots"
        else:
            f = nearest
            skew = f["pair_perf_s"]-t
            row.update(frame=f["frame"], skew_s=skew, pair_clock=f["pair_clock"])
            if self.ball_epoch != f["ball_epoch"]:
                self.epoch += 1
                self.ball_epoch = f["ball_epoch"]
            if not reason:
                if abs(skew) > MAX_PAIR_SKEW:
                    reason = "ots_skew"
                elif self.frame is not None and f["frame"] <= self.frame:
                    reason = "reused_frame"
                elif f["reason"]:
                    reason = f["reason"]
                else:
                    row.update(base_from_flange=robot["base_from_flange"],
                               ots_from_marker=f["pose"], ball_ots_m=f["ball_ots_m"])
                    self.frame = f["frame"]
        if reason:
            self.epoch += 1
        row.update(valid=not reason, reason=reason, epoch=self.epoch)
        return row
