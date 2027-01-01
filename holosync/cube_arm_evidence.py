"""Attribute crossed RGB bearings to an emitter and a separate supported cube.

No robot API or image masks. The kinematic model is corroboration for a
specific measured patch, never a reason to suppress all detections in a box.
"""
import math
import time

import cv2
import numpy as np

from .spatial import RigidTransform


class ArmSamples:
    """One nonblocking writer, one reader in the vision process. No frame reuse."""
    _N = 64
    _WIDTH = 9  # receipt on host monotonic clock, packet sequence, seven joints

    def __init__(self, ctx):
        self._lock = ctx.Lock()
        self._reference = ctx.RawArray('d', 7)
        self._rows = ctx.RawArray('d', self._N*self._WIDTH)
        self._cursor = 0

    def configure(self, base_from_ots, world):
        base_from_workcell = base_from_ots.compose(RigidTransform(**world["ots_from_workcell"]))
        with self._lock:
            self._reference[:] = (*base_from_workcell.position, *base_from_workcell.rotation)
            self._rows[:] = [0.] * len(self._rows)
            self._cursor = 0

    def push(self, sample):
        # The controller uses perf_counter and the camera uses monotonic. Do
        # not assume their epochs are identical (notably on Windows Python 3.12).
        try:
            now = time.monotonic()
            age = time.perf_counter() - sample["host_receive_perf_s"]
            q = sample["q_rad"]
            seq = sample["seq"]
            if (not 0 <= age <= .5 or type(seq) is not int or seq < 1 or len(q) != 7
                    or not all(math.isfinite(x) and not isinstance(x, bool) for x in q)):
                return False
        except (ValueError, TypeError, OverflowError, KeyError):
            return False
        if not self._lock.acquire(False):
            return False
        try:
            offset = self._cursor * self._WIDTH
            self._rows[offset:offset+self._WIDTH] = (now-age, seq, *q)
            self._cursor = (self._cursor + 1) % self._N
            return True
        finally:
            self._lock.release()

    def at(self, exposure, skew, *, latest=None):
        """Use a joint receipt close to both the emitter's RGB and depth exposures."""
        if latest is None:
            latest = exposure
        if not math.isfinite(exposure) or not math.isfinite(latest) or latest < exposure:
            return None
        if not self._lock.acquire(False):
            return None
        try:
            ref = tuple(self._reference)
            rows = np.frombuffer(self._rows).reshape(self._N, self._WIDTH).copy()
        finally:
            self._lock.release()
        if not any(ref[3:]):
            return None
        row = rows[np.argmin(abs(rows[:, 0] - (exposure+latest)/2))]
        worst = max(abs(row[0]-exposure), abs(row[0]-latest))
        if row[1] < 1 or not worst <= min(skew, .035):
            return None
        from .twin_arm import arm_capsules, joint_seed
        try:
            segments = arm_capsules(joint_seed(row[2:]))
        except ValueError:
            return None
        return dict(seq=int(row[1]), skew_ms=1000*worst,
                    base_from_workcell=RigidTransform(ref[:3],ref[3:]), segments=segments)


def emitter_patch(rgb, z_rgb, region, mask, rotation, side):
    """Evidence from a single frame. A thin luminous strip need not fit a cube."""
    if (region["color"] != "blue" or mask is None or region.get("depth")
            or region.get("depth_parts") or region.get("fragments")):
        return None
    x,y,w,h = region["box"]
    # The luminous core bleaches to cyan and may fall *outside* the HSV
    # component. Count only pixels in its own small bounding rectangle.
    luminous = cv2.inRange(rgb[y:y+h,x:x+w], (0,235,235), (210,255,255))
    count = cv2.countNonZero(luminous)
    if count < max(8, .08*w*h):
        return None
    z = z_rgb[y:y+h,x:x+w]
    v,u = np.nonzero((mask != 0) & (z > .01) & (z < 10.))
    if len(v) < 8 or np.ptp(v) < .4*h or np.ptp(u) < .4*w:
        return None
    cos = float(rotation[:,2] @ region["ray"])
    if not cos > 0:
        return None
    distance = z[v,u]/cos
    if np.ptp(distance) > 2*side:
        return None
    return dict(samples=len(v), bright_pixels=count, farthest_m=float(distance.max()),
                median_m=float(np.median(distance)))


def _link_geometry(pose, point):
    base_point = np.asarray(pose["base_from_workcell"].point(point))
    def gap(segment):
        _,a,b,radius = segment
        delta = b-a
        u = np.clip((base_point-a) @ delta / (delta @ delta), 0., 1.)
        return float(np.linalg.norm(base_point-a-u*delta) - radius)
    link = min(pose["segments"],key=gap)
    return dict(link=link[0], surface_gap_mm=1000*gap(link), seq=pose["seq"], skew_ms=pose["skew_ms"])


def crossed_emitter(j, confirmed, groups, regions, cameras, centers, side, depth_sensors, arm_pose):
    """Reject only the disputed association, retaining both original observations.

    Require the emitter to be measurably nearer than the intersection, and
    the other view's fitted cube to be further away AND already explained by
    a disjoint stereo match. No absolute height, location or object count.
    """
    pair = groups[j]
    if len(pair) != 2 or not confirmed or not depth_sensors:
        return None
    i,k = pair
    if regions[k].get("emitter_patch"):
        i,k = k,i
    patch = regions[i].get("emitter_patch")
    depth = regions[k].get("depth")
    if (not patch or not depth or cameras[i] not in depth_sensors or cameras[k] not in depth_sensors
            or regions[i]["color"] != "blue" or regions[i].get("depth")
            or any(regions[a].get("fragments") or regions[a].get("depth_part")
                   or regions[a].get("depth_parts") for a in pair)):
        return None
    near, far = regions[i], regions[k]
    near_ray,far_ray = np.asarray(near["ray"]),np.asarray(far["ray"])
    foreground = float((centers[j]-near["origin"]) @ near_ray - patch["farthest_m"])
    background = float((depth["position"]-centers[j]) @ far_ray)
    if not all(math.isfinite(gap) and gap > 2*side for gap in (foreground, background)):
        return None
    anchors = [a for a in confirmed
               if all(cameras[b] != cameras[k] for b in groups[a])
               and math.dist(centers[a],depth["position"]) <= side]
    if len(anchors) != 1:
        return None
    a, = anchors
    # One of the anchor's independently measured ranges must support it.
    support = [b for b in groups[a] if cameras[b] in depth_sensors and regions[b].get("depth")]
    if not support or any(not math.dist(centers[a],regions[b]["depth"]["position"]) <= side for b in support):
        return None
    point = near["origin"] + patch["median_m"]*near_ray
    model = _link_geometry(arm_pose, point) if arm_pose is not None else None
    if model and model["surface_gap_mm"] > side*1000:
        return None  # A fresh model disagrees. Keep it in the review.
    return dict(reason="crossed_emitter_and_cube", candidate_workcell_m=centers[j].tolist(),
                emitter_sensor=cameras[i], emitter_box=near["box"], emitter_workcell_m=point.tolist(),
                emitter_depth=patch, cube_sensor=cameras[k], cube_box=far["box"],
                cube_depth_workcell_m=depth["position"], anchor_workcell_m=centers[a].tolist(),
                anchor_sensors=[cameras[b] for b in groups[a]], near_gap_mm=1000*foreground,
                far_gap_mm=1000*background, arm=model)
