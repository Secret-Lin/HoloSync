"""Presentation only. The controller never consumes a clip or an AR transform."""
import base64
from collections import deque
import math
import struct
import time

import numpy as np

from .stack9_twin import CLEAR, PHASES


# One binary record per keyframe. OTS coordinates in mm, in protocol order.
FRAME = struct.Struct("<BBB42h")
KEYS = ("object_id", "color", "site", "layer")


def _pack(clip):
    frames = clip["frames"]
    if clip["frame"] != "ots_world" or len(frames) > 32:
        raise ValueError("Invalid frame or clip length")
    buf = bytearray()
    for frame in frames:
        pts = np.asarray(frame["points"], dtype=float)
        progress = frame["progress"]
        if pts.shape != (14, 3) or not np.isfinite(pts).all() or not 0 <= progress <= 1:
            raise ValueError("Invalid arm sample")
        buf.extend(FRAME.pack(PHASES.index(frame["phase"]), int(bool(frame["closed"])),
                              round(progress*255), *np.rint(pts.ravel()*1000).astype(int)))
    return base64.b64encode(buf).decode("ascii")


class TwinOverlay:
    """The motion callback only replaces a reference. Encoding happens on the Quest thread."""
    def __init__(self):
        self.running = self.preflight = self.hold = None
        self.demo_requested = False
        self.demo_clip = None
        self._cached = self._sent = None
        self._counter = 0

    def invalidate(self):
        self._sent = None

    def _choose(self, op, phase, step):
        if phase == "CHECK" and op.mode == "CHECK":
            return self.preflight, -1
        if phase == "TAKEOVER":
            return self.hold, -1
        running, display = self.running, op.display_step
        if phase != "RUNNING" or not running or not display:
            return None, -1
        path, move, action = display
        bound, clip = running
        if (path is not bound or not step or clip.get("status") != CLEAR or
                any(clip.get(k) != move.get(k) or step.get(k) != move.get(k) for k in KEYS)):
            return None, -1
        return clip, PHASES.index(action) if action in PHASES else 0

    def message(self, op, phase, step, world, transform):
        clip, action = self._choose(op, phase, step)
        if not clip or not world:
            self.invalidate()
            return None
        if self._cached is not clip:
            data = _pack(clip)
            self._counter += 1
            self._data, self._cached = data, clip
            op.write("twin_preview", clip_id=self._counter, frames=len(clip["frames"]),
                     status=clip["status"], site=clip["site"], layer=clip["layer"],
                     hit_kind=clip.get("hit_kind"), hit_m=clip.get("hit_m"),
                     base64_bytes=len(data), motion_authorized=False)
        token = (self._counter, world, phase)
        msg = dict(id=self._counter, action=action, status=clip["status"],
                   local_from_ots=np.linalg.inv(transform)[:3].round(6).ravel().tolist(),
                   hit=clip.get("hit_m"), kind=clip.get("hit_kind","none"),
                   stop=clip.get("hit_frame",-1))
        if phase=="CHECK" and "demo_obstacle_m" in clip:
            msg["demo_cube"] = clip["demo_obstacle_m"]
        if self._sent != token:
            msg["data"] = self._data
            self._sent = token
        return msg


class Changes:
    """Short-lived observation notices. Do not change a command, prompt or action ticket."""
    def __init__(self):
        self.recent = deque(maxlen=4)

    def add(self, event):
        if event["kind"]=="source_set_moved":
            # Changes in a set of loose cubes cannot establish individual identities.
            count = event["count"]
            if type(count) is int and count>0:
                self.recent.append((time.monotonic(),f"{count} loose {event['color'].upper()} positions updated | replan"))
            return
        a, b = event["before_mm"], event["after_mm"]
        color = event["color"].upper()
        shift = math.dist(a,b)
        if not math.isfinite(shift):
            return
        if event["kind"] == "source_moved":
            label = f"{color} moved {shift:.0f} mm"
        elif event["kind"] == "stack_disturbed":
            label = f"{event['site']} L{event['layer']} {color} removed | replan"
        else:
            return
        self.recent.append((time.monotonic(),label))

    def message(self):
        now = time.monotonic()
        lines = list(dict.fromkeys(label for stamp,label in tuple(self.recent) if 0 <= now-stamp < 14.))
        return "   /   ".join(lines[-2:])
