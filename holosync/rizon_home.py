"""Bounded empty-tool return to a fixed base-frame TCP. No device access."""
import math

import numpy as np
from scipy.spatial.transform import Rotation

from .spatial import rotate


# Euclidean distance from the robot base origin to the configured TCP.
PICK_BASE_RADIUS_MM = 1000.


def check_entry(grip, normal, targets, height, *, open_tip_floor_mm=None):
    """The empty first Home can depart vertically before the three-cube lock."""
    if targets is None:
        if (open_tip_floor_mm is None or not math.isfinite(open_tip_floor_mm)
                or open_tip_floor_mm < 0. or not math.isfinite(height) or height > 125.):
            raise ValueError("Home entry requires a valid open-tool estimate at or above the table "
                             "and TCP no more than 125 mm above the nominal cube centre plane")
        return
    if not 30. <= height <= 125.:
        raise ValueError("Home entry needs 30..125 mm above cube center. Restage manually.")
    if height < 68.:
        offsets = np.asarray([item["center_ots_m"] for item in targets])*1000. - grip
        planar = offsets-np.outer(offsets @ normal,normal)
        if np.min(np.linalg.norm(planar,axis=1)) > 10.:
            raise ValueError("Low Home entry outside the 10 mm withdrawal corridor. Restage manually.")


def home_geometry(home, tcp, base, normal, height, *, returning_from_pick=False):
    """Linear differences are in mm. Initial and post-pick returns share the same radius."""
    delta = (np.asarray(home.position) - tcp.position)*1000.
    up = np.asarray(rotate(base.inverse().rotation,normal))
    rise = float(delta @ up)
    horizontal = delta-rise*up
    rotation = Rotation.from_quat(home.rotation)*Rotation.from_quat(tcp.rotation).inv()
    rotvec = np.degrees(rotation.as_rotvec())
    home_height = height + rise
    angle = float(np.linalg.norm(rotvec))
    if not 75. <= home_height <= 115.:
        raise ValueError(f"Home height invalid: {home_height:.2f} mm above cube center")
    if not 0. <= angle <= 5.:
        raise ValueError(f"Home orientation difference {angle:.2f} deg exceeds 5 deg. Restage manually.")
    if not np.linalg.norm(horizontal) <= 410.:
        raise ValueError("Home horizontal travel exceeds 410 mm")
    overhead = np.asarray(tcp.position) + max(0.,rise)*up/1000.
    if any(not math.hypot(*p) <= PICK_BASE_RADIUS_MM / 1000. for p in (tcp.position,overhead,home.position)):
        raise ValueError(f"Home transit outside {PICK_BASE_RADIUS_MM:g} mm reach envelope")
    return dict(distance_mm=float(np.linalg.norm(delta)), rise_mm=rise,
                horizontal_mm=float(np.linalg.norm(horizontal)), angle_deg=angle,
                height_mm=home_height, delta_mm=delta, up=up, rotvec_deg=rotvec)


class HomeRoute:
    """One confirmed path. No restart, retreat, or motion on exceptions."""
    def __init__(self, *, initial_withdrawal=False, smooth=False):
        self.initial_withdrawal = initial_withdrawal
        self.smooth = smooth
        self.stage = None
        self.start_mm = None
        self.previous = None
        self.moves = 0

    def check(self, tcp, geometry, height):
        if self.stage == "lift":
            offset = 1000.*np.asarray(tcp.position)-self.start_mm
            up = geometry["up"]
            if np.linalg.norm(offset-up*(offset @ up)) > 2.5:
                raise ValueError("Home vertical corridor drift exceeds 2.5 mm")
        if self.stage in ("move","turn","done") and height < 68.:
            raise ValueError("Home horizontal motion or rotation below travel height")
        if self.stage == "turn" and geometry["distance_mm"] > 2.5:
            raise ValueError("Home TCP drift during rotation")

    def next(self, tcp, g, height):
        if self.stage is None:
            self.start_mm = np.asarray(tcp.position)*1000.
            self.stage = "lift"
            return "HOME_BEGIN", None
        self.check(tcp,g,height)
        if self.stage == "lift" and g["rise_mm"] <= 1.5:
            self.stage = "move"
        if self.stage == "move" and g["distance_mm"] <= 2.:
            self.stage = "turn"
        self.check(tcp,g,height)
        if self.stage == "lift":
            remaining = g["rise_mm"]
            # The smooth guest slows the start of the vertical line. Keep
            # the withdrawal and the lateral move as separate commands.
            step = 120. if self.smooth else (3. if self.initial_withdrawal and height < 30. else 10.)
            delta = g["up"]*min(step,remaining)
            op = "HOME_LIFT"
        elif self.stage == "move":
            remaining = g["distance_mm"]
            # The saved Home may be lower than the arrival height. Bound
            # the full 3-D segment as well as home_geometry's planar travel.
            delta = g["delta_mm"]*min(1.,(420. if self.smooth else 10.)/remaining)
            op = "HOME_MOVE"
        elif self.stage == "turn":
            remaining = g["angle_deg"]
            if remaining <= .35:
                if g["distance_mm"] > 2.:
                    raise ValueError("Home TCP position not reached")
                self.stage = "done"
                return "HOME_DONE", None
            delta = g["rotvec_deg"]*min(1.,2.95/remaining)
            op = "HOME_TURN"
        else:
            raise ValueError("Home already finished")
        if self.previous is not None and self.previous[0] == op:
            if remaining > self.previous[1] - (.1 if op == "HOME_TURN" else .25):
                raise ValueError("No progress on Home return")
        self.previous = op,remaining
        self.moves += 1
        if self.moves > 64:
            raise ValueError("Home segment budget exceeded")
        return op + " " + " ".join(f"{x:.9f}" for x in delta), (None if op == "HOME_TURN" else delta)
