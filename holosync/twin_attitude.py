"""Stack9 tool orientation along a planned Cartesian transfer."""
import math

import numpy as np
from scipy.spatial.transform import Rotation


class ReturnAttitude:
    """Use the NRT lock through withdrawal, then SLERP back to taught Home.

    Without a command lock (offline plans and pre-NRT previews), the existing
    nominal orientation is the only available prediction. A feedback sample
    alone does not describe the command lock.
    """
    def __init__(self, case):
        self.home = Rotation.from_quat(case["tcp_xyzw"])
        self.locked = self.home
        self.turn = np.zeros(3)
        if "locked_tcp_xyzw" not in case:
            return
        from .home_recovery_geometry import STATION_ABOVE_M, LEGACY_ABOVE_M
        raw = np.asarray(case["locked_tcp_xyzw"])
        if (raw.shape != (4,) or raw.dtype.kind not in "fiu" or not np.isfinite(raw).all()
                or any(isinstance(x, (bool, np.bool_)) for x in case["locked_tcp_xyzw"])
                or abs(np.linalg.norm(raw)-1.) > 1.e-6):
            raise ValueError("Invalid Stack9 TCP orientation lock")
        self.locked = Rotation.from_quat(raw)
        self.turn = (self.home * self.locked.inv()).as_rotvec()
        if np.linalg.norm(self.turn) > math.radians(.25):
            raise ValueError("Stack9 TCP lock exceeds Home orientation tolerance")
        path = case["path"]
        start, finish = path["actions"][-2:]
        recorded = tuple(path["home"]["position"])
        if (start["name"] != "withdraw" or finish["name"] != "return_overhead"
                or recorded not in (STATION_ABOVE_M,LEGACY_ABOVE_M)
                or tuple(finish["position_base_m"]) != recorded):
            raise ValueError("Expected direct Stack9 return to observation Home")
        self.start = np.asarray(start["position_base_m"], dtype=float)
        axis = np.asarray(recorded) - self.start
        if self.start.shape != (3,) or not np.isfinite(axis).all() or axis @ axis <= 1.e-18:
            raise ValueError("Invalid Stack9 return displacement")
        self.projection = axis / (axis @ axis)

    def at(self, phase, xyz):
        if phase != "return_overhead" or not self.turn.any():
            return self.locked
        # Spatial progress stays continuous across the guest's two half-legs
        # and across additional IK refinement samples.
        fraction = np.clip((xyz-self.start) @ self.projection, 0., 1.)
        return Rotation.from_rotvec(fraction[..., None]*self.turn) * self.locked

    def along(self, phases, tcp):
        if not self.turn.any():
            return self.locked
        returning = np.asarray(phases) == "return_overhead"
        quats = np.tile(self.locked.as_quat(), (len(tcp),1))
        quats[returning] = self.at("return_overhead", tcp[returning]).as_quat()
        return Rotation.from_quat(quats)
