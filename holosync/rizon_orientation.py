"""Minimum tilt correction or calibrated square alignment. All quaternions xyzw."""
import math
import numpy as np
from scipy.spatial.transform import Rotation
from .rizon_home import PICK_BASE_RADIUS_MM


def _axis(v):
    v = np.asarray(v, dtype=float)
    if v.shape != (3,) or not np.isfinite(v).all() or abs(np.linalg.norm(v)-1.) > 1.e-5:
        raise ValueError("Invalid unit axis")
    return v / np.linalg.norm(v)


def angle_deg(r):
    return float(np.degrees(r.magnitude()))


class JawOrientationDrift(ValueError):
    """Capture the goal and the offending flange orientation in the same OTS frame."""

    def __init__(self, source, goal, measured, error_deg, limit_deg):
        axis = (goal.inv() * measured).apply([0., 0., 1.])
        tilt_deg = math.degrees(math.atan2(math.hypot(axis[0], axis[1]), axis[2]))
        self.sample = dict(source=source, goal_error_deg=error_deg, limit_deg=limit_deg,
                           excess_deg=error_deg-limit_deg, axis_tilt_deg=tilt_deg,
                           goal_ots_xyzw=goal.as_quat().tolist(),
                           flange_ots_xyzw=measured.as_quat().tolist())
        super().__init__(f"Jaw orientation drift: {source} goal error {error_deg:.5f} deg "
                         f"> {limit_deg:g} deg, axis tilt {tilt_deg:.5f} deg")


def orientations(normal, jaw_axis):
    """Map the actual closing axis to one of four square normals in the support plane."""
    down = -_axis(normal)
    closing = _axis(jaw_axis)
    if abs(closing[2]) > 1.e-6 or -down[1] < .99:
        raise ValueError("Check jaw calibration or the OTS Y-up table")
    local = np.column_stack((closing, np.cross([0,0,1], closing), [0,0,1]))
    x = np.array([1.,0,0]) - down[0]*down
    x /= np.linalg.norm(x)
    z = np.cross(down,x)
    return [Rotation.from_matrix(np.column_stack((a,np.cross(down,a),down)) @ local.T)
            for a in (x,z,-x,-z)]


def tilt_goal(current, down):
    """Shortest swing of flange +Z onto down. No twist about the tool axis."""
    down = _axis(down)
    z = current.apply([0., 0., 1.])
    cross = np.cross(z, down)
    dot = float(np.clip(z @ down, -1., 1.))
    if dot <= 0.:
        raise ValueError("Flange must already point toward the table")
    return Rotation.from_quat([*cross, 1.+dot]) * current


def turn_plan(flange_ots, base, normal, jaw_axis, offset_m, center_m, *, tilt_only=False):
    """Fix the branch once, before starting. Preview the whole grasp-center arc in OTS."""
    current = Rotation.from_quat(flange_ots.rotation)
    if tilt_only:
        if jaw_axis is not None or _axis(normal)[1] < .99:
            raise ValueError("Tilt only requires a Y-up table and no jaw axis")
        goal = tilt_goal(current, -np.asarray(normal))
    else:
        goal = min(orientations(normal,jaw_axis),key=lambda q:angle_deg(q*current.inv()))
    delta = (goal*current.inv()).as_rotvec()
    degrees = float(np.linalg.norm(np.degrees(delta)))
    tilt = math.degrees(math.acos(np.clip(-current.apply([0.,0.,1.])@normal,-1.,1.)))
    if degrees > 63. or tilt > 45.:
        raise ValueError(f"Rotation too large ({degrees:.1f} deg, tilt {tilt:.1f}). Restage safely")
    n = np.asarray(normal)
    center = np.asarray(center_m)
    curve = Rotation.from_rotvec(np.linspace(0.,1.,max(2,math.ceil(degrees)+1))[:,None]*delta) * current
    arc = curve.apply(offset_m) + flange_ots.position
    heights = (arc-center) @ n * 1000.
    end = arc[-1]
    transit_mm = 95. if heights[-1] > 100. else float(heights[-1])
    above = center + n*transit_mm/1000.
    staged = end + (transit_mm-heights[-1])*n/1000.
    lateral = float(np.linalg.norm(staged-above)*1000)
    if min(heights) < 68. or max(heights) > 430. or lateral > 410.:
        raise ValueError(f"Grip arc outside test range. Height {min(heights):.1f}..{max(heights):.1f} mm, "
                         f"overhead travel {lateral:.1f} mm")
    reach = max(math.hypot(*base.inverse().point(p))*1000 for p in [*arc,staged,above,center])
    if reach > PICK_BASE_RADIUS_MM:
        raise ValueError(f"Grip arc or travel exceeds {PICK_BASE_RADIUS_MM:g} mm test envelope ({reach:.1f} mm)")
    # The flange does not translate while turning. Check the offsets of the
    # intended subsequent translations separately from the grasp-center radius.
    translation = max(np.linalg.norm(p-end) for p in (staged,above,center))
    if translation > .55:
        raise ValueError("Planned translation exceeds local test envelope")
    return dict(goal_ots_xyzw=goal.as_quat().tolist(), angle_deg=degrees, tilt_deg=tilt,
                tilt_only=tilt_only, edge_axis=None if tilt_only else "ots_x",
                flange_ots_m=list(flange_ots.position),
                approach_ots_mm=(end*1000.).tolist(), transit_mm=transit_mm,
                sweep_min_height_mm=float(min(heights)), sweep_max_height_mm=float(max(heights)),
                max_grip_radius_mm=float(reach), lateral_mm=lateral)


class Orientation:
    """Supervise the turn in the base frame and independently compare optical feedback."""
    def __init__(self, plan, base):
        self.plan = plan
        self.goal = Rotation.from_quat(plan["goal_ots_xyzw"])
        self.tilt_only = plan.get("tilt_only",False)
        self.frame = Rotation.from_quat(base.rotation)
        self.total = 0.
        self.remaining = self.expected = self.origin = None
        self.locked_origin = None

    def lock_origin(self, flange_ots):
        """Install the guest's one post-switch pivot, in OTS, before any turn."""
        if self.locked_origin is not None or self.origin is None or self.total or self.expected is not None:
            raise ValueError("Unexpected rotation reference change")
        self.locked_origin = tuple(flange_ots.position)

    def drift_mm(self, robot):
        origin = self.locked_origin if self.locked_origin is not None else self.origin
        return 1000. * math.dist(robot.position,origin)

    def update(self, robot, measured, turning, pending):
        actual = Rotation.from_quat(robot.rotation)
        optical = Rotation.from_quat(measured.rotation) if measured is not None else None
        if optical is not None and angle_deg(actual*optical.inv()) > 4.5:
            raise ValueError("RDK and OTS disagree on orientation")
        if self.tilt_only and self.origin is None:
            # Preserve measured robot twist, including any optical yaw bias.
            # Freeze once so subsequent observations cannot move the goal.
            self.goal = tilt_goal(actual, self.goal.apply([0.,0.,1.]))
        delta = self.goal*actual.inv()
        self.remaining = self.frame.inv().apply(np.degrees(delta.as_rotvec()))
        robot_error = angle_deg(delta)
        optical_error = angle_deg(self.goal*optical.inv()) if optical is not None else None
        if turning:
            if ((measured is not None and math.dist(measured.position,self.plan["flange_ots_m"]) > .006) or
                    robot_error > 64. or robot_error > self.plan["angle_deg"]+5.):
                raise ValueError("Flange moved since the rotation preview")
            if self.origin is None:
                self.origin = robot.position
            drift = self.drift_mm(robot)
            if drift > 2.5:
                raise ValueError(f"Flange drift during turn: {drift:.3f} mm exceeds 2.5 mm")
            if self.expected is not None and not pending:
                if angle_deg(actual*self.expected.inv()) > .65:
                    raise ValueError("Turn increment was not reached")
                self.expected = None
        elif optical_error is not None and optical_error > 5.:
            raise JawOrientationDrift("optical", self.goal, optical, optical_error, 5.)
        self.current = actual
        return robot_error, optical_error

    def command(self):
        angle = np.linalg.norm(self.remaining)
        if angle <= .35:
            return None
        step = self.remaining*min(1.,2.95/angle)
        self.total += float(np.linalg.norm(step))
        if self.total > 64.5:
            raise ValueError("Rotation budget exceeded")
        self.expected = Rotation.from_rotvec(np.radians(self.frame.apply(step))) * self.current
        return "TURN " + " ".join(f"{v:.7f}" for v in step)
