"""Local supervised trials. No network, trajectories or IO in this module."""
from copy import deepcopy
from dataclasses import dataclass
import math

import numpy as np

from .spatial import RigidTransform, rotate
from .rizon_three_targets import TargetConflict, TargetLock, match_targets, optional_top_ball
from .rizon_orientation import Orientation, turn_plan
from .rizon_model import check_model
from .rizon_home import PICK_BASE_RADIUS_MM, HomeRoute, check_entry, home_geometry
from .rizon_grasp_height import GraspHeight


class LateralLimit(ValueError):
    """Retain the rejected observation without making it eligible for an action."""
    def __init__(self, **sample):
        self.sample = sample
        super().__init__(f"Lateral error {sample['planar_mm']:.4f} mm exceeds "
                         f"{sample['limit_mm']:g} mm at height {sample['height_mm']:+.2f} mm. "
                         "No correction near table.")


@dataclass(frozen=True)
class Clearance:
    opening_mm: float
    tip_gap_mm: float
    palm_gap_mm: float

    def check(self, side):
        # Screening allowances, not guarantees or a model of the swept volume.
        if not all(math.isfinite(x) for x in (self.opening_mm, self.tip_gap_mm, self.palm_gap_mm)):
            raise ValueError("Use measured, finite clearances in mm")
        if not side + 14 <= self.opening_mm <= 200:
            raise ValueError("Need >=7 mm free opening PER SIDE with the jaws parallel to cube faces")
        if not 7 <= self.tip_gap_mm <= side - 10 or not 7 <= self.palm_gap_mm <= 200:
            raise ValueError("Need >=7 mm finger/table and palm/ball clearance, >=10 mm finger overlap")

    @property
    def spacing_mm(self):
        return max(100., self.opening_mm + 40.)


@dataclass(frozen=True)
class FourFingerOpening:
    """Two opposed pairs. No inference about finger length, palm or grip force."""
    opening_x_mm: float
    opening_y_mm: float

    @classmethod
    def from_station(cls, geometry, ref):
        if (not isinstance(geometry, dict) or geometry.get("kind") != "four_finger"
                or geometry.get("tool_id") != ref["tool_id"]
                or geometry.get("robot_serial") != ref["robot_serial"]):
            raise ValueError("Gripper geometry does not match the robot and tool")
        opening = cls(geometry.get("opening_x_mm"), geometry.get("opening_y_mm"))
        opening.check(ref["cube_side_mm"])
        return opening

    def check(self, side):
        # Any azimuth of a square fits within its diagonal. Screen both pairs.
        for axis, width in (("X",self.opening_x_mm),("Y",self.opening_y_mm)):
            if (type(width) not in (int,float) or not math.isfinite(width)
                    or not math.sqrt(2.)*side + 14. <= width <= 200.):
                raise ValueError(f"Invalid or insufficient four-finger opening {axis} in mm")

    @property
    def spacing_mm(self):
        return max(100., max(self.opening_x_mm,self.opening_y_mm) + 40.)


def nearest_spacing_mm(target, targets):
    return min(math.dist(target["center_ots_m"], other["center_ots_m"])*1000
               for other in targets if other["id"] != target["id"])


def vector_mm(p):
    return np.asarray(p, dtype=float) * 1000.


def projected(delta, normal):
    height = float(delta @ normal)
    return delta - normal * height, height


def tcp_offset(ref):
    if ref.get("kind") != "configured_tcp" or ref.get("position_units") != "m":
        raise ValueError("Three-pick requires the configured TCP, not a historical grasp measurement")
    return RigidTransform(ref["position_in_flange"], ref["rotation_in_flange"]).position


class Trial:
    """One local control session, with fresh optics at the working reference."""
    def __init__(self, ref, fit, table, targets, letter, clearance, *, turn=None, home=None,
                 grasp_height=None, marker_height_mm=None, jaw_axis=None, tilt_only=False, cycle=False,
                 smooth=False, station_leg=False):
        self.ref = ref
        self.base = RigidTransform(**fit["ots_from_robot"])
        self.mount = RigidTransform(**fit["flange_from_marker"])
        self.tcp_m = tcp_offset(ref)
        self.normal = np.asarray(table["normal_ots"], dtype=float)
        self.side = ref["cube_side_mm"]
        clearance.check(self.side)
        if not np.all(np.isfinite(self.normal)) or self.normal[1] < .99 or not math.isclose(
                np.linalg.norm(self.normal), 1., abs_tol=1.e-6):
            raise ValueError("Expected station01 native OTS Y-up table")
        if letter not in ("A","B","C"):
            raise ValueError("Require exactly one target")
        self.letter, self.clearance = letter, clearance
        self.targets = self.item = self.goal = self.ball = None
        self.four_finger = isinstance(clearance, FourFingerOpening)
        if (self.four_finger and not isinstance(grasp_height, GraspHeight)
                or not self.four_finger and grasp_height is not None):
            raise ValueError("Four-finger trials require a matching table-relative grasp height")
        self.grasp_height = grasp_height
        if type(cycle) is not bool or (cycle and (letter != "A" or targets is not None
                or not tilt_only or jaw_axis is not None or not self.four_finger or home is None
                or turn is not None)):
            raise ValueError("ABC cycle requires A first, tilt-only, four fingers and a fresh lock after Home")
        self.cycle = cycle
        if type(station_leg) is not bool or (station_leg and not cycle):
            raise ValueError("A station leg requires a supervised ABC cycle")
        self.station_leg = station_leg
        self._leg_index = 0
        if type(smooth) is not bool or (smooth and not cycle):
            raise ValueError("Smooth travel requires an ABC cycle")
        self.smooth = smooth
        self.cycle_results = []
        self._first_lock = None
        self.acquisition = self.lock_evidence = None
        self.jaw_axis, self.tilt_only = jaw_axis, tilt_only
        if targets is None:
            if not self.four_finger or home is None or turn is not None:
                raise ValueError("Deferred target lock requires a four-finger Home without a prior plan")
            self.acquisition = TargetLock(ref,table,marker_height_mm=marker_height_mm)
        else:
            self._bind(targets)
        self.phase = "START"
        self.initial_height = self.closed_height = self.closed_ball = None
        self.closed_epoch = None
        self.tcp_lift_mm = self.tcp_return_error_mm = None
        self.moves = 0
        self.last = None
        self.pending = None
        self.lift_verified = False
        self.lift_confirmed = False
        self.return_verified = False
        self.placed = False
        self.turn = turn
        self.control_anchor = None
        self.home = home
        self.tool = RigidTransform(self.tcp_m,ref["rotation_in_flange"])
        self.route = None
        self.home_results = []
        self.home_pivot = None

    def released_at_work(self):
        """One acknowledged return and fresh table evidence, never a physical grip sensor."""
        return (self.station_leg and self.phase == "COMPLETE" and self.pending is None
                and self.letter == "ABC"[self._leg_index] and self._return_ready()
                and [h["phase"] for h in self.home_results] == ["HOME", "CLEAR"]
                and len(self.cycle_results) == 1 and self.cycle_results[0]["letter"] == self.letter
                and self.cycle_results[0]["open_acknowledged"] is True
                and self._first_lock is not None and self.lock_evidence is not None)

    def continue_after(self, previous):
        """Carry only original target assignments across stopped, re-anchored sessions."""
        if (not self.station_leg or self.phase != "START" or self._leg_index != 0 or self.last
                or self.control_anchor or not previous.released_at_work() or previous.letter == "C"
                or previous.home != self.home or previous.ref != self.ref):
            raise ValueError("ABC continuation requires the preceding released leg at the working reference")
        self._leg_index = previous._leg_index + 1
        self.letter = "ABC"[self._leg_index]
        self._first_lock = deepcopy(previous._first_lock)

    def _bind(self, targets):
        if self.targets is not None or [t["id"] for t in targets] != list("ABC"):
            raise ValueError("Require a fresh three-cube lock, once only")
        item = next(t for t in targets if t["id"] == self.letter)
        if self.cycle:
            if any(nearest_spacing_mm(t,targets) < self.clearance.spacing_mm for t in targets):
                raise ValueError("ABC cycle requires sufficient separation for all three targets")
            if self._first_lock is None:
                self._first_lock = deepcopy(targets)
        elif nearest_spacing_mm(item,targets) < self.clearance.spacing_mm:
            raise ValueError("Separate targets more and verify the entire gripper envelope")
        self.goal = vector_mm(item["center_ots_m"])
        self.ball = vector_mm(item["ball_ots_m"])
        self.targets, self.item = targets, item

    def _next_target(self):
        """Called only by the acknowledgement at the end of A or B."""
        self.letter = "ABC"[len(self.cycle_results)]
        self.targets = self.item = self.goal = self.ball = None
        self.acquisition.reset("waiting for new targets after NEXT")
        self.lock_evidence = self.turn = self.last = None
        self.initial_height = self.closed_height = self.closed_ball = self.closed_epoch = None
        self.tcp_lift_mm = self.tcp_return_error_mm = None
        self.lift_verified = self.lift_confirmed = self.return_verified = self.placed = False
        self.moves = 0

    def cycle_clear_requires_ball(self):
        """Allow vertical withdrawal while occluded, then check before traversing."""
        return (self.cycle and self.phase == "CLEAR"
                and (self.last["home_geometry"]["rise_mm"] <= 1.5
                     or (self.route is not None and self.route.stage in ("move","turn","done"))))

    def _check_cycle_ball(self, phase):
        """Check table-height evidence without identifying a released cube."""
        s = self.last
        if (s["table_heights"] is None or s["target_issue"] or s["observation_issue"]
                or s["epoch"] is None or s["epoch"] != self.lock_evidence["tracking_epoch"]):
            raise ValueError(f"{self.letter} {phase} requires current table-height balls and EE observations")

    def _return_ready(self):
        if self.cycle:
            # These are RDK TCP displacements and an OPEN acknowledgement.
            # They never certify grasp success or physical gripper state.
            return self.placed and self.tcp_lift_mm is not None and self.tcp_return_error_mm is not None
        return self.placed and self.lift_confirmed

    def acquire(self, row, now, since):
        """Process at most one new Home sample per heartbeat. Never actuate here."""
        if (self.phase != "ACQUIRE" or self.pending or self.targets is not None
                or self.home_pivot is None or self.control_anchor is None or not self.last):
            raise ValueError("Target acquisition requires confirmed Home")
        lock = self.acquisition
        if now-since > 15.:
            raise ValueError(f"Post-Home target lock timed out ({lock.status}). No further IO")
        if (not row or self.last["optical_tcp"] is None or self.last["observation_issue"]
                or not since < row["host_receive_perf_s"] <= now
                or (row.get("exposure_perf_s") is not None and not since < row["exposure_perf_s"] <= now+.01)):
            lock.reset("waiting for fresh, consistent EE after Home")
            return False
        index = self._leg_index + len(self.cycle_results)
        pending = self._first_lock[index:] if index else None
        targets = lock.add(row,remaining=pending)
        if not targets:
            return False
        if any(v is None for v in match_targets(row,targets,gate_mm=2.5).values()):
            lock.reset("markers moved during lock")
            return False
        self._bind(targets)
        grip = self.last["grip"]
        # Screen the remaining stations before leaving Home, even if the next
        # one alone is reachable. The active plan still uses only this lock.
        remaining = targets[index:] if self.cycle else [self.item]
        ots_to_base = self.base.inverse()
        for target in remaining:
            goal = vector_mm(target["center_ots_m"])
            xy,height = projected(grip-goal,self.normal)
            lateral = np.linalg.norm(xy)
            issues = []
            if not 65. <= height <= 125.:
                issues.append(f"height {height:.1f} mm (allowed 65..125 mm)")
            if lateral > 410.:
                issues.append(f"table-plane travel {lateral:.1f} mm > 410 mm")
            for name, point in (("current TCP",grip),("cube center",goal),("overhead",goal+height*self.normal)):
                radius = np.linalg.norm(ots_to_base.point(point/1000.))
                if radius > PICK_BASE_RADIUS_MM / 1000.:
                    issues.append(f"{name} base radius {radius*1000:.1f} mm > {PICK_BASE_RADIUS_MM:g} mm")
            if issues:
                raise ValueError(f"Post-Home target outside local test envelope: {target['id']} | "
                                 + " | ".join(issues))
        if self.jaw_axis is not None or self.tilt_only:
            # Plan in the anchored OTS frame. Keep the actual HOME_DONE flange
            # as the rotation pivot shared with the guest.
            shift = np.asarray(self.control_anchor["offset_mm"])/1000.
            anchored = RigidTransform(np.asarray(self.home_pivot.position)+shift,self.home_pivot.rotation)
            plans = [turn_plan(anchored,self.base,self.normal,self.jaw_axis,self.tcp_m,
                               target["center_ots_m"],tilt_only=self.tilt_only) for target in remaining]
            self.turn = Orientation(plans[0],self.base)
            self.turn.update(self.home_pivot,None,True,False)
            self.turn.lock_origin(self.home_pivot)
        self.lock_evidence = dict(frame=row["frame"],tracking_epoch=row["tracking_epoch"],
                                  after_home_s=now-since,frames=self.item["frames"])
        self.initial_height = float((grip-self.goal) @ self.normal)
        self.phase = "TURN" if self.turn else "ALIGN"
        self.last = None
        return True

    def can_grip(self, sample):
        height = sample["height"]
        if self.grasp_height is None:
            return -1. <= height <= 2.5
        return self.grasp_height.in_window(sample["table_mm"], sample["tip_mm"])

    def tracked_ee(self, row, now):
        if not row or not row.get("pose") or not 0 <= now-row["host_receive_perf_s"] <= .1:
            raise ValueError("Missing or stale EE")
        check_model(self.ref, row)
        return RigidTransform(**row["pose"])

    def observe(self, row, flange, now):
        self.last = None
        robot = self.base.compose(flange)
        prediction = vector_mm(robot.point(self.tcp_m))
        locked = self.control_anchor is not None
        optical = optical_tcp = diff = issue = None
        try:
            optical = self.tracked_ee(row, now).compose(self.mount.inverse())
            optical_tcp = vector_mm(optical.point(self.tcp_m))
            diff = float(np.linalg.norm(optical_tcp-prediction))
            if not math.isfinite(diff):
                raise ValueError("Invalid OTS/RDK comparison")
        except (ValueError, TypeError, KeyError, AttributeError, ArithmeticError, IndexError) as exc:
            if not locked:
                raise
            optical = optical_tcp = diff = None
            issue = str(exc)
        if diff is not None and diff > 8:
            issue = f"OTS/RDK grasp disagreement {diff:.2f} mm (TCP)"
            if not locked:
                raise ValueError(issue)
        # After START only the measured RDK delta moves the control point.
        # Never re-anchor on reacquisition, including between increments.
        grip = prediction + self.control_anchor["offset_mm"] if locked else optical_tcp
        # P/O are stationary at the initial pose, possibly below travel height
        # with B occluded. Keep the same Home entry checks through both writes.
        entering_home = self.home is not None and self.phase in ("START","POWER","OPEN","HOME")
        homing = entering_home or (self.home is not None and self.phase in ("ACQUIRE","CLEAR","FINISH"))
        rotating = not homing and self.turn is not None and self.phase in ("START","POWER","OPEN","TURN")
        staging = rotating or self.phase == "STAGE"
        angles = None
        if self.turn and not homing:
            angles = self.turn.update(robot, None if locked else optical, rotating, self.pending is not None)
        else:
            for pose in ((robot,) if locked else (robot, optical)):
                axis = np.array(rotate(pose.rotation, [0., 0., 1.]))
                if -float(axis @ self.normal) < math.cos(math.radians(5)):
                    raise ValueError("Align the flange +Z down along the table normal; check yaw manually")
        if self.targets is None:
            if not entering_home and self.phase != "ACQUIRE":
                raise ValueError("Missing post-Home lock")
            height = float((grip-self.acquisition.origin) @ self.normal) - self.side/2.
            xy = planar = None
        else:
            xy, height = projected(grip-self.goal, self.normal)
            planar = float(np.linalg.norm(xy))
        tcp = flange.compose(self.tool)
        geometry = None
        if homing:
            geometry = home_geometry(self.home,tcp,self.base,self.normal,height)
            if entering_home and self.route is None:
                floor = (height + self.side/2. - self.grasp_height.extension_mm
                         if self.grasp_height else None)
                check_entry(grip,self.normal,self.targets,height,open_tip_floor_mm=floor)
            if not locked and abs(np.dot(robot.rotation,optical.rotation)) < math.cos(math.radians(2.25)):
                raise ValueError("RDK and OTS disagree on Home entry orientation")
            if self.route is not None:
                self.route.check(tcp,geometry,height)
            if self.phase in ("ACQUIRE","FINISH") and (geometry["distance_mm"] > 2. or geometry["angle_deg"] > .35):
                raise ValueError("Home pose not maintained")
        if (not -2 <= height <= (430 if staging else 126)
                or (planar is not None and not 0 <= planar <= 410)):
            raise ValueError(f"Outside local approach: planar {planar}, height {height:.1f} mm")
        table_mm = height + self.side/2.
        tip = tip_mm = tip_xy = tip_planar = None
        if self.grasp_height:
            # Virtual centre of the OPEN tip plane. During closure it remains
            # a reference for reopening, never an observation of finger travel.
            tool_ots = (robot if locked else optical).compose(self.tool)
            tip = grip + self.grasp_height.tip_offset(tool_ots.rotation)
            tip_mm = table_mm + float((tip-grip) @ self.normal)
            if self.targets is not None:
                tip_xy, _ = projected(tip-self.goal,self.normal)
                tip_planar = float(np.linalg.norm(tip_xy))
            if table_mm < self.grasp_height.extension_mm or tip_mm < 0.:
                raise ValueError(f"TCP {table_mm:.3f} mm above table, below four-finger closing window")
        if staging and (height < 65 or math.hypot(*self.base.inverse().point(grip/1000)) > PICK_BASE_RADIUS_MM / 1000.):
            raise ValueError("Turn or vertical approach outside clear travel region")
        high = not homing and not staging and self.phase in ("START","POWER","OPEN","ALIGN")
        if high and not 65 <= height <= 125:
            raise ValueError(f"Start at travel height: 65 to 125 mm above center, got {height:.1f}")
        if high and self.initial_height is not None and abs(height-self.initial_height) > 4:
            raise ValueError(f"Transit height drift {height-self.initial_height:+.4f} mm exceeds 4 mm "
                             f"(reference {self.initial_height:.4f}, current {height:.4f} above cube centre). "
                             "No automatic vertical correction")
        if self.phase == "START" and not staging and self.targets is not None:
            for point in (grip, self.goal, self.goal + height*self.normal):
                if np.linalg.norm(self.base.inverse().point(point/1000.)) > PICK_BASE_RADIUS_MM / 1000.:
                    raise ValueError("Outside local test reach envelope; move the cubes closer")
        lateral_limit_mm = 2.5
        # Until the released tool has risen, keep the existing table guard.
        guard_planar = (self.phase == "CLEAR" and height < 68.) if homing else not high and not staging
        if guard_planar and planar > lateral_limit_mm:
            raise LateralLimit(target=self.letter, limit_mm=lateral_limit_mm, planar_mm=planar,
                               height_mm=height, lateral_ots_mm=xy.tolist(), tcp_ots_mm=grip.tolist(),
                               goal_ots_mm=self.goal.tolist(), rdk_tcp_ots_mm=prediction.tolist(),
                               disagreement_mm=diff, angle_errors_deg=angles)
        if guard_planar and tip_planar is not None and tip_planar > lateral_limit_mm:
            raise ValueError(f"Open tip centre lateral error {tip_planar:.3f} mm exceeds {lateral_limit_mm} mm")
        # Predicted marker coordinates are only for labelling passive evidence.
        attached = self.phase in ("UP","BACK","RELEASE") and self.closed_height is not None
        expected = self.ball
        if attached:
            anchor = self.ball if self.closed_ball is None else self.closed_ball
            expected = anchor + self.normal * (height - self.closed_height)
        gate = 3. if attached else 2.5
        observed = target_issue = table_heights = None
        if self.targets is not None and not locked:
            found = match_targets(row, self.targets, gate_mm=gate)
            if any(v is None for v in found.values()):
                raise ValueError("Top ball missing, moved or ambiguous before START")
            observed = vector_mm(found[self.letter])
        elif self.targets is not None and optical is not None:
            try:
                if self.cycle and self.phase in ("CLEAR","FINISH"):
                    table_heights = self.acquisition.released_heights(row,self.targets)
                else:
                    observed = optional_top_ball(row, self.letter, expected, self.side, gate)
            except TargetConflict as exc:
                target_issue = str(exc)
            except (ValueError, TypeError, KeyError, ArithmeticError) as exc:
                issue = str(exc)
        self.last = dict(xy=xy, planar=planar, height=height, table_mm=table_mm, ball=observed, grip=grip,
                         table_heights=table_heights, tip=tip, tip_mm=tip_mm, tip_xy=tip_xy, tip_planar=tip_planar,
                         home_geometry=geometry, tcp=tcp, robot=robot,
                         prediction=prediction, optical_tcp=optical_tcp, observation_issue=issue,
                         target_issue=target_issue, discrepancy=diff, time=now,
                         epoch=row.get("tracking_epoch") if isinstance(row,dict) else None,
                         frame=row.get("frame") if isinstance(row,dict) else None, angles=angles)
        return self.last

    def anchor_from_observation(self):
        if self.control_anchor is not None or not self.last or self.phase != "START":
            raise ValueError("An initial optical observation is required for the anchor")
        self.control_anchor = dict(frame=self.last["frame"], time=self.last["time"],
                                   optical_tcp_ots_mm=self.last["grip"].tolist(),
                                   rdk_tcp_ots_mm=self.last["prediction"].tolist(),
                                   offset_mm=(self.last["grip"]-self.last["prediction"]).tolist())
        self.initial_height = self.last["height"]

    def action(self, word, now):
        """Create one action, never a sequence. Do not advance before matching DONE."""
        if word != self.phase or self.pending or not self.last or not 0 <= now-self.last["time"] <= .10:
            raise ValueError("Incorrect confirmation, stale observation or action pending")
        h = self.last["height"]
        n = self.normal
        phase = self.phase
        action, delta = None, None
        max_step_mm = 10.
        if self.cycle and (phase == "FINISH" or self.cycle_clear_requires_ball()):
            self._check_cycle_ball(phase)
        if phase == "START":
            self.anchor_from_observation()
            action, after = "START", "POWER"
        elif self.home is not None and phase in ("HOME","CLEAR"):
            if self.route is None:
                if phase == "CLEAR" and not self._return_ready():
                    raise ValueError("Home return requires completed lift, return and release")
                self.route = HomeRoute(smooth=self.smooth, initial_withdrawal=(
                    (phase=="HOME" and self.targets is None and h < 68.)
                    or (phase=="CLEAR" and self.cycle)))
            action, move = self.route.next(self.last["tcp"],self.last["home_geometry"],h)
            after = phase
            if action == "HOME_DONE":
                after = ("FINISH" if phase == "CLEAR" else "ACQUIRE" if self.targets is None
                         else "TURN" if self.turn else "ALIGN")
            if move is not None:
                delta = np.array(rotate(self.base.rotation,move))
        elif phase == "POWER":
            action, after = "POWER", "OPEN"
        elif phase == "OPEN":
            action, after = "OPEN", "HOME" if self.home is not None else "TURN" if self.turn else "ALIGN"
        elif phase == "TURN":
            action = self.turn.command()
            if action is None:
                self.initial_height = h
                self.phase = "STAGE" if h > 100 else "ALIGN"
                return None
            after = "TURN"
        elif phase == "STAGE":
            if h <= 100.:
                self.initial_height = h
                self.phase = "ALIGN"
                return None
            # Explicit H confirms only the empty vertical transit. The
            # horizontal move and the grasp descent require separate keys.
            delta, after = -min(h-95., 10.)*n, "STAGE"
        elif phase == "ALIGN":
            lateral = self.last["tip_xy"] if self.grasp_height else self.last["xy"]
            distance = float(np.linalg.norm(lateral))
            if distance <= 1.8:
                if self.last["planar"] > 2.5:
                    raise ValueError("Open tips aligned but TCP outside descent corridor. Check tilt")
                self.phase = "DOWN"
                return None
            if self.smooth:
                max_step_mm = 410.
            delta = -lateral * min(1., max_step_mm/distance)
            after = "ALIGN"
        elif phase == "DOWN" and self.grasp_height:
            step = self.grasp_height.descent_mm(self.last["table_mm"],self.last["tip_mm"])
            if not step:
                self.phase = "GRIP"
                return None
            # Keep the same measured window and target. In smooth mode the
            # guest slows down near the target without intermediate stops.
            remaining = self.last["table_mm"] - self.grasp_height.descent_target_mm
            if self.smooth:
                max_step_mm = 90.
                step = min(remaining, max_step_mm)
            # A final command must settle inside the window. Never retry that
            # endpoint if the guest already holds it but feedback is still high.
            delta = -step*n
            after = "GRIP" if step == remaining else "DOWN"
        elif phase == "DOWN":
            if h <= 1.5:
                if h < -1.:
                    raise ValueError("Below grasp depth")
                self.phase = "GRIP"
                return None
            # Leave a small upward margin; never descend below the estimated center.
            step = min(10., h - 1.) if h > 15 else min(3., h - 1.)
            delta, after = -step*n, ("GRIP" if h-step <= 1.5 else "DOWN")
        elif phase == "GRIP":
            if not self.can_grip(self.last):
                raise ValueError("Height outside grasp window")
            action, after = "CLOSE", "UP"
            self.closed_height = h
            self.closed_epoch = self.last["epoch"]
            self.closed_ball = None if self.last["ball"] is None else self.last["ball"].copy()
        elif phase == "UP":
            if abs(h-self.closed_height) > 1.5:
                raise ValueError("Movement during closure")
            delta, after = n*6., "BACK"
        elif phase == "BACK":
            if not 4. <= h-self.closed_height <= 8.:
                raise ValueError("TCP lift outside 4-8 mm. Verify support and load locally")
            if (self.last["ball"] is not None and self.closed_ball is not None
                    and self.closed_epoch == self.last["epoch"]):
                self.lift_verified = 4. <= float((self.last["ball"] - self.closed_ball) @ n) <= 8.
            self.tcp_lift_mm = h-self.closed_height
            # Only a manual B represents an operator confirmation.
            self.lift_confirmed = not self.cycle
            return_height = self.closed_height
            if self.grasp_height:
                return_height = max(return_height, self.grasp_height.target_mm - self.side/2.)
            delta, after = n*(return_height-h), "RELEASE"
        elif phase == "RELEASE":
            if abs(h-self.closed_height) > 1.5:
                raise ValueError("Verify table support before release")
            self.return_verified = (self.last["ball"] is not None and
                                    float(np.linalg.norm(self.last["ball"]-self.ball)) <= 2.5)
            self.tcp_return_error_mm = h-self.closed_height
            action, after = "OPEN", "CLEAR"
        elif phase == "CLEAR":
            self.placed = True
            remain = self.initial_height-h
            if remain <= 1.5:
                self.phase = "FINISH"
                return None
            delta, after = n*min(10., remain), ("FINISH" if remain <= 10. else "CLEAR")
        elif phase == "FINISH":
            arrived = (len(self.home_results) == 2+len(self.cycle_results) if self.home is not None
                       else abs(h-self.initial_height) <= 2.5)
            if not arrived or not self._return_ready():
                raise ValueError("Final check failed")
            if self.cycle:
                if self.letter != "ABC"[self._leg_index + len(self.cycle_results)]:
                    raise ValueError("Unexpected ABC sequence")
                self.cycle_results.append(dict(letter=self.letter,target=deepcopy(self.item),
                    lock=self.lock_evidence,moves=self.moves,closed_height_mm=self.closed_height,
                    tcp_lift_mm=self.tcp_lift_mm,tcp_return_error_mm=self.tcp_return_error_mm,
                    observed_lift=self.lift_verified,observed_return=self.return_verified,
                    open_acknowledged=self.placed,home=self.home_results[-1]))
            if self.cycle and not self.station_leg and self.letter != "C":
                action, after = "NEXT", "ACQUIRE"
            else:
                self.phase = "COMPLETE"
                return None
        else:
            raise ValueError("Trial already finished")
        if delta is not None and action is None:
            self.moves += 1
            if not 0 < np.linalg.norm(delta) <= max_step_mm + .01 or self.moves > (110 if self.turn else 80):
                raise ValueError("Local step or travel budget exceeded")
            # Relative translation at constant attitude: rotation only, never add
            # the OTS base origin or substitute a flange point for a TCP target.
            base_mm = rotate(self.base.inverse().rotation, delta)
            if phase == "ALIGN" and self.cycle:
                # The guest adds this planar vector to the last commanded TCP,
                # so the measured normal residual only appears once.
                action = "ALIGN " + " ".join(f"{v:.9f}" for v in base_mm)
            elif phase == "DOWN":
                # The guest keeps the lateral command fixed across D steps.
                # Retain precision even when the final step is sub-millimetre.
                action = "DESCEND " + " ".join(f"{v:.9f}" for v in base_mm)
            else:
                action = "MOVE " + " ".join(f"{v:.6f}" for v in base_mm)
        self.pending = (action.split()[0], after, None if delta is None else self.last["grip"] + delta)
        return action

    def done(self, op):
        if not self.pending or op != self.pending[0]:
            raise ValueError("Unmatched guest acknowledgement")
        if op == "HOME_DONE":
            g = self.last["home_geometry"]
            self.home_results.append(dict(phase=self.phase, initial_withdrawal=self.route.initial_withdrawal,
                                          position_error_mm=g["distance_mm"],
                                          angle_error_deg=g["angle_deg"], segments=self.route.moves,
                                          tcp_base=vars(self.last["tcp"])))
            if self.phase == "HOME":
                self.initial_height = self.last["height"]
                self.home_pivot = self.last["robot"]
                if self.turn:
                    self.turn.update(self.home_pivot,None,True,False)
                    self.turn.lock_origin(self.home_pivot)
            elif self.cycle:
                self.home_pivot = self.last["robot"]
            self.route = None
        elif op == "NEXT":
            self._next_target()
        elif op == "OPEN" and self.phase == "RELEASE" and self.home is not None:
            self.placed = True
        _, self.phase, expected = self.pending
        self.pending = None
        return expected
