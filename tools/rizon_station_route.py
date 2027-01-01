"""Station01 empty-tool transit. The guest independently fixes every endpoint."""
from dataclasses import dataclass
from pathlib import Path
import math

import numpy as np

from holosync.spatial import RigidTransform
from holosync.stack9_state_log import MotionAudit, MotionStateLog
from holosync.station_init import write_json
from tools.rizon_home_first import (MAX_HOME_LEG_M, MAX_HOME_TURN_DEG, HomeFirstOperator,
                                    angle, check_home_approach, near)
from tools.rizon_inward import InwardTrial, xyz
from tools.rizon_session import console_keys
from tools.rizon_three_pick import LAUNCH, STATION_HOME_FEATURE, STATION_START_FEATURE, WORK_ENTRY_FEATURE, run_session
from tools.rizon_vm import guest_address, ssh_command
from tools import stack9_link


TURN_STEP_DEG = 2.95
MAX_TURNS = 5
MAX_DIRECT_START_DEG = 2 * MAX_HOME_TURN_DEG
_SETTLE_PAIRS = 7
_ENTRY_PAIRS = _SETTLE_PAIRS + 3  # Last three also perform the STARTING checks.
_LIVE_START = "live_measured"

# Station01, Rizon 4-EXAMPLE. Last synchronized sample of
# 20261224_222945_056423_record-tcp.json, in base metres, xyzw and radians.
# The reviewed records are *eligibility checks*, never waypoints. Do not
# combine the TCP of one record with the joint configuration of another.
REVIEWED_START = RigidTransform(
    (.2919491231441498, -.3186796009540558, .10962994396686554),
    (.23939667642116547, .9707241058349609, -.011127840727567673, .016126537695527077))
REVIEWED_Q = (-.1985142082, -.09519681334, -.3697156608, 2.49465394,
              .04093016684, 1.032811642, -.1209109277)
SETTLED_START = RigidTransform(
    (.2905704081058502, -.31664595007896423, .10886217653751373),
    (.2471199482679367, .9688371419906616, -.007260320708155632, .015282884240150452))
SETTLED_Q = (-.2002037764, -.09435988218, -.3682327569, 2.493693113,
             .05257419124, 1.026765943, -.1151799113)
REVIEWED_POSTURES = {"222945": (REVIEWED_START, REVIEWED_Q), "230151": (SETTLED_START, SETTLED_Q)}


def _review_id(tcp):
    matches = [key for key,(ref,_) in REVIEWED_POSTURES.items() if near(tcp,ref,.002,.25)]
    return matches[0] if len(matches)==1 else None


def _direct_open(p, tcp, open_at_home):
    if not (open_at_home and p.stack9 and math.dist(tcp.position,p.home.position)<=MAX_HOME_LEG_M):
        return False
    from holosync.stack9_station_profile import OBSERVATION
    return tuple(p.home.position)==tuple(OBSERVATION) and tuple(p.above)==tuple(OBSERVATION)


def _turn_midpoint(p, tcp, open_at_home):
    """Split only the first measured direct approach. Never pass a pose to the guest."""
    if not _direct_open(p,tcp,open_at_home):
        return None
    turn=angle(tcp,p.home)
    if turn <= MAX_HOME_TURN_DEG+1.e-10:
        return None
    if turn > MAX_DIRECT_START_DEG+1.e-10:
        raise ValueError(f"Stack9 initial orientation {turn:.3f} deg from Home exceeds "
                         f"{MAX_DIRECT_START_DEG:g} deg (two groups of {MAX_HOME_TURN_DEG:g} deg)")
    q, g = np.asarray(tcp.rotation), np.asarray(p.home.rotation)
    midpoint = q + (g if q @ g >= 0 else -g)
    return RigidTransform(p.home.position,midpoint/np.linalg.norm(midpoint))


def _check_reviewed_sample(sample, expected=None):
    if not isinstance(sample,dict):
        raise ValueError("Missing synchronized seven-axis Home feedback")
    q = sample.get("q_rad",())
    v = sample.get("tcp_base_m_xyzw",())
    if len(v)!=7 or not all(map(math.isfinite,v)) or abs(math.hypot(*v[3:])-1.)>=.001:
        raise ValueError("Invalid synchronized Home TCP")
    tcp=RigidTransform(v[:3],v[3:])
    key = _review_id(tcp)
    if expected==_LIVE_START and key is None:
        # An unfamiliar posture needs a consistent seven-axis / TCP pair
        # here and a new full swept-arm solution after NRT has settled.
        from holosync.twin_body_check import _start
        from scipy.spatial.transform import Rotation
        _start(dict(seed_q_rad=q,seed_tcp_m_xyzw=v),np.asarray(tcp.position),
               Rotation.from_quat(tcp.rotation))
        return _LIVE_START
    if (not key or (expected is not None and key!=expected) or len(q)!=7
            or not all(math.isfinite(a) and abs(a-b)<=math.radians(.25)
                       for a,b in zip(q,REVIEWED_POSTURES[key][1]))):
        raise ValueError("Measured joints or TCP differ from the reviewed two-stage Home start")
    return key


@dataclass(frozen=True)
class Poses:
    home: RigidTransform
    low: RigidTransform
    work: RigidTransform
    above: tuple
    stack9: bool = False


def poses(*, stack9=False, legacy_stack9=False):
    # The original low work reference remains part of the signed teaching record.
    from holosync.home_recovery_geometry import (WORK_TRANSIT_M, STATION_ABOVE_M,
                                                 LEGACY_WORK_TRANSIT_M, LEGACY_ABOVE_M)
    from tools.rizon_park import station
    record = station()
    surveyed = stack9 and not legacy_stack9
    work = RigidTransform(WORK_TRANSIT_M if surveyed else LEGACY_WORK_TRANSIT_M, record.home.rotation)
    above = STATION_ABOVE_M if surveyed else LEGACY_ABOVE_M
    home = RigidTransform(above, work.rotation) if stack9 else record.park
    return Poses(home, record.home, work, above, stack9)


def session_poses():
    """Only the persistent Stack9 protocol uses the raised, aligned Home."""
    return poses(stack9=stack9_link.current() is not None)


def measured_entry(p, tcp, mode, *, expected_via=None, open_at_home=False):
    """Select only a direct entry or a horizontal return through the taught work XY."""
    travel = math.dist(tcp.position,p.home.position)
    via = travel > MAX_HOME_LEG_M
    if expected_via is not None and via != expected_via:
        raise ValueError("Measured Home route changed since preflight. Review a new path before START.")
    if via:
        # Only station-start on the Stack9 link can re-anchor after each leg.
        # Other launch modes still use one envelope for the entire return.
        if not p.stack9 and travel > .600:
            raise ValueError(f"Home is {travel*1000:.2f} mm from measured TCP, outside 600 mm motion envelope")
        check_home_approach(tcp,p.work,mode)
        via_pose = RigidTransform((*p.work.position[:2], max(tcp.position[2],p.work.position[2])), tcp.rotation)
        check_home_approach(via_pose,p.home,mode)
    else:
        midpoint = _turn_midpoint(p,tcp,open_at_home)
        if midpoint is not None:
            check_home_approach(tcp,midpoint,mode)
            check_home_approach(midpoint,p.home,mode)
        else:
            check_home_approach(tcp,p.home,mode)
    return via


_TCP_TO_FLANGE=RigidTransform((0.,0.,-.2))


def _entry_envelope(tcp_origin,flange_origin,previous,kind,point):
    """Bound a fixed command segment relative to the active measured reference."""
    tcp=max(math.dist(tcp_origin,p.position) for p in (previous,point))
    flange=max(math.dist(flange_origin,p.compose(_TCP_TO_FLANGE).position) for p in (previous,point))
    # A point on a turn is within half an arc of one of its two endpoints.
    if kind=="TURN":
        flange+=.100*math.radians(angle(previous,point))
    if tcp>.600:
        raise ValueError("Station entry exceeds the TCP motion envelope")
    if flange>.600:
        raise ValueError("Station entry exceeds the flange motion envelope")
    return tcp,flange


def _lift_clearance(locked, goal, plan, actual_tcp, actual_flange):
    """Reconstruct the same UP completion check on dispatch and receipt."""
    from holosync.home_recovery_geometry import check_after_up, check_vertical_exit_sample
    measured = RigidTransform(actual_tcp[:3],actual_tcp[3:])
    inferred = RigidTransform(actual_flange[:3],actual_flange[3:]).compose(_TCP_TO_FLANGE.inverse())
    for point in (measured,inferred):
        if not near(point,goal,.002,.25):
            raise ValueError("Home UP endpoint not verified, travel blocked")
        if plan["vertical_exit"]:
            check_vertical_exit_sample(locked,point,open_at_home=plan.get("open_at_home",False),
                                       inspected_layers=plan.get("inspected_layers"))
    return dict(tcp_base_m_xyzw=actual_tcp,flange_base_m_xyzw=actual_flange,
                **check_after_up(goal,measured,inferred,plan))


def origin(p, measured, to_work, *, initial=False):
    if near(measured,p.home,.002,.25):
        return "home"
    if not to_work:
        for name in ("work","low"):
            if near(measured,getattr(p,name),.002,.35):
                return name
        if initial:
            measured_entry(p,measured,"initial measured return")
            return "measured"
    raise ValueError("Route start is outside the verified station poses. No automatic recovery.")


def start_error(p, measured, source):
    if source == "measured":
        # An initial measured pose has no prescribed starting coordinates.
        return dict(origin=source, home_distance_mm=1000*math.dist(measured.position,p.home.position),
                    home_turn_deg=angle(measured,p.home),
                    work_distance_mm=1000*math.dist(measured.position,p.work.position),
                    work_turn_deg=angle(measured,p.work))
    ref = getattr(p,source)
    return dict(origin=source, position_error_mm=1000*math.dist(measured.position,ref.position),
                rotation_error_deg=angle(measured,ref),position_limit_mm=2.,
                rotation_limit_deg=.25 if source=="home" else .35)


def _turns(pivot, start, goal, *, direct_open=False):
    """One bounded shortest-arc group at a fixed TCP, including its exact remainder."""
    q = np.array(start.rotation)
    g = np.array(goal.rotation)
    if q @ g < 0:
        g = -g
    theta = math.atan2(float(np.linalg.norm(g-(q @ g)*q)), float(q @ g))
    step = math.radians(TURN_STEP_DEG)/2
    limit=math.radians(MAX_HOME_TURN_DEG+1.e-10)/2 if direct_open else MAX_TURNS*step
    if theta > limit:
        raise ValueError("Too many turns on the station route")
    # Five 2.95 degree increments leave at most 0.25 degrees to finish a group.
    for i in range(1,MAX_TURNS+1+int(direct_open)):
        if 2*(theta-(i-1)*step) < 1e-9:
            break
        u = min(theta,i*step)
        r = (math.sin(theta-u)*q+math.sin(u)*g)/math.sin(theta)
        yield "TURN",RigidTransform(pivot,r)


def route(p, start, to_work, *, measured=False, open_at_home=False):
    """Reconstruct all commanded TCPs from the locked pose, never from guest endpoints."""
    midpoint = None
    first_group_end = 0
    if measured:
        if to_work:
            raise ValueError("Measured entry is only available for the first return to Home")
        via = measured_entry(p,start,"measured entry",open_at_home=open_at_home)
        midpoint = _turn_midpoint(p,start,open_at_home)
    direct_open=measured and _direct_open(p,start,open_at_home)
    source = "measured" if measured else origin(p,start,to_work)
    goal = p.work if to_work else p.home
    steps = []
    if to_work or source != "home":
        if measured:
            x,y,z = start.position
            if z < p.work.position[2]-1e-9:
                z=p.work.position[2]
                steps.append(("UP",RigidTransform((x,y,z),start.rotation)))
            pivot=(x,y,z)
            if via:
                pivot=(*p.work.position[:2],z)
                steps.append(("VIA_WORK",RigidTransform(pivot,start.rotation)))
                x,y = pivot[:2]
            if math.dist((x,y),p.above[:2])>1e-9:
                pivot=(*p.above[:2],z)
                steps.append(("ACROSS",RigidTransform(pivot,start.rotation)))
        elif (to_work and not p.stack9) or source == "low":
            steps.append(("UP",RigidTransform(p.above if to_work else p.work.position,start.rotation)))
        if not measured:
            pivot = p.work.position if to_work else p.above
            steps.append(("ACROSS",RigidTransform(pivot,start.rotation)))
            # A straight line holds the orientation locked at NRT entry. LOCK
            # independently checks the fixed target. A work/low restart may
            # need a small correction because its entry band is wider.
            if p.stack9 and angle(start,goal) <= .25:
                return steps + [("LOCK",goal)]
        if midpoint is not None:
            if via or math.dist(pivot[:2],goal.position[:2])>1e-9 or pivot[2]<goal.position[2]-1.e-9:
                raise ValueError("Two-stage turning requires direct entry at or above Home")
            steps.extend(_turns(pivot,start,midpoint,direct_open=True))
            first_group_end = len(steps)
        steps.extend(_turns(pivot,midpoint if midpoint is not None else start,goal,direct_open=direct_open))
        if not to_work and (measured or not p.stack9) and (not p.stack9 or pivot[2]>goal.position[2]+1e-9):
            steps.append(("DOWN",goal))
    steps.append(("LOCK",goal))
    if measured:
        # Plan against the preceding endpoint for segmented Stack9 startup.
        # The actual reference is checked again on each stationary handoff.
        previous=start
        for index,(kind,point) in enumerate(steps):
            anchor=previous if p.stack9 else start
            _entry_envelope(anchor.position,anchor.compose(_TCP_TO_FLANGE).position,previous,kind,point)
            if math.dist(previous.position,point.position)>MAX_HOME_LEG_M:
                raise ValueError("Measured Home leg exceeds 550 mm")
            target = p.work if via and kind=="UP" else p.home
            check_home_approach(point,midpoint if index<first_group_end else target,"measured route")
            previous=point
    return steps


class RouteOperator(HomeFirstOperator):
    def __init__(self, ref, p, emit, record, *, to_work, allow_enable, authorized, scope, initial=False):
        if initial and (authorized or to_work or scope not in ("home","stack","cycle","single")):
            raise ValueError("Measured entry requires a fresh manual START for station Home")
        if (to_work and not authorized) or (authorized and allow_enable):
            raise ValueError("Work entry requires an active batch. No automatic enable.")
        trial = InwardTrial(ref,p.work if to_work else p.home)
        super().__init__(trial,emit,record,home_only=True,for_stack9=True,allow_enable=allow_enable)
        self.initial=initial
        self.via_work=None
        self.release_midpoint=None
        self.release_recorded=False
        self.settled_posture=None
        self.entry_checks={}
        self.guest_feature = STATION_START_FEATURE if initial else WORK_ENTRY_FEATURE if to_work else STATION_HOME_FEATURE
        if initial:
            from holosync.home_recovery_geometry import prepare_entry_model
            prepare_entry_model()  # Load station files before establishing the guest heartbeat.
        self.poses, self.to_work, self.scope = p,to_work,scope
        self.open_at_home=bool(initial and p.stack9 and scope=="stack" and
                               getattr(stack9_link.current(),"open_at_home",False))
        self.authorized = authorized
        self.origin = self.locked = None
        self.steps = []
        self.received = self.finished = 0
        self.idle_only = scope=="stack" and not to_work and not authorized
        self.idle_ack = self.idle_receipt = None
        self.stable = []
        self.settle_resets = 0
        self.last_trace = None
        self.arm_review=None

    def brake_inspection(self,tcp):
        from holosync.home_recovery_geometry import check_stationary_entry
        audit=check_stationary_entry(tcp,stack9=self.poses.stack9,open_at_home=self.open_at_home)
        if audit["vertical_exit"] and self.scope!="stack":
            raise ValueError("Low vertical exit is only available at manual Stack9 startup")
        return dict(**audit, via_work=bool(self.via_work),turn_deg=angle(tcp,self.poses.home),
                    tcp_m_xyzw=[*tcp.position,*tcp.rotation])

    def request(self,name):
        if self.initial and name=="ENABLE" and (self.origin=="measured" or self.open_at_home):
            if not self.authorized or self.preview is None or self.entry!="SETTLING":
                raise ValueError("Brake release lacks START or stationary inspection")
            audit=self.brake_inspection(self.preview)
            if audit!=self.entry_checks.get("inspection"):
                raise ValueError("Brake clearance changed since START")
            self.entry_checks["before_enable"]=audit
            # Only an angular safety bound during release. It cannot seed a move.
            self.release_midpoint=_turn_midpoint(self.poses,self.preview,self.open_at_home)
            self.release_recorded=_review_id(self.preview) is not None
        if self.initial and name=="SMOOTH" and self.enable_requested:
            if not (self.enable_confirmed and self.enable_recheck["verified"] and self.authorized
                    and self.entry=="CONFIRM" and self.pending is None):
                raise ValueError("Home planning requires stable post-enable feedback")
            if self.open_at_home:
                self.origin="home" if near(self.preview,self.poses.home,.002,.25) else "measured"
            if self.origin=="measured":
                if "before_enable" not in self.entry_checks or "preview" in self.entry_checks:
                    raise ValueError("Missing inspection or stale pre-enable route")
                # Even a disabled arm inside the Home arrival band can settle
                # outside it. The stationary inspection only permits the same
                # corridor, and cannot turn a high start into a low one.
                self.via_work=self.entry_checks["before_enable"]["via_work"]
        if name=="SMOOTH" and self.origin=="measured":
            if not self.initial or not self.authorized or self.preview is None:
                raise ValueError("Measured Home entry lacks START or stationary feedback")
            self.check_approach(self.preview,"settled")
            if _turn_midpoint(self.poses,self.preview,self.open_at_home) is not None:
                sample=getattr(self,"state_joint_sample",None)
                if not sample or sample.get("seq")!=self.seq:
                    raise ValueError("Missing synchronized settled Home joint sample")
                v=sample["tcp_base_m_xyzw"]
                if not near(self.preview,RigidTransform(v[:3],v[3:]),.00065,.25):
                    raise ValueError("Settled Home TCP differs from the joint sample")
                self.settled_posture=_check_reviewed_sample(sample,_review_id(self.preview) or _LIVE_START)
                self.entry_checks.update(settled_sample=sample,reviewed_posture=self.settled_posture)
            if self.enable_requested:
                self.checked_steps(self.preview,"preview")
                self.emit(f"SETTLED HOME PLAN | TCP {xyz(self.preview)} mm | " +
                          " -> ".join(s["kind"] for s in self.entry_checks["preview"]["segments"]))
            elif "preview" not in self.entry_checks:
                raise ValueError("Missing measured entry preview")
            self.checked_steps(self.preview,"before_smooth")
        # Only intercept the normal start decision after typed authorization
        # and, if applicable, the entire drive-release/recheck handshake.
        if name=="SMOOTH" and self.idle_only and self.origin=="home":
            if (not self.authorized or self.entry!="CONFIRM" or self.pending is not None
                    or self.enable_requested and not (self.enable_confirmed and self.enable_recheck["verified"])):
                raise ValueError("Stationary Home verification out of order")
            self.entry="VERIFY_IDLE"
            self.requested,self.pending="VERIFY_HOME",self.seq
            self.prompt,self.typed=False,""
            self.emit("HOME | Already at station Home. Checking stationary feedback in IDLE.")
            return f"VERIFY_HOME {self.seq}"
        return super().request(name)

    def stable_sample(self,tcp,flange,now):
        if self.stable:
            stamp,first,first_flange=self.stable[0]
            if (not 0 < now-self.stable[-1][0] <= .12 or now-stamp>1.
                    or not near(tcp,first,.00065,.25) or not near(flange,first_flange,.00065,.25)):
                raise ValueError("Unstable station start or stale heartbeat")
        self.stable.append((now,tcp,flange))

    def verify_idle(self,mode,tcp,flange,now):
        sample=self.state_joint_sample
        if (mode!="IDLE" or self.idle_ack is None or self.pending is not None or self.switch_at is not None
                or self.start_confirmed or not sample or sample["seq"]!=self.seq+1):
            raise ValueError("Unverified stationary Home feedback")
        self.seq+=1
        v=sample["tcp_base_m_xyzw"]
        measured=RigidTransform(v[:3],v[3:])
        self.record(dict(seq=self.seq,phase="VERIFY_HOME",time=now,mode=mode,joint_sample=sample,
                         tcp_base_m_xyzw=[*tcp.position,*tcp.rotation],**start_error(self.poses,measured,"home")))
        check_home_approach(tcp,self.poses.home,mode)
        if self.enable_origin is not None:
            self.check_release_pose(tcp,mode)
        if (not near(tcp,self.poses.home,.002,.25) or not near(measured,self.poses.home,.002,.25)
                or not near(tcp,self.preview,.00065,.25)):
            raise ValueError("Station Home moved during idle verification")
        self.stable_sample(tcp,flange,sample["guest_ns"]*1e-9)
        if len(self.stable)<7:
            return f"PONG {self.seq}"
        span=self.stable[-1][0]-self.stable[0][0]
        if span<.15:
            raise ValueError("Station Home verification interval too short")
        self.idle_receipt=dict(ack_seq=self.idle_ack,final_seq=self.seq,stable_frames=len(self.stable),
                               stable_span_s=span,**start_error(self.poses,measured,"home"))
        self.trial.phase="COMPLETE"
        return "STOP"

    def settle(self,tcp,flange,now,*,reset=False):
        if (self.entry!="CONFIRM" or self.requested!="SMOOTH" or self.switch_at is None
                or self.mode_switch_ms is None or self.reference is not None
                or (not reset and (self.start_checks or len(self.stable)>=_SETTLE_PAIRS))):
            raise ValueError("Unexpected station switch feedback")
        self.seq+=1
        self.record(dict(seq=self.seq,phase="WAIT_STABLE" if reset else "ROUTE_SETTLING",time=now,
                         **({"discarded_pairs":len(self.stable)} if reset else {}),
                         tcp_base_m_xyzw=[*tcp.position,*tcp.rotation],**start_error(self.poses,tcp,self.origin)))
        if not near(tcp,self.preview,.002,1.):
            raise ValueError("Pose changed since the Home route was displayed")
        if self.open_at_home and self.origin=="measured":
            # No planning or waypoint dispatch while the guest samples the
            # new quiet window. Never reset the actual brake/switch bounds.
            if self.enable_origin is not None and not near(tcp,self.enable_origin,.005,1.):
                raise ValueError("TCP moved beyond the authorized Home start during settling")
            if reset:
                # A pair remains provisional until the guest reads feedback
                # after our PONG. Even STARTING #3 may be retracted before lock.
                if self.stable:
                    self.settle_resets+=1
                    self.emit(f"PK HOME_STABILITY_RESET seq={self.seq} discarded={len(self.stable)}")
                self.stable.clear()
                self.first_starting=None
                self.start_checks=0
                return f"PONG {self.seq}"
        else:
            if reset:
                raise ValueError("Unexpected reset outside initial Stack9 Home")
            self.check_approach(tcp,"SETTLING")
            if self.enable_origin is not None:
                self.check_release_pose(tcp,"SETTLING")
        self.stable_sample(tcp,flange,now)
        return f"PONG {self.seq}"

    def describe_route(self,tcp,mode):
        purpose = {"stack":"Stack inventory, work entry, gripper IO, each pick/place and return to Home",
                   "single":"One S1 red transfer, including work entry, gripper IO and return to Home",
                   "cycle":"A/B/C work entry, gripper IO and return to Home after each placement",
                   "home":"Empty-tool Home and stop"}[self.scope]
        anchor = f"Work transition {xyz(self.poses.work)} mm | base XYZ. "
        link = stack9_link.current()
        if self.scope == "stack" and link and link.single_nrt:
            purpose = "Stack inventory, direct pick/place with gripper IO and return to Home after each placement"
            anchor = "Direct from Home to above source and from above stack to Home. "
        if self.open_at_home:
            if getattr(link, "home_only", False):
                purpose = "Return EMPTY tool to observation Home and stop. No gripper IO or stacking"
                anchor = ""
                self.emit("HOME ONLY | Confirm empty tool, no snags and clear path. "
                          "Gripper stays unchanged. No jaw sensor.")
            else:
                purpose = "Return with EMPTY tool, power and OPEN at stopped Home, then " + purpose
                self.emit("HOME PLAN | No gripper commands during return. START confirms empty fingers, "
                          "no snags and clear space for opening at Home. No jaw sensor.")
            self.emit("HOME UP | Inspect the full gripper sweep including 6 mm XY deviation. "
                      "Keep loose objects off the lift path. No live obstacle or person tracking on entry.")
        if mode=="DISABLED" and self.initial and (self.origin=="measured" or self.open_at_home):
            audit=self.brake_inspection(tcp)
            self.entry_checks["inspection"]=audit
            self.emit(f"BRAKE CHECK | TCP {xyz(tcp)} mm | inspect 5 mm / 1 deg release clearance. "
                      "No path yet. After stable feedback, lift vertically if low, travel to Home "
                      "and align there. Verify the complete sweep, cables, empty tool and stop access.")
            if audit["vertical_exit"]:
                layers=audit["inspected_layers"]
                stack=f"At most {layers} centered layer(s). " if layers is not None else ""
                jaws="empty" if self.open_at_home else "empty and fully open"
                self.emit(f"LOW START | Verify {jaws} fingers clear of contact and snags. {stack}"
                          "Inspect the full lift column including brake movement. No jaw sensor.")
            return ("Keep personnel out. Esc/Ctrl+C stops.\nSTART + Enter | Enable drives and wait for "
                    "stable feedback. "+purpose+".")
        steps=self.checked_steps(tcp,"preview")
        kinds = " -> ".join(k for k,_ in steps)
        if self.origin=="measured":
            audit=self.entry_checks["preview"]
            if audit["vertical_exit"]:
                rise=1000*(steps[0][1].position[2]-tcp.position[2])
                layers=audit.get("inspected_layers")
                condition="empty, free to lift (closed OK)" if self.open_at_home else "empty, fully open and free to lift"
                if layers is not None:
                    condition=(f"empty (closed OK), clear of contact and snags. Inspect the entire vertical path. "
                               f"At most {layers} centered layer(s) below the tool, clear of all four fingers. "
                               "No other obstacles under the tool or in the lift path. Jaw stays unchanged until Home")
                self.emit(f"LOW START | UP {rise:.1f} mm in place, then verify clearance before travel. "
                          f"START confirms the tool is {condition}. "
                          "Inspect all four fingers and the space above and beside them for snags. "
                          "No jaw sensor. If unsure, do not start.")
            self.emit(f"MEASURED START | base TCP {xyz(tcp)} mm | "
                      f"Home distance {1000*math.dist(tcp.position,self.poses.home.position):.1f} mm | "
                      f"path length {audit['travel_mm']:.1f} mm, turn {audit['turn_deg']:.2f} deg | "
                      f"model travel clearance {audit['min_stack_clearance_mm']:.1f} mm")
            self.emit("Path in base mm | "+" -> ".join(f"{k} {xyz(pt)}" for k,pt in steps if k in ("UP","VIA_WORK","ACROSS","DOWN")))
            if _turn_midpoint(self.poses,tcp,self.open_at_home) is not None:
                self.emit("STACK9 HOME | Hold attitude up and across, then turn over Home in two "
                          f"{audit['turn_deg']/2:.2f} deg groups. Whole-arm review after NRT lock.")
            self.emit("Inspect the full path including arms, cables and obstacles. "
                      "Check room for brake release and keep personnel out.")
        if self.idle_only and self.origin=="home":
            kinds = "VERIFY_HOME in IDLE"
        return (f"STATION HOME {xyz(self.poses.home)} mm | {kinds}\n"
                f"{anchor}"
                "Verify empty tool, clear transit and turning sweeps, personnel exclusion and stop access. "
                "No person detection. Esc/Ctrl+C stops.\nSTART + Enter | " +
                ("Enable drives. " if mode=="DISABLED" else "")+purpose+".")

    def lock_reference(self,line):
        if self.open_at_home and self.origin=="measured" and len(self.stable)!=_ENTRY_PAIRS:
            raise ValueError("Missing ten consecutive Home stability pairs")
        super().lock_reference(line)
        if self.open_at_home and self.origin=="measured" and "q_rad" not in self.reference:
            raise ValueError("Missing locked seven-axis Home reference")
        v=self.reference["tcp_m_xyzw"]
        self.locked=RigidTransform(v[:3],v[3:])
        if self.origin != self.starting_origin(self.locked):
            raise ValueError("Station route start changed after locking")
        self.steps=self.locked_steps()

    def check_approach(self,tcp,mode):
        if not self.initial or self.origin!="measured":
            return super().check_approach(tcp,mode)
        if self.release_midpoint is not None:
            if self.entry in ("SETTLING","RECHECK"):
                # Only heartbeats are allowed until Ubuntu confirms a stable
                # release. check_release_pose still limits drift to 5 mm / 1 deg.
                waiting=(self.entry=="SETTLING" and mode=="ENABLING" and not self.enable_confirmed
                         and self.requested=="ENABLE" and self.pending is not None)
                released=(self.entry=="RECHECK" and mode=="IDLE" and self.enable_confirmed
                          and self.requested is None and self.pending is None)
                if not (self.authorized and self.enable_requested and (waiting or released)
                        and self.enable_origin is not None and self.via_work is False):
                    raise ValueError("Unexpected two-stage Home release state")
                # Check total geometry from the current sample. The pre-brake
                # midpoint must never become the planned or measured pivot.
                measured_entry(self.poses,tcp,mode,expected_via=False,open_at_home=True)
                travel=1000*math.dist(tcp.position,self.poses.home.position)
                return travel,angle(tcp,self.poses.home)
            # The old midpoint may never substitute for a verified settled
            # start, a fresh path check or the subsequent NRT switch checks.
            if (self.release_recorded != (_review_id(tcp) is not None)
                    or _turn_midpoint(self.poses,tcp,self.open_at_home) is None):
                raise ValueError(f"Two-stage Home start mismatch during {mode} (limits 2 mm, 0.25 deg)")
        if self.settled_posture and ((_review_id(tcp) or _LIVE_START)!=self.settled_posture or
                _turn_midpoint(self.poses,tcp,self.open_at_home) is None):
            raise ValueError("Reviewed posture changed after Home planning")
        measured_entry(self.poses,tcp,mode,expected_via=self.via_work,open_at_home=self.open_at_home)
        return 1000*math.dist(tcp.position,self.poses.home.position), angle(tcp,self.poses.home)

    def starting_origin(self,tcp):
        if self.initial and self.origin=="measured":
            self.check_approach(tcp,"measured entry")
            return "measured"
        # The closed-tool profile always screens the actual first lift,
        # including starts near a previously taught work or low waypoint.
        source=("measured" if self.open_at_home and not near(tcp,self.poses.home,.002,.25)
                else origin(self.poses,tcp,self.to_work,initial=self.initial))
        if source=="measured":
            self.via_work=measured_entry(self.poses,tcp,"preflight",expected_via=self.via_work,
                                         open_at_home=self.open_at_home)
        return source

    def checked_steps(self,tcp,stage):
        measured=self.origin=="measured"
        if measured:
            self.check_approach(tcp,stage)
        steps=route(self.poses,tcp,self.to_work,measured=measured,open_at_home=self.open_at_home)
        if measured:
            from holosync.home_recovery_geometry import check_entry_path
            check=check_entry_path(tcp,steps,stack9=self.poses.stack9,open_at_home=self.open_at_home,
                                   manual_stack_start=self.open_at_home)
            inspection=self.entry_checks.get("before_enable")
            if inspection and (inspection["via_work"]!=self.via_work or
                    (check["vertical_exit"] and not inspection["vertical_exit"]) or
                    (check["inspected_layers"] is not None and
                     check["inspected_layers"]!=inspection["inspected_layers"])):
                raise ValueError("Inspected lift or travel corridor changed after brake release")
            if check["vertical_exit"]:
                if not (self.initial and self.scope=="stack" and not self.to_work):
                    raise ValueError("Low vertical exit is only available at manual Stack9 startup")
                if stage!="preview" and not (self.authorized and self.entry_checks.get("preview",{}).get("vertical_exit")):
                    raise ValueError("Low vertical exit was not inspected before START")
                if (stage!="preview" and check.get("inspected_layers") is not None
                        and check["inspected_layers"]!=self.entry_checks["preview"].get("inspected_layers")):
                    raise ValueError("Inspected lift conditions changed since START")
                if stage=="locked" and self.open_at_home:
                    proof=check["segments"][0].get("lift_twin",{})
                    if proof.get("separated"):
                        self.emit(f"HOME UP | TCP XY <6 mm | twin panel gap after sweep "
                                  f"{proof['column_panel_mm']:.2f} mm | clearance >3 mm")
                    else:
                        self.emit("HOME UP | TCP XY <6 mm | panel separation unverified. "
                                  "Twin restricts tool sweep to the inspected 3 mm corridor.")
            self.entry_checks[stage]=check
            self.record(dict(phase="MEASURED_HOME",stage=stage,tcp_base_m_xyzw=[*tcp.position,*tcp.rotation],
                             steps=[dict(kind=k,tcp_base_m_xyzw=[*v.position,*v.rotation]) for k,v in steps],
                             clearance=check))
        return steps

    def locked_steps(self):
        return self.checked_steps(self.locked,"locked")

    def terminal(self,tcp,now):
        self.trial.phase="COMPLETE"
        return "STOP"

    def route_step(self,line):
        parts=line.split()
        if (self.entry!="LINE" or not self.start_confirmed or self.pending is not None
                or self.received>=len(self.steps) or len(parts)!=6
                or parts[:4]!=["PK","ROUTE",str(self.received+1),str(len(self.steps))]):
            raise ValueError("Invalid or repeated station route declaration")
        kind,goal=self.steps[self.received]
        v=list(map(float,parts[5].split(",")))
        if (kind!=parts[4] or len(v)!=7 or not all(map(math.isfinite,v))
                or abs(math.hypot(*v[3:])-1.)>1e-6
                or not near(RigidTransform(v[:3],v[3:]),goal,1e-8,1e-5)):
            raise ValueError("Unexpected station route waypoint")
        self.received+=1
        self.record(dict(route_step=self.received,kind=kind,pose=v))

    def done(self,line,now):
        if self.entry=="VERIFY_IDLE":
            if (self.requested!="VERIFY_HOME" or self.pending!=self.seq or self.idle_ack is not None
                    or line!=f"PK DONE {self.seq} VERIFY_HOME"):
                raise ValueError("Wrong stationary Home acknowledgement")
            self.idle_ack=self.seq
            self.pending=self.requested=None
            self.emit(line)
            return
        if self.requested!="ROUTE_STEP":
            return super().done(line,now)
        if self.pending is None or line!=f"PK DONE {self.pending} ROUTE_STEP":
            raise ValueError("Wrong route acknowledgement")
        self.finished+=1
        self.pending=self.requested=None

    def _route_heartbeat(self,tcp):
        """No new motion request. Use the current flange-derived TCP during low withdrawal."""
        if (self.initial and self.poses.stack9 and self.origin=="measured"
                and not self.finished and self.steps[0][0]=="UP"):
            plan=self.entry_checks["locked"]
            if plan["vertical_exit"]:
                from holosync.home_recovery_geometry import check_vertical_exit_sample
                detail={}
                check_vertical_exit_sample(self.locked,tcp,open_at_home=self.open_at_home,
                                           inspected_layers=plan.get("inspected_layers"),audit=detail)
                if self.open_at_home:
                    self.record(dict(phase="HOME_UP_TWIN",seq=self.seq,source="flange_tcp",**detail))
        return f"PONG {self.seq}"

    def state(self,line,row,now,char=""):
        fields=line.split()
        if not self.guest_home or len(fields)!=11 or fields[:3]!=["PK","STATE",str(self.seq+1)]:
            raise ValueError("Unexpected route feedback")
        v=list(map(float,fields[4:]))
        if not all(map(math.isfinite,v)) or abs(math.hypot(*v[3:])-1.)>.001:
            raise ValueError("Invalid route flange feedback")
        flange=RigidTransform(v[:3],v[3:])
        tcp=flange.compose(self.trial.tool)
        if self.entry=="VERIFY_IDLE":
            return self.verify_idle(fields[3],tcp,flange,now)
        if fields[3] in ("SETTLING","WAIT_STABLE"):
            return self.settle(tcp,flange,now,reset=fields[3]=="WAIT_STABLE")
        if fields[3]=="STARTING":
            continuous=self.open_at_home and self.origin=="measured"
            expected=_SETTLE_PAIRS+(self.start_checks if continuous else 0)
            if (len(self.stable)!=expected or self.stable[_SETTLE_PAIRS-1][0]-self.stable[0][0]<.15
                    or (continuous and (expected>=_ENTRY_PAIRS or self.reference is not None))):
                raise ValueError("Missing stationary window before route start")
            if continuous:
                self.stable_sample(tcp,flange,now)
            self.record(dict(checked_seq=self.seq+1,phase="ROUTE_RECHECK",time=now,
                             tcp_base_m_xyzw=[*tcp.position,*tcp.rotation],**start_error(self.poses,tcp,self.origin)))
        if self.entry!="LINE":
            if self.entry not in ("SETTLING","RECHECK"):
                current=self.starting_origin(tcp)
                if self.origin is None:
                    self.origin=current
                    if self.authorized:
                        self.preview=tcp
                elif current!=self.origin:
                    raise ValueError("Station start pose changed")
            return super().state(line,row,now,char)
        self.seq+=1
        if self.received!=len(self.steps) or not self.steps or fields[3]!=("MOVING" if self.pending else "ACTIVE"):
            raise ValueError("Incomplete route or unexpected controller mode")
        self.record(dict(seq=self.seq,phase="ROUTE",tcp_base_m_xyzw=[*tcp.position,*tcp.rotation],
                         completed_steps=self.finished,time=now))
        if self.pending:
            return self._route_heartbeat(tcp)
        previous=self.steps[self.finished-1][1] if self.finished else self.locked
        if not near(tcp,previous,.002,.25):
            raise ValueError("Route position or orientation not verified")
        if self.finished==len(self.steps):
            return self.terminal(tcp,now)
        if self.initial and self.poses.stack9 and self.origin=="measured":
            # Only ACTIVE feedback can advance an envelope. DONE for the
            # preceding step requires the guest's full stationary window.
            # Reuse the synchronized TCP, never regenerate a command from it.
            sample=self.state_joint_sample
            if not sample or sample["seq"]!=self.seq:
                raise ValueError("Missing synchronized Home leg feedback")
            kind,goal=self.steps[self.finished]
            measured=sample["tcp_base_m_xyzw"]
            if self.settled_posture and kind=="TURN" and self.finished:
                midpoint=_turn_midpoint(self.poses,self.locked,self.open_at_home)
                if near(previous,RigidTransform(previous.position,midpoint.rotation),1.e-9,1.e-5):
                    check_home_approach(RigidTransform(measured[:3],measured[3:]),self.poses.home,
                                        "second Home turn group")
            if self.open_at_home and self.finished==0:
                if self.arm_review is None:
                    raise ValueError("Missing Home arm verifier")
                if not self.arm_review.poll(self,sample,v,now):
                    return self._route_heartbeat(tcp)
            plan=self.entry_checks["locked"]
            lifting=self.steps[0][0]=="UP"
            if lifting and self.finished==0:
                # The launch check already covers both estimates for this frame.
                from holosync.home_recovery_geometry import check_lift_start
                check_lift_start(self.locked, RigidTransform(measured[:3],measured[3:]), tcp, plan)
            if lifting and self.finished==1:
                # The guest holds the last target until the next ROUTE_STEP.
                # Use this fresh pair, never the nominal endpoint alone.
                audit=_lift_clearance(self.locked,previous,plan,measured,v)
                self.entry_checks["after_up"]=audit
                self.record(dict(phase="HOME_UP_VERIFIED",seq=self.seq,guest_ns=sample["guest_ns"],**audit))
                if plan["vertical_exit"]:
                    self.emit(f"UP VERIFIED | minimum remaining model clearance "
                              f"{audit['min_stack_clearance_mm']:.1f} mm | continuing to Home")
            tcp_m,flange_m=_entry_envelope(measured[:3],flange.position,previous,kind,goal)
            self.record(dict(phase="HOME_LEG",seq=self.seq,guest_ns=sample["guest_ns"],
                             step=self.finished+1,kind=kind,tcp_base_m_xyzw=measured,
                             flange_base_m_xyzw=v,tcp_bound_mm=1000*tcp_m,flange_bound_mm=1000*flange_m))
        self.requested,self.pending="ROUTE_STEP",self.seq
        self.prompt=False
        if self.open_at_home and self.origin=="measured" and self.finished==0:
            return f"ROUTE_STEP {self.seq} ARM_OK {self.reference['sample_seq']}"
        return f"ROUTE_STEP {self.seq}"


def verified_route(receipt, folder, p, to_work):
    """Only accept the current route's actual, stopped terminal packet."""
    name = "work-entry" if to_work else "station-home"
    end = p.work if to_work else p.home
    initial=isinstance(receipt,dict) and receipt.get("manual_entry") is True
    if initial and (to_work or receipt.get("scope") not in ("home","stack","cycle","single")
                    or receipt.get("rdk_segment",1)!=1):
        return False
    if (not isinstance(receipt,dict) or receipt.get("home_profile")!=name
            or receipt.get("guest_feature")!=(STATION_START_FEATURE if initial else
                                              WORK_ENTRY_FEATURE if to_work else STATION_HOME_FEATURE)
            or receipt.get("status")!="STOP_CONFIRMED" or receipt.get("exit_code")!=0
            or receipt.get("phase")!="COMPLETE" or receipt.get("complete") is not True
            or receipt.get("authorized") is not True
            or receipt.get("target_tcp_base_m_xyzw")!=[*end.position,*end.rotation]
            or receipt.get("home_stage_folder")!=str(Path(folder).resolve())
            or not receipt.get("steps")
            or len(receipt["steps"])!=receipt.get("completed_steps")
            or receipt.get("controller_status_before_stop") or receipt.get("following_fault")
            or receipt.get("origin") not in (("home",) if to_work else ("home","work","low","measured"))):
        return False
    sample=receipt.get("home_joint_sample") or {}
    opens=receipt.get("open_at_home",False)
    if not isinstance(opens,bool):
        return False
    if opens and (not p.stack9 or not initial or receipt.get("scope")!="stack"
                  or receipt["origin"] not in ("home","measured")):
        return False
    idle=receipt.get("idle_home_verification")
    if idle is not None:
        if (not isinstance(idle,dict) or to_work or receipt.get("scope")!="stack"
                or receipt.get("origin")!="home"
                or receipt.get("steps")!=["VERIFY_HOME"] or receipt.get("start_confirmed") is not False
                or receipt.get("mode_switch_ms") is not None or receipt.get("reference") is not None
                or receipt.get("enable_requested")!=receipt.get("enable_confirmed")
                or idle.get("stable_frames")!=7 or not .15<=idle.get("stable_span_s",0)<=1.
                or not isinstance(idle.get("ack_seq"),int) or idle["ack_seq"]<1
                or idle.get("final_seq")!=idle["ack_seq"]+7 or sample.get("seq")!=idle["final_seq"]):
            return False
    else:
        expected_pairs=_ENTRY_PAIRS if opens and receipt["origin"]=="measured" else _SETTLE_PAIRS
        if (receipt.get("start_confirmed") is not True or receipt.get("start_checks")!=3
                or not isinstance(receipt.get("mode_switch_ms"),int)
                or not 0<=receipt["mode_switch_ms"]<5000 or receipt.get("settle_frames")!=expected_pairs):
            return False
        try:
            values=receipt["reference"]["tcp_m_xyzw"]
            if len(values)!=7 or not all(map(math.isfinite,values)) or abs(math.hypot(*values[3:])-1.)>.001:
                return False
            locked=RigidTransform(values[:3],values[3:])
            measured=receipt["origin"]=="measured"
            if measured:
                if not initial:
                    return False
                from holosync.home_recovery_geometry import check_entry_path
                checks=receipt.get("entry_checks")
                steps=route(p,locked,False,measured=True,open_at_home=opens)
                if (not isinstance(checks,dict) or not checks.get("preview") or not checks.get("before_smooth")
                        or receipt.get("enable_requested")!=receipt.get("enable_confirmed")
                        or (receipt.get("enable_requested") and not checks.get("before_enable"))
                        or checks.get("locked")!=check_entry_path(locked,steps,stack9=p.stack9,open_at_home=opens,
                                                                 manual_stack_start=opens)
                        or any(any(seg["kind"]=="VIA_WORK" for seg in checks[stage]["segments"])
                               != any(k=="VIA_WORK" for k,_ in steps)
                               for stage in ("preview","before_smooth"))):
                    return False
                if receipt.get("enable_requested"):
                    inspection=checks["before_enable"]
                    if (inspection!=checks.get("inspection") or "segments" in inspection or
                            inspection["via_work"]!=any(k=="VIA_WORK" for k,_ in steps) or
                            (checks["locked"]["vertical_exit"] and not inspection["vertical_exit"]) or
                            (checks["locked"]["inspected_layers"] is not None and
                             checks["locked"]["inspected_layers"]!=inspection["inspected_layers"])):
                        return False
                if opens:
                    from tools.stack9_home_review import verify_receipt
                    verify_receipt(receipt["reference"],steps,checks)
                if _turn_midpoint(p,locked,opens) is not None:
                    key=_review_id(locked) or _LIVE_START
                    if (key!=checks["reviewed_posture"] or
                            checks["settled_sample"]["seq"]>=checks["reviewed_start"]["seq"]):
                        return False
                    _check_reviewed_sample(checks["settled_sample"],key)
                    settled=checks["settled_sample"]["tcp_base_m_xyzw"]
                    if _turn_midpoint(p,RigidTransform(settled[:3],settled[3:]),opens) is None:
                        return False
                if p.stack9 and steps[0][0]=="UP":
                    plan=checks["locked"]
                    if plan["vertical_exit"] and (receipt.get("scope")!="stack" or not checks["preview"].get("vertical_exit")):
                        return False
                    for stage in ("before_enable","before_smooth","locked"):
                        layers=checks.get(stage,{}).get("inspected_layers")
                        if layers is not None and (not opens or layers!=checks["preview"].get("inspected_layers")):
                            return False
                    after=checks.get("after_up")
                    if (not isinstance(after,dict) or after!=_lift_clearance(
                            locked,steps[0][1],plan,after["tcp_base_m_xyzw"],after["flange_base_m_xyzw"])):
                        return False
            elif origin(p,locked,to_work)!=receipt["origin"]:
                return False
            else:
                steps=route(p,locked,to_work)
            if receipt["steps"]!=[k for k,_ in steps]:
                return False
        except (ValueError,TypeError,KeyError):
            return False
    v=sample.get("tcp_base_m_xyzw") or []
    q=sample.get("q_rad") or []
    return (len(v)==7 and len(q)==7 and all(map(math.isfinite,[*v,*q]))
            and abs(math.hypot(*v[3:])-1.)<1e-3 and near(RigidTransform(v[:3],v[3:]),end,.002,.25))


def entry_stop_detail(result, p):
    """Show uncertain stops first. Never diagnose a later failure from a preflight sample."""
    if result.get("status")=="STOP_UNCONFIRMED":
        return ("STOP_UNCONFIRMED | Keep clear. Verify standstill and drive state locally before "
                "any further operation. | "+str(result.get("stop_reason") or "See home/result.json"))
    if (result.get("stop_reason")=="PK ERROR entry_reviewed_joint_mismatch"
            and result.get("open_at_home") is True):
        return ("Two-stage Home start differs from the recorded or stationary seven-axis reference "
                "(0.25 deg per joint). Check the actual arm configuration.")
    if (result.get("stop_reason")=="PK ERROR entry_turn_class_changed"
            and result.get("open_at_home") is True):
        return "Initial Home turn changed groups at the 15 deg boundary. Review fresh stable feedback."
    if (result.get("stop_reason")=="PK ERROR entry_outside_overhead_envelope"
            and result.get("open_at_home") is True and result.get("enable_requested") is True
            and (result.get("entry_checks") or {}).get("before_enable",{}).get("turn_deg",0)>MAX_HOME_TURN_DEG):
        return ("Two-stage Home could not verify the start after brake release. "
                "Check settled TCP, direct distance <= 550 mm, total angle <= 30 deg, "
                "and whether the start changed groups or posture references.")
    sample = result.get("last_start_pose") or {}
    if (result.get("stop_reason") != "PK ERROR entry_outside_overhead_envelope"
            or result.get("status") != "NOT_STARTED" or result.get("start_confirmed") is not False
            or sample.get("event") != "ROUTE_PREFLIGHT" or sample.get("origin") != "measured"):
        return None
    try:
        v = sample["tcp_m_xyzw"]
        if len(v)!=7 or not all(map(math.isfinite,v)) or abs(math.hypot(*v[3:])-1.)>.001:
            return None
        tcp = RigidTransform(v[:3],v[3:])
    except (TypeError,KeyError,ValueError):
        return None
    try:
        measured_entry(p,tcp,"start preflight",open_at_home=result.get("open_at_home") is True)
    except ValueError as exc:
        return str(exc)
    return None


def recorded_home_delta(record):
    """Display only. A stationary TCP read is never a clearance check or START."""
    from holosync.rizon_sampling import summarize
    from holosync.stack9_station_profile import LAYOUT, survey_for
    from holosync.station_init import DEFAULT_STATION, read_json
    robot = read_json(DEFAULT_STATION)["robot"]["configured_tcp"]
    if (record["source"]!="rdk" or record["robot_serial"]!=robot["robot_serial"]
            or record["tool_id"]!=robot["tool_id"]):
        return None
    layout = read_json(LAYOUT)
    survey_for(layout)
    home = RigidTransform(**layout["observation_home_base_m"])
    expected = RigidTransform(np.asarray(robot["position_mm"])*.001,robot["rotation_xyzw"])
    offset = RigidTransform(**record["T_flange_tcp"])
    if not near(expected,offset,.0001,.05):
        return "Stack9 Home comparison unavailable | tool offset differs"
    pose,_ = summarize([s["T_base_tcp"] for s in record["samples"]])
    tcp = RigidTransform(**pose)
    return (f"Stack9 Home | distance {1000*math.dist(tcp.position,home.position):.2f} mm | "
            f"orientation {angle(tcp,home):.3f} deg | direct start up to {MAX_DIRECT_START_DEG:g} deg, "
            f"per group {MAX_HOME_TURN_DEG:g} deg max, step <= {TURN_STEP_DEG:g} deg | pose only")


def run_route(folder, *, to_work=False, allow_enable=False, authorized=False, scope="home", initial=None):
    """The caller holds the station lock. No motion after an unclean stop."""
    from tools.rizon_inward import station
    ref,_ = station()
    p=session_poses()
    name="work-entry" if to_work else "station-home"
    if initial is None:
        initial=not (to_work or authorized)
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    with MotionAudit(folder) as log, MotionStateLog(folder/"states.jsonl") as record, \
            console_keys(single_press=True) as key:
        log.prepare("console.log","startup_poses.jsonl","host-timing.jsonl")
        def emit(msg):
            log.line("console.log",msg)
            if not msg.startswith(("PK ","REQUEST ","Trial complete","STOP requested. Trial complete")) or msg.startswith("PK ERROR"):
                print(msg,flush=True)
        op=RouteOperator(ref,p,emit,record,
                         to_work=to_work,allow_enable=allow_enable,authorized=authorized,scope=scope,initial=initial)
        def record_trace(row):
            v=row.get("tcp_m_xyzw")
            if row.get("event")=="HOME_UP_XY_LIMIT" and v and op.locked is not None:
                row=dict(row,xy_mm=1000*math.dist(v[:2],op.locked.position[:2]),limit_mm=6.)
                emit(f"HOME UP | RDK TCP XY {row['xy_mm']:.4f} mm reached 6 mm limit")
            if v and row.get("event") in ("ROUTE_PREFLIGHT","ROUTE_SETTLED","PRE_SWITCH","VERIFY_HOME",
                                          "SWITCH_SAMPLE","ROUTE_REJECT","LOCKED"):
                pose=RigidTransform(v[:3],v[3:])
                source=op.origin or ("home" if to_work else min(
                    ("home","low","work"),key=lambda k:math.dist(getattr(p,k).position,pose.position)))
                if initial and op.origin is None and not near(pose,getattr(p,source),.002,.25 if source=="home" else .35):
                    source="measured"
                row=dict(row,**start_error(p,pose,source))
                op.last_trace=row
            log.jsonl("startup_poses.jsonl",row)
        op.record_trace=record_trace
        op.wrench_path=folder/"wrench.jsonl"
        print("WORK ENTRY | empty tool" if to_work else "STATION HOME | empty tool",flush=True)
        command=LAUNCH+("station-start" if initial else name)+(" --enable" if allow_enable else "")
        if op.open_at_home:
            from tools.stack9_home_review import HomeArmReview
            op.arm_review=HomeArmReview()
        try:
            result=run_session(stack9_link.session_command(command,guest_address,ssh_command),op,lambda _:None,key,emit)
        finally:
            if op.arm_review is not None:
                op.arm_review.close()
    goal=op.trial.home
    result.update(mode="station-route",scope=scope,home_profile=name,origin=op.origin,open_at_home=op.open_at_home,
                  manual_entry=initial,entry_checks=op.entry_checks,
                  settle_frames=len(op.stable) if op.mode_switch_ms is not None else 0,
                  settle_resets=op.settle_resets,
                  authorized=op.authorized,home_stage_folder=str(folder.resolve()),
                  target_tcp_base_m_xyzw=[*goal.position,*goal.rotation],
                  completed_steps=op.finished,steps=[kind for kind,_ in op.steps])
    if op.idle_receipt is not None:
        result.update(idle_home_verification=op.idle_receipt,steps=["VERIFY_HOME"],completed_steps=1)
    if op.enable_requested:
        result["enable_recheck"]=op.enable_recheck
    if op.last_trace is not None:
        result["last_start_pose"]=op.last_trace
    result["complete"]=verified_route(result,folder,p,to_work)
    result["stack9_authorized"]=bool(scope=="stack" and result["complete"]
                                     and not getattr(stack9_link.current(),"home_only",False))
    if p.stack9 and initial and not to_work and not result["complete"]:
        detail = entry_stop_detail(result,p)
        if detail:
            result["entry_diagnostic"] = detail
    write_json(folder/"result.json",result)
    if not result["complete"]:
        print(f"ROUTE STOP | {result.get('stop_reason') or result['status']} | {folder}",flush=True)
        if op.last_trace and op.last_trace.get("origin")=="measured":
            limit="600 mm per leg" if p.stack9 else "600 mm overall"
            print(f"Measured start | to Home {op.last_trace['home_distance_mm']:.2f} mm, "
                  f"{op.last_trace['home_turn_deg']:.3f} deg | to work {op.last_trace['work_distance_mm']:.2f} mm, "
                  f"{op.last_trace['work_turn_deg']:.3f} deg | max leg 550 mm, TCP/flange envelope {limit}")
        elif op.last_trace and op.last_trace["event"] in ("SWITCH_SAMPLE","ROUTE_REJECT","LOCKED","ROUTE_PREFLIGHT"):
            r=op.last_trace
            print(f"Last {r['event']} vs {r['origin']} | {r['position_error_mm']:.3f} mm, "
                  f"{r['rotation_error_deg']:.4f} deg | limits 2 mm, {r['rotation_limit_deg']} deg",flush=True)
    return result
