"""RDK-only approach to Home followed by a fresh optical handoff to the A/B/C cycle."""
from collections import deque
import math

import numpy as np

from holosync.spatial import RigidTransform
from holosync.rizon_home import PICK_BASE_RADIUS_MM
from holosync.rizon_model import model_report
from tools.rizon_three_pick import Operator, STACK9_HOME_FEATURE, STACK9_SPEED_NOTICE


def angle(a, b):
    return math.degrees(2*math.acos(min(1., abs(np.dot(a.rotation,b.rotation)))))


def near(a, b, metres, degrees):
    return math.dist(a.position,b.position) <= metres and angle(a,b) <= degrees


MAX_HOME_LEG_M = .550
MAX_HOME_TURN_DEG = 15.


def check_home_approach(tcp, home, mode):
    """Validate the measured start for the straight line, followed by the turn at Home."""
    radius_mm = 1000. * math.hypot(*tcp.position)
    if radius_mm > PICK_BASE_RADIUS_MM:
        raise ValueError("Current TCP outside straight-line overhead entry limits: "
                         f"base radius {radius_mm:.2f} mm > {PICK_BASE_RADIUS_MM:g} mm")
    travel_mm = 1000. * math.dist(tcp.position, home.position)
    if travel_mm > 1000.*MAX_HOME_LEG_M:
        raise ValueError("Current TCP outside straight-line overhead entry limits: "
                         f"travel to Home {travel_mm:.2f} mm > 550 mm")
    turn_deg = angle(tcp, home)
    # acos(dot) can report 15.000000000000025 for exactly 15 degrees.
    if turn_deg > MAX_HOME_TURN_DEG + 1.e-10:
        raise ValueError(f"Current TCP outside straight-line overhead entry limits during {mode}: "
                         f"orientation {turn_deg:.3f} deg from Home exceeds {MAX_HOME_TURN_DEG:g} deg")
    return travel_mm, turn_deg


class HomeFirstOperator(Operator):
    guest_feature = "HOME_FIRST_V2"

    def __init__(self, *args, home_only=False, for_stack9=False, **kwargs):
        super().__init__(*args, **kwargs)
        if for_stack9 and not home_only:
            raise ValueError("Stack9 starts with a Home-only motion stage")
        self.home_only = home_only
        self.for_stack9 = for_stack9
        if for_stack9:
            self.guest_feature = STACK9_HOME_FEATURE
        self.entry = "CONFIRM"
        self.preview = None
        self.enable_origin = None
        self.recheck_deadline = None
        self.enable_recheck = None
        self.guest_home = False
        self.authorized = False
        self.requested = None
        self.turns = 0
        self.arrived_at = None
        self.samples = deque(maxlen=7)
        self.optical_evidence = None

    def controller_stop_context(self):
        context = super().controller_stop_context()
        if self.entry is not None:
            context.update(phase="HOME_ENTRY_"+self.entry, pending_command=self.requested,
                           home_turn_count=self.turns)
        return context

    def home_goal(self, line):
        values = [float(x) for x in line.split()[2].split(",")]
        if self.seq or self.guest_home or len(values)!=7 or not np.allclose(
                values, (*self.trial.home.position,*self.trial.home.rotation), rtol=0,atol=1e-10):
            if self.for_stack9:
                raise ValueError("Guest Home differs from the Stack9 overhead Home target")
            raise ValueError("Guest Home differs from the station Home file")
        self.guest_home = True

    def request(self, name):
        if self.home_only and name not in ("ENABLE","SMOOTH","ENTRY_LINE","ENTRY_TURN"):
            raise ValueError("Unexpected request in Home-only session")
        self.requested,self.pending = name,self.seq
        self.prompt,self.typed = False,""
        return f"{name} {self.seq}"

    def lock_reference(self, line):
        super().lock_reference(line)
        v=self.reference["tcp_m_xyzw"]
        locked = RigidTransform(v[:3],v[3:])
        if not near(locked,self.preview,.002,1.):
            raise ValueError("Locked TCP moved from authorized start")
        if self.enable_origin is not None:
            self.check_release_pose(locked,"locked reference")

    def check_approach(self, tcp, mode):
        return check_home_approach(tcp, self.trial.home, mode)

    def check_release_pose(self, tcp, mode):
        travel, turn = self.check_approach(tcp, mode)
        shift = 1000.*math.dist(tcp.position, self.enable_origin.position)
        rotation = angle(tcp, self.enable_origin)
        if shift > 5. or rotation > 1.:
            raise ValueError(f"TCP moved beyond the authorized Home start during {mode}: "
                             f"{shift:.3f} mm, {rotation:.3f} deg (limits 5 mm, 1 deg)")
        return travel, turn, shift, rotation

    def release_feedback(self, tcp, flange, mode, now):
        # The Ubuntu handshake checks measured velocity and both controller
        # states. Build an independent, new pose window only AFTER its ACK.
        expected = "ENABLING" if self.entry == "SETTLING" else "IDLE"
        if mode != expected or not self.authorized or not self.enable_requested:
            raise ValueError(f"Unexpected Home entry mode {mode}, expected {expected}")
        travel, turn, shift, rotation = self.check_release_pose(tcp,mode)
        self.enable_recheck.update(last_shift_mm=shift, last_shift_deg=rotation)
        if self.entry == "SETTLING":
            self.enable_recheck["enabling_frames"] += 1
            return f"PONG {self.seq}"
        if not self.enable_confirmed or now >= self.recheck_deadline:
            raise ValueError("Home recheck did not stabilize after drive enable")
        if self.history and (now-self.history[-1][0] > .12 or now <= self.history[-1][0]
                             or any(not near(tcp,p,.00065,.25) for _,p in self.history)):
            self.history.clear()
        self.history.append((now,tcp))
        if len(self.history)<7 or now-self.history[0][0]<.15:
            return f"PONG {self.seq}"
        self.enable_recheck.update(verified=True, stable_frames=len(self.history),
                                   stable_span_s=now-self.history[0][0],
                                   verified_tcp_m_xyzw=[*tcp.position,*tcp.rotation],
                                   line_mm=travel, turn_deg=turn)
        self.emit(f"HOME RECHECK | TCP shift {shift:.2f} mm, {rotation:.2f} deg | "
                  f"target distance {travel:.1f} mm, rotation {turn:.2f} deg. Continuing under the original START.")
        self.preview, self.pre_start = tcp, flange
        self.entry = "CONFIRM"
        return self.request("SMOOTH")

    def done(self, line, now):
        if self.entry is None:
            return super().done(line,now)
        fields=line.split()
        op = "START" if self.requested=="SMOOTH" else self.requested
        if not self.pending or fields!=["PK","DONE",str(self.pending),op]:
            raise ValueError("Unexpected Home entry acknowledgement")
        if op=="ENABLE":
            if self.for_stack9:
                if self.entry!="SETTLING" or not self.enable_recheck["enabling_frames"]:
                    raise ValueError("Missing Stack9 enable feedback")
                self.entry = "RECHECK"
                self.recheck_deadline = now+3.
            self.enable_confirmed=True
            self.history.clear()
        elif op=="START":
            if not self.reference or self.reference["sample_seq"]!=self.seq or self.start_checks!=3:
                raise ValueError("Missing verified TCP reference")
            self.start_confirmed,self.switch_at,self.entry=True,None,"LINE"
        elif op in ("ENTRY_LINE","ENTRY_TURN"):
            self.entry="TURN"
        elif op=="ENTRY_LOCK":
            if self.optical_evidence is None or self.trial.control_anchor is None:
                raise ValueError("Missing optical handoff")
            self.entry=None
            self.trial.phase="POWER"
            self.history.clear()
            self.emit("EE LOCKED AT HOME | Continuing A/B/C under the original START.")
        else:
            raise ValueError("Unknown Home entry acknowledgement")
        self.requested=self.pending=None
        self.emit(line)

    def optical_ready(self, row, flange, now):
        if now-self.arrived_at>30.:
            raise ValueError("Rizon4_EE did not stabilize within 30 s at Home")
        try:
            if not row or row.get("host_receive_perf_s",0.) < self.arrived_at:
                raise ValueError("waiting for a post-arrival observation")
            if row.get("exposure_perf_s") is not None and row["exposure_perf_s"] < self.arrived_at:
                raise ValueError("waiting for a post-arrival exposure")
            if (self.samples and row.get("frame")==self.last_frame and
                    row.get("tracking_epoch")==self.epoch and row.get("pose") and
                    now-self.samples[-1][0]<=.1):
                return False
            self.check_frame(row,now,"HOME")
            state=self.trial.observe(row,flange,now)
            measured=RigidTransform(**row["pose"])
            if self.samples and (now-self.samples[-1][0]>.12 or
                                 any(not near(measured,p,.002,.35) for _,p in self.samples)):
                self.samples.clear()
            self.samples.append((now,measured))
            if len(self.samples)<7 or now-self.samples[0][0]<.15:
                return False
            evidence=model_report(self.trial.ref,row)
            self.trial.anchor_from_observation()
            self.optical_evidence=dict(model=evidence,frame=row["frame"],epoch=self.epoch,
                                       time=now,disagreement_mm=state["discrepancy"])
            return True
        except (ValueError,KeyError,TypeError,ArithmeticError) as exc:
            self.samples.clear()
            if now-self.lock_notice>=2.:
                self.emit(f"WAIT EE AT HOME | {exc}")
                self.lock_notice=now
            return False

    def state(self,line,row,now,char=""):
        if self.entry is None:
            return super().state(line,row,now,char)
        parts=line.split()
        if not self.guest_home or len(parts)!=11 or int(parts[2])!=self.seq+1:
            raise ValueError("Unverified Home or invalid state sequence")
        self.seq+=1
        mode=parts[3]
        v=list(map(float,parts[4:]))
        if not all(map(math.isfinite,v)) or abs(math.hypot(*v[3:])-1)>.001:
            raise ValueError("Invalid measured flange")
        flange=RigidTransform(v[:3],v[3:])
        tcp=flange.compose(self.trial.tool)
        home=self.trial.home
        sample = getattr(self,"state_joint_sample",None)
        self.record(dict(seq=self.seq,time=now,mode=mode,phase="HOME_ENTRY_"+self.entry,flange=v,
                         tcp_base_m_xyzw=[*tcp.position,*tcp.rotation],control_source="rdk_home_entry",
                         **({"joint_sample": sample} if sample is not None else {})))
        pong=f"PONG {self.seq}"
        if self.entry in ("SETTLING","RECHECK"):
            return self.release_feedback(tcp,v,mode,now)
        if self.entry=="CONFIRM":
            expected=("ENABLING" if self.requested=="ENABLE" else "STARTING" if self.requested=="SMOOTH"
                      else "DISABLED" if mode=="DISABLED" and self.allow_enable and not self.enable_confirmed else "IDLE")
            if mode!=expected or (mode=="STARTING" and self.switch_at is None):
                raise ValueError(f"Unexpected Home entry mode {mode}")
            travel_mm, turn_deg = self.check_approach(tcp, mode)
            if self.preview and not near(tcp,self.preview,.002 if mode=="STARTING" else .00065,
                                         1. if mode=="STARTING" else .25):
                raise ValueError("Pose changed since the Home route was displayed")
            if mode=="STARTING":
                if self.enable_origin is not None:
                    self.check_release_pose(tcp,mode)
                if not self.start_checks:
                    self.first_starting=v
                self.start_checks+=1
            if self.pending:
                return pong
            self.history.append((now,tcp))
            if len(self.history)<7 or now-self.history[0][0]<.15 or any(
                    not near(tcp,p,.00065,.25) for _,p in self.history):
                return pong
            if not self.authorized:
                if not self.prompt:
                    self.preview=tcp
                    if hasattr(self, "describe_route"):
                        self.emit(self.describe_route(tcp,mode))
                        self.prompt=True
                        return pong
                    self.emit(f"RDK TCP base mm {np.round(np.array(tcp.position)*1000,1)} -> "
                              f"Home {np.round(np.array(home.position)*1000,1)} | "
                              f"line {travel_mm:.1f} mm, then turn {turn_deg:.2f} deg at TCP. "
                              "Verify empty tool and both sweeps.")
                    self.emit(f"TCP base Z {1000*tcp.position[2]:.3f} mm -> Home Z {1000*home.position[2]:.3f} mm")
                    if self.for_stack9:
                        self.emit(STACK9_SPEED_NOTICE)
                        self.emit("Confirm empty jaws, both Home sweeps, clear pick/place corridors "
                                  "and local stop access throughout this run.")
                        if self.allow_enable:
                            self.emit("Stack9 | --enable permits brake release if needed. "
                                      "Type only START at this prompt. ENABLE cancels startup.")
                        if mode=="DISABLED":
                            self.emit("Brake release | Speed is recorded only until the first operational sample. "
                                      "Speed limits resume on that sample.")
                            self.emit("Check clearance for up to 5 mm / 1 deg of start shift after brake release. "
                                      "No automatic obstacle detection.")
                        scope = ("Home travel followed by the three-camera inventory and "
                                 "automatic Stack9 picks, placements and gripper IO for this run.")
                    elif self.home_only:
                        scope = "Home travel and stop at Home."
                    else:
                        scope = "Home travel, optical lock, gripper IO and A/B/C."
                    self.emit("START + Enter authorizes " + ("drive enable, " if mode=="DISABLED" else "") + scope)
                    self.prompt=True
                    return pong
                if char not in ("\r","\n") or self.typed!="START":
                    return pong
                self.authorized=True
            if mode=="DISABLED":
                if self.enable_requested:
                    raise ValueError("Drive enable already requested")
                self.enable_requested=True
                if self.for_stack9:
                    self.enable_origin = self.preview
                    self.entry = "SETTLING"
                    self.history.clear()
                    self.enable_recheck = dict(verified=False, enabling_frames=0,
                        displayed_tcp_m_xyzw=[*self.preview.position,*self.preview.rotation])
                    self.emit("DRIVE ENABLE | Waiting for stationary feedback before Home. Esc or Ctrl+C stops.")
                return self.request("ENABLE")
            self.pre_start=v
            return self.request("SMOOTH")
        if mode!=("MOVING" if self.pending else "ACTIVE"):
            raise ValueError(f"Unexpected motion state {mode}")
        if self.pending:
            return pong
        if self.entry=="LINE":
            if self.enable_origin is not None:
                self.check_release_pose(tcp,"before Home translation")
            self.emit("HOME LINE | Translating at fixed TCP orientation")
            return self.request("ENTRY_LINE")
        if math.dist(tcp.position,home.position)>.002:
            raise ValueError("Home XYZ outside 2 mm")
        if self.entry=="TURN":
            if angle(tcp,home)>.25:
                self.turns+=1
                if self.turns>7:
                    raise ValueError("Home rotation did not converge")
                self.emit("HOME TURN | Rotating about TCP at Home XYZ")
                return self.request("ENTRY_TURN")
            if self.home_only:
                self.trial.phase="COMPLETE"
                self.emit(f"HOME REACHED | base TCP error {1000*math.dist(tcp.position,home.position):.3f} mm, "
                          f"{angle(tcp,home):.3f} deg | stopping")
                return "STOP"
            self.entry,self.arrived_at="OPTICAL",now
            self.emit("WAIT EE AT HOME | Holding Home for stable Rizon4_EE")
        if not near(tcp,home,.002,.35):
            raise ValueError("Home pose not maintained while waiting for Motive")
        if self.optical_ready(row,flange,now):
            return self.request("ENTRY_LOCK")
        return pong
