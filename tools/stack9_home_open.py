"""One idle gripper opening after this batch's verified first return to Home."""
import math
from pathlib import Path

from holosync.home_recovery_geometry import check_home_open
from holosync.spatial import RigidTransform
from holosync.station_init import write_json
from holosync.stack9_state_log import MotionAudit
from tools import stack9_link
from tools.rizon_home_first import near
from tools.rizon_inward import InwardTrial, station
from tools.rizon_session import console_keys
from tools.rizon_three_pick import Operator, run_session
from tools.rizon_vm import guest_address, ssh_command


class HomeOpen(Operator):
    guest_feature = stack9_link.OPEN_FEATURE
    commands = ("HOME_POWER", "HOME_OPEN")

    def __init__(self, trial, emit, record, trace):
        super().__init__(trial, emit, record, record_trace=trace)
        self.trial.phase = "IDLE_HOME_OPEN"
        self.acknowledged = []
        self.target_seen = False
        self.first = self.last_ns = None
        self.clearance_mm = None

    def home_goal(self, line):
        v = list(map(float, line.split()[2].split(",")))
        if (self.target_seen or self.seq or len(v)!=7 or not all(map(math.isfinite,v))
                or math.dist(v, (*self.trial.home.position,*self.trial.home.rotation))>1.e-9):
            raise ValueError("Incorrect idle opening destination")
        self.target_seen = True

    def state(self, line, row, now, char=""):
        fields = line.split()
        sample = self.state_joint_sample
        if (not self.target_seen or len(fields)!=11 or fields[:4]!=["PK","STATE",str(self.seq+1),"IDLE"]
                or self.pending or not sample or sample["seq"]!=self.seq+1):
            raise ValueError("Opening requires current idle Home feedback and ordered acknowledgements")
        self.seq += 1
        stamp = sample["guest_ns"]
        v = list(map(float, fields[4:]))
        flange = RigidTransform(v[:3],v[3:])
        u = sample["tcp_base_m_xyzw"]
        tcp = RigidTransform(u[:3],u[3:])
        check = check_home_open(tcp, flange.compose(self.trial.tool))
        if self.first is None:
            self.first = (stamp,tcp,flange)
        first, ref_tcp, ref_flange = self.first
        if ((self.last_ns is not None and not 0 < stamp-self.last_ns <= 120_000_000)
                or not near(tcp,ref_tcp,.00065,.25) or not near(flange,ref_flange,.00065,.25)):
            raise ValueError("Stale or unstable feedback during idle opening")
        self.last_ns = stamp
        gap = check["min_stack_clearance_mm"]
        self.clearance_mm = gap if self.clearance_mm is None else min(self.clearance_mm, gap)
        self.record(dict(phase=self.trial.phase, seq=self.seq, joint_sample=sample,
                         flange_base_m_xyzw=v, clearance_mm=gap))
        if self.seq<10 or stamp-first<150_000_000 or now<self.blocked_until:
            return f"PONG {self.seq}"
        if len(self.acknowledged)==len(self.commands):
            self.trial.phase="COMPLETE"
            return "STOP"
        self.expected = self.commands[len(self.acknowledged)]
        self.pending = self.seq
        return f"{self.expected} {self.seq}"

    def done(self, line, now):
        if not self.pending or line!=f"PK DONE {self.pending} {self.expected}":
            raise ValueError("Missing, repeated or incorrect Home gripper acknowledgement")
        self.emit(line)
        self.acknowledged.append(self.expected)
        self.pending = self.expected = None
        self.blocked_until = now + .5


def open_after_home(folder, home, profile):
    """Refuse a standalone command, an old receipt or a second attempt."""
    from tools.rizon_station_route import verified_route
    link = stack9_link.current()
    folder = Path(folder).resolve()
    stack9_link.require_stopped()
    if (not link or not link.open_at_home or link.folder.resolve()!=folder
            or link.number!=1 or link.part!="station-start" or link.expected!={"station-open"}
            or not home.get("stack9_authorized") or not home.get("open_at_home")
            or home.get("rdk_link")!=stack9_link.VERSION or home.get("rdk_segment")!=1
            or home.get("rdk_segment_kind")!="station-start"
            or not verified_route(home,folder/"home",profile,False)
            or home["home_joint_sample"]["guest_ns"]!=link.last_joint_ns):
        raise ValueError("Opening requires the just-completed Stack9 Home return")
    path = folder/"home_open"
    path.mkdir()
    ref,_ = station()
    with console_keys(single_press=True) as key, MotionAudit(path) as log:
        log.prepare("console.log","states.jsonl","trace.jsonl","host-timing.jsonl")
        def emit(text):
            log.line("console.log",text)
            if text.startswith(("PK ERROR","STOP UNCONFIRMED","Controller ")):
                print(text,flush=True)
        op = HomeOpen(InwardTrial(ref,profile.home),emit,
                      lambda r: log.jsonl("states.jsonl",r),
                      lambda r: log.jsonl("trace.jsonl",r))
        op.wrench_path = path/"wrench.jsonl"
        print("HOME STOPPED | Checking idle feedback before opening empty gripper.",flush=True)
        command=stack9_link.session_command(stack9_link.LAUNCH+"station-open",guest_address,ssh_command)
        result=run_session(command,op,lambda _:None,key,emit)
    result.update(mode="station-open",min_stack_clearance_mm=op.clearance_mm)
    write_json(path/"result.json",result)
    if not result["complete"]:
        raise ValueError(f"Home opening incomplete ({result['stop_reason'] or result['status']}). "
                         "Check gripper locally. No retry or motion.")
    stack9_link.require_stopped()
    print("HOME OPEN | DO1 HIGH, DO8 LOW acknowledged. No jaw position feedback.",flush=True)
    return result
