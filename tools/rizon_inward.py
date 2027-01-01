"""Station01 one-shot radial TCP translation, with no gripper or return command."""
import argparse
from collections import deque
from contextlib import nullcontext
from datetime import datetime
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from holosync.rizon_home_config import load_home
from holosync.spatial import RigidTransform
from holosync.station_init import DEFAULT_STATION, read_json, station_edit
from tools.rizon_three_pick import LAUNCH, Operator, run_session
from tools.rizon_session import console_keys
from tools.rizon_vm import guest_address, ssh_command


def station():
    cfg = read_json(DEFAULT_STATION)["robot"]["configured_tcp"]
    ref = dict(kind="configured_tcp", robot_serial=cfg["robot_serial"], tool_id=cfg["tool_id"],
               elements_tool=cfg["elements_tool"], position_units="m",
               position_in_flange=[x/1000. for x in cfg["position_mm"]],
               rotation_in_flange=cfg["rotation_xyzw"])
    return ref, load_home(ref)


def radial_target(tcp):
    x,y,z = tcp.position
    radius = math.hypot(x,y)
    if not .690 < radius < .710:
        raise ValueError("TCP outside station01 inward start radius")
    scale = 1.-.300/radius
    return RigidTransform([scale*x,scale*y,z],tcp.rotation)


def check_pose(p, expected, mm, deg, reason):
    angle = math.degrees(2*math.acos(min(1.,abs(sum(a*b for a,b in zip(p.rotation,expected.rotation))))))
    error = math.dist(p.position,expected.position)*1000
    if error>mm or angle>deg:
        raise ValueError(f"{reason}: {error:.3f} mm, {angle:.3f} deg")


def xyz(tcp):
    return "["+", ".join(f"{x*1000:.2f}" for x in tcp.position)+"]"


class InwardTrial:
    cycle = False
    phase = "START"
    turn = grasp_height = control_anchor = None
    lift_verified = lift_confirmed = return_verified = placed = False

    def __init__(self, ref, home):
        self.ref, self.home = ref,home
        self.tool = RigidTransform(ref["position_in_flange"],ref["rotation_in_flange"])


class InwardOperator(Operator):
    guest_feature = "INWARD_V2"

    def __init__(self, trial, emit, record, *, allow_enable=False):
        super().__init__(trial,emit,record,allow_enable=allow_enable)
        self.smooth = True
        self.preview = self.start = self.goal = self.final = None
        self.settle_at = None

    def lock_reference(self, line):
        super().lock_reference(line)
        p = self.reference["tcp_m_xyzw"]
        self.start = RigidTransform(p[:3],p[3:])
        check_pose(self.start,self.trial.home,2.,.35,"Locked TCP outside Home")
        check_pose(self.start,self.preview,.65,.25,"TCP changed after preview")
        self.goal = radial_target(self.start)
        self.emit(f"LOCKED | TCP BASE mm {xyz(self.start)} -> {xyz(self.goal)}")

    def done(self,line,now):
        fields = line.split()
        if len(fields)!=4 or not self.pending or fields[2]!=str(self.pending):
            raise ValueError("Unexpected acknowledgement")
        action = fields[3]
        if action=="ENABLE" and self.confirmation=="ENABLE" and self.enable_requested:
            self.enable_confirmed = True
            self.confirmation = "START"
            self.preview = None
        elif (action=="START" and self.trial.phase=="START" and self.confirmation=="START"
              and self.start is not None and self.reference["sample_seq"]==self.seq and self.start_checks==3):
            self.start_confirmed = True
            self.trial.phase = "ARMED"
        elif action=="INWARD" and self.trial.phase=="TRAVEL":
            self.trial.phase = "VERIFY"
        else:
            raise ValueError("Out-of-order inward acknowledgement")
        self.prompt,self.typed,self.pending = False,"",None
        self.history.clear()
        self.emit(line)

    def state(self,line,row,now,char=""):
        fields = line.split()
        if len(fields)!=11 or int(fields[2])!=self.seq+1:
            raise ValueError("Unexpected state sequence")
        self.seq += 1
        mode = fields[3]
        if self.seq==1 and mode=="DISABLED" and self.allow_enable:
            self.confirmation = "ENABLE"
        phase = self.trial.phase
        if self.confirmation=="ENABLE":
            expected = "ENABLING" if self.pending else "DISABLED"
        elif phase=="START":
            expected = "STARTING" if self.pending else "IDLE"
        else:
            expected = "MOVING" if phase=="TRAVEL" else "ACTIVE"
        if mode=="SETTLING" and expected=="STARTING":
            if (self.switch_at is None or self.mode_switch_ms is None or self.start_checks
                    or self.preview is None or self.reference is not None):
                raise ValueError("Unexpected Home settling state")
        elif mode!=expected:
            raise ValueError(f"Expected {expected}, got {mode}")
        pose = list(map(float,fields[4:]))
        if not all(map(math.isfinite,pose)) or abs(math.hypot(*pose[3:])-1.)>.001:
            raise ValueError("Invalid flange pose")
        tcp = RigidTransform(pose[:3],pose[3:]).compose(self.trial.tool)
        self.record(dict(seq=self.seq,mode=mode,phase=phase,tcp_base_m=vars(tcp),time=now))
        pong = f"PONG {self.seq}"
        if mode=="SETTLING":
            check_pose(tcp,self.preview,.65,.25,"TCP drifted during mode switch")
            if math.dist(tcp.position,self.trial.home.position)>.002:
                raise ValueError("Position outside Home during mode switch")
            if self.settle_at is None:
                self.settle_at = now
                self.emit("SETTLING | Waiting up to 1 s for Home angle <= 0.35 deg. No motion request.")
            if now-self.settle_at>=1.:
                raise ValueError("Home angle did not settle within 1 s")
            return pong
        if phase=="TRAVEL":
            # Check the measured tool against the commanded finite XY line.
            v = [b-a for a,b in zip(self.start.position,self.goal.position)]
            t = sum((b-a)*c for a,b,c in zip(self.start.position,tcp.position,v))/.09
            projection = [a+min(1.,max(0.,t))*c for a,c in zip(self.start.position,v)]
            check_pose(tcp,RigidTransform(projection,self.start.rotation),2.,1.,"Inward corridor exceeded")
            return pong
        if phase=="VERIFY":
            check_pose(tcp,self.goal,2.,.25,"Inward endpoint error")
            self.final = tcp
            self.trial.phase = "COMPLETE"
            self.emit(f"FINAL TCP BASE mm {xyz(tcp)} | displacement {1000*math.dist(tcp.position,self.start.position):.2f} mm")
            return "STOP"
        check_pose(tcp,self.trial.home,2.,.35,"Start outside saved Home, no automatic repositioning")
        if mode=="STARTING":
            if self.switch_at is None:
                raise ValueError("Missing mode switch")
            if not self.start_checks:
                if self.settle_at is not None and now-self.settle_at>=1.:
                    raise ValueError("Home angle did not settle within 1 s")
                self.first_starting = pose
            self.start_checks += 1
            return pong
        if self.pending:
            return pong
        if phase=="ARMED":
            if not self.start_confirmed or self.goal is None:
                raise ValueError("Inward reference not verified")
            check_pose(tcp,self.start,.65,.25,"TCP drifted after lock")
            self.trial.phase = "TRAVEL"
            self.pending = self.seq
            self.emit("INWARD 300 mm | fixed base Z and orientation. Esc stops.")
            return f"INWARD {self.seq}"
        if phase!="START":
            raise ValueError("No further movement allowed")
        if self.preview is not None:
            check_pose(tcp,self.preview,.65,.25,"Preview expired after drift")
        self.history.append((now,tcp))
        if len(self.history)<7 or now-self.history[0][0]<.15:
            return pong
        for _,previous in self.history:
            check_pose(tcp,previous,.65,.25,"Start not stable")
        if not self.prompt:
            self.preview = tcp
            if self.confirmation=="ENABLE":
                self.emit("Type ENABLE + Enter to enable drives. This may release the brakes. No motion request yet.")
            else:
                self.emit(f"PREVIEW | TCP BASE mm {xyz(tcp)} -> {xyz(radial_target(tcp))}")
                self.emit("Confirm unloaded tool, no contact, entire arm, cable and gripper path clear, "
                          "workcell isolated, stop accessible. START + Enter runs one 300 mm line.")
            self.prompt = True
            return pong
        if char not in ("\r","\n"):
            return pong
        if self.typed!=self.confirmation:
            return "STOP"
        if self.confirmation=="ENABLE":
            if self.enable_requested or not self.allow_enable:
                raise ValueError("Unexpected enable")
            self.enable_requested = True
        else:
            self.pre_start = pose
        self.pending,self.prompt,self.typed = self.seq,False,""
        return f"{self.confirmation} {self.seq}"


def fixture_keys(op):
    sent = set()
    buffer = deque()
    def key():
        if op.prompt and op.confirmation not in sent:
            sent.add(op.confirmation)
            buffer.extend(op.confirmation+"\r")
        return buffer.popleft() if buffer else ""
    return key


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    modes=p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--preview",action="store_true",help="Saved Home only, no connection")
    modes.add_argument("--fixture",action="store_true",help="Simulated Ubuntu guest only")
    modes.add_argument("--live",action="store_true",help="Supervised single inward motion")
    p.add_argument("--enable",action="store_true",help="Permit a separate ENABLE prompt if required")
    args=p.parse_args(argv)
    ref,home=station()
    if args.preview:
        print(f"OFFLINE ONLY | nominal Home TCP BASE mm {xyz(home)} -> {xyz(radial_target(home))}")
        return 0
    directory=ROOT/"artifacts/rizon_sessions"/(datetime.now().strftime("%Y%m%d_%H%M%S_%f")+
               ("_inward_live" if args.live else "_inward_fixture"))
    directory.mkdir(parents=True)
    print("Folder:",directory,flush=True)
    guard=station_edit(directory.parent/"rizon_control_or_probe") if args.live else nullcontext()
    with guard, (directory/"console.log").open("x",encoding="utf8") as log, \
            (directory/"states.jsonl").open("x",encoding="utf8") as stream:
        def emit(text):
            print(text,flush=True)
            print(text,file=log,flush=True)
        op=InwardOperator(InwardTrial(ref,home),emit,lambda item:stream.write(json.dumps(item,allow_nan=False)+"\n"),
                          allow_enable=args.enable)
        if args.live:
            emit("LIVE | No obstacle detection. Check the whole swept volume, including the base side. "
                 "Esc, Ctrl+C or Enter outside confirmation requests STOP. No IO, no automatic return or disable.")
            mode,keys = "inward",console_keys(single_press=True)
        else:
            emit("OFFLINE FIXTURE | No robot connection.")
            mode,keys = "inward-fixture",nullcontext(fixture_keys(op))
        with keys as key:
            command=LAUNCH+mode+(" --enable" if args.enable else "")
            result=run_session([*ssh_command(guest_address()),command],op,lambda _:None,key,emit)
        result.update(fixture=args.fixture,goal_tcp_base=vars(op.goal) if op.goal else None,
                      final_tcp_base=vars(op.final) if op.final else None)
        for field in ("attempts","home_returns","observed_lift","observed_return","operator_confirmed_return",
                      "operator_confirmed_lift","current_letter","travel_speed_multiplier"):
            result.pop(field,None)
        (directory/"result.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf8")
        return 0 if result["complete"] else 2


if __name__=="__main__":
    try:
        sys.exit(main())
    except (ValueError,KeyError,OSError,RuntimeError) as e:
        sys.exit(f"Inward: {e}")
