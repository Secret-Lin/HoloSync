"""One operator-authorized empty-tool correction at station Home. Never enters the stack batch."""
import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from holosync.home_recovery_geometry import check_path, prepare_model
from holosync.spatial import RigidTransform
from holosync.stack9_state_log import MotionAudit, MotionStateLog
from holosync.station_init import station_edit, write_json
from tools.rizon_home_first import near
from tools.rizon_park import station, checked_pose
from tools.rizon_session import console_keys
from tools.rizon_station_route import RouteOperator, poses, start_error
from tools.rizon_three_pick import HOME_RECOVERY_FEATURE, LAUNCH, run_session
from tools.rizon_vm import guest_address, ssh_command


def plan(start,home):
    geometry=check_path(start,home)
    steps=[]
    if not near(start,home,.002,.25):
        if geometry["travel_mm"]>1.e-6:
            steps.append(("CENTER",RigidTransform(home.position,start.rotation)))
        if math.radians(geometry["turn_deg"])>=1.e-9:
            steps.append(("TURN",home))
    return geometry,steps+[("LOCK",home)]


class RecoveryOperator(RouteOperator):
    def __init__(self, emit, record):
        prepare_model()  # Load all station references before the first heartbeat.
        park=station()
        super().__init__(park.ref,poses(),emit,record,to_work=False,allow_enable=False,
                         authorized=False,scope="recovery")
        self.guest_feature=HOME_RECOVERY_FEATURE
        self.park_q=park.park_q
        self.checked={}
        self.terminal_samples=[]

    def starting_origin(self,tcp):
        if not near(tcp,self.poses.home,.003,.5):
            raise ValueError("Outside the local Home correction envelope")
        return "home"

    def check_geometry(self,tcp,stage):
        geometry,steps=plan(tcp,self.poses.home)
        self.checked[stage]=geometry
        self.record(dict(phase=stage,geometry=geometry,tcp_base_m_xyzw=[*tcp.position,*tcp.rotation],
                         steps=[k for k,_ in steps]))
        return geometry,steps

    def describe_route(self,tcp,mode):
        if mode!="IDLE":
            raise ValueError("Recovery requires operational IDLE. No drive enable.")
        geometry,_=self.check_geometry(tcp,"preview")
        return (f"HOME RECOVERY ONLY | {geometry['travel_mm']:.3f} mm, {geometry['turn_deg']:.4f} deg. "
                "Straight to stored XYZ, then turn about TCP. No IO or stacking.\n"
                f"Model clearance over stack envelope {geometry['min_stack_clearance_mm']:.2f} mm. "
                "Check the full 3 mm / 0.5 deg correction region, arm and cables. "
                "No live obstacle, person or jaw sensing.\n"
                "Only with open empty tool, clear area and local stop accessible: START + Enter. "
                "Esc or Ctrl+C cancels.")

    def locked_steps(self):
        geometry,steps=self.check_geometry(self.locked,"locked")
        self.emit(f"HOME LOCKED | {geometry['travel_mm']:.3f} mm, {geometry['turn_deg']:.4f} deg | "
                  +" -> ".join(kind for kind,_ in steps))
        return steps

    def joint_pose(self,seq):
        row=self.state_joint_sample
        if not row or row["seq"]!=seq:
            raise ValueError("Missing recovery joint sample")
        q=row["q_rad"]
        if (len(q)!=7 or not all(map(math.isfinite,q))
                or max(abs(a-b) for a,b in zip(q,self.park_q))>math.radians(2.)):
            raise ValueError("Recovery joint configuration differs from recorded Home")
        return checked_pose(row["tcp_base_m_xyzw"])

    def state(self,line,row,now,char=""):
        fields=line.split()
        if len(fields)!=11:
            raise ValueError("Invalid Home recovery state")
        tcp=checked_pose(list(map(float,fields[4:]))).compose(self.trial.tool)
        self.starting_origin(tcp)
        if fields[3] in ("IDLE","ACTIVE"):
            measured=self.joint_pose(self.seq+1)
            self.starting_origin(measured)
            if fields[3]=="IDLE" and near(measured,self.poses.home,.002,.25):
                raise ValueError("Already at Home. No recovery needed.")
            if fields[3]=="ACTIVE" and not self.pending and not self.finished:
                self.check_geometry(measured,"departure")
        return super().state(line,row,now,char)

    def terminal(self,tcp,now):
        measured=self.joint_pose(self.seq)
        if not near(measured,self.poses.home,.002,.25):
            raise ValueError("Final measured TCP outside original Home tolerances")
        stamp=self.state_joint_sample["guest_ns"]*1.e-9
        if self.terminal_samples:
            if (not 0<stamp-self.terminal_samples[-1][0]<=.12 or
                    not near(measured,self.terminal_samples[0][1],.00065,.25)):
                raise ValueError("Unstable final recovery feedback")
        self.terminal_samples.append((stamp,measured))
        self.record(dict(phase="RECOVERY_VERIFY",joint_sample=self.state_joint_sample,
                         **start_error(self.poses,measured,"home")))
        if len(self.terminal_samples)<7:
            return f"PONG {self.seq}"
        if stamp-self.terminal_samples[0][0]<.15:
            raise ValueError("Final stationary interval too short")
        return super().terminal(tcp,now)

    def verified(self,result):
        if (not result.get("complete") or result.get("exit_code")!=0 or result.get("status")!="STOP_CONFIRMED"
                or result.get("guest_feature")!=HOME_RECOVERY_FEATURE or not result.get("start_confirmed")
                or result.get("phase")!="COMPLETE" or result.get("enable_requested")
                or result.get("following_fault") or result.get("controller_status_before_stop")
                or not self.authorized or self.pending or not self.locked or self.start_checks!=3
                or len(self.stable)!=7 or len(self.terminal_samples)!=7
                or set(self.checked)!={"preview","locked","departure"}
                or self.steps!=plan(self.locked,self.poses.home)[1] or self.finished!=len(self.steps)
                or result.get("home_joint_sample")!=self.state_joint_sample):
            return False
        return near(self.joint_pose(self.seq),self.poses.home,.002,.25)


def run(folder):
    with MotionAudit(folder) as log, MotionStateLog(folder/"states.jsonl") as states:
        log.prepare("console.log","startup_poses.jsonl","host-timing.jsonl")
        def emit(msg):
            log.line("console.log",msg)
            if not msg.startswith(("PK ","[20","192.","64 bytes")) or msg.startswith("PK ERROR"):
                print(msg,flush=True)
        op=RecoveryOperator(emit,states)
        def save_pose(row):
            if row.get("tcp_m_xyzw"):
                row=dict(row,**start_error(op.poses,checked_pose(row["tcp_m_xyzw"]),"home"))
            log.jsonl("startup_poses.jsonl",row)
        op.record_trace=save_pose
        op.wrench_path=folder/"wrench.jsonl"
        cmd=[*ssh_command(guest_address()),LAUNCH+"recover-home"]
        with console_keys(single_press=True) as key:
            result=run_session(cmd,op,lambda _:None,key,emit)
        result.update(complete=op.verified(result),mode="station-home-recovery",stack9_authorized=False,
                      geometry=op.checked,steps=[kind for kind,_ in op.steps],completed_steps=op.finished,
                      final_samples=len(op.terminal_samples),settle_frames=len(op.stable))
        if op.terminal_samples:
            result["final_error"]=start_error(op.poses,op.terminal_samples[-1][1],"home")
        write_json(folder/"result.json",result)
        if result["complete"]:
            r=result["final_error"]
            message=(f"HOME VERIFIED | {r['position_error_mm']:.3f} mm, {r['rotation_error_deg']:.4f} deg | "
                     "STOP_CONFIRMED. Stack batch not started.")
        else:
            message=f"HOME NOT VERIFIED | {result['status']} | {result.get('stop_reason') or 'incomplete receipt'}"
        print(message, flush=True)
        with (folder/"console.log").open("a",encoding="utf8") as stopped:
            print(message,file=stopped)
        return result["complete"]


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check",type=Path,metavar="STARTUP_POSES",help="Offline geometry from a recorded preflight only")
    group.add_argument("--run",action="store_true",help="Live, separate START required. No automatic drive enable.")
    args=parser.parse_args(argv)
    if args.check:
        with args.check.open(encoding="utf8") as f:
            row=json.loads(next(f,"{}"))
        if row.get("event")!="ROUTE_PREFLIGHT":
            raise ValueError("Expected a ROUTE_PREFLIGHT pose")
        report,steps=plan(checked_pose(row["tcp_m_xyzw"]),poses().home)
        print(json.dumps(dict(offline=True,steps=[s for s,_ in steps],joint_check=False,**report),indent=2))
        return 0
    root=ROOT/"artifacts/rizon_sessions"
    folder=root/(datetime.now().strftime("%Y%m%d_%H%M%S_%f")+"_recover_home")
    folder.mkdir(parents=True)
    print("Recovery log:",folder,flush=True)
    with station_edit(root/"rizon_control_or_probe"):
        return 0 if run(folder) else 2


if __name__=="__main__":
    try:
        sys.exit(main())
    except (OSError,RuntimeError,ValueError,KeyError,TypeError) as exc:
        sys.exit(f"Recovery stopped: {exc}")
