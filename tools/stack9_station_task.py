"""One supervised station task, one continuous NRT interval, one real stop.

Both handshakes now verify the observation Home. The only travel allowed
between them belongs to the committed transfer. Neither is a stop receipt.
"""
import math
from pathlib import Path

from holosync.spatial import RigidTransform
from holosync.stack9_console import write_motion_message
from holosync.stack9_state_log import MotionAudit, MotionStateLog
from holosync.station_init import DEFAULT_STATION, read_json, write_json
from tools import stack9_link
from tools.rizon_home_first import angle, near
from tools.rizon_keyboard import KeyboardTrial
from tools.rizon_session import console_keys
from tools.rizon_stack9_session import BatchStackOperator
from tools.rizon_station_route import RouteOperator
from tools.rizon_three_pick import LAUNCH, run_session
from tools.rizon_vm import guest_address, ssh_command


def _pose(sample):
    v=sample["tcp_base_m_xyzw"]
    if (len(v)!=7 or len(sample["q_rad"])!=7 or not all(map(math.isfinite, [*v,*sample["q_rad"]]))
            or abs(math.hypot(*v[3:])-1.)>.001):
        raise ValueError("Invalid station task joint feedback")
    return RigidTransform(v[:3],v[3:])


def return_home_target(current: RigidTransform, home: RigidTransform, xyz_m) -> RigidTransform:
    """Only the fixed observation pose can end the empty-gripper return."""
    if (not math.dist(xyz_m,home.position) <= 1.e-9 or not angle(current,home) <= .25):
        raise ValueError("Invalid Stack9 Home return target or locked orientation")
    return home


def verified_task_home(result, p):
    """Accept only a completed single task with the final station sample."""
    try:
        end=result["station_home_sample"]
        work=result["home_joint_sample"]
        joins=result["joins"]
        first=result["reference"]
        v=first["tcp_m_xyzw"]
        start=RigidTransform(v[:3],v[3:])
        v=result["return_command_m_xyzw"]
        commanded_home=RigidTransform(v[:3],v[3:])
        # The planned endpoint is fixed. The measured samples below retain
        # the independent 2 mm / 0.25 deg arrival tolerances.
        if (not p.stack9 or not near(start,p.home,.002,.25)
                or not near(commanded_home,p.home,1.e-9,1.e-5)):
            return False
        return (result["complete"] is True and result["status"]=="STOP_CONFIRMED" and result["exit_code"]==0
                and result["phase"]=="COMPLETE" and result["start_confirmed"] is True
                and result["guest_feature"]==stack9_link.TASK_FEATURES[result["rdk_segment_kind"]]
                and result["start_checks"]==3 and result["settle_frames"]==7 and 0<=result["mode_switch_ms"]<5000
                and not result.get("enable_requested") and not result.get("enable_confirmed")
                and not any(result.get(k) for k in ("controller_status_before_stop","following_fault",
                                                     "lateral_fault","orientation_fault","clean_handoff_stop"))
                and [j["op"] for j in joins]==["JOIN_WORK","JOIN_HOME"]
                and all(j["frames"]==10 and .15<=j["span_s"]<=1. for j in joins)
                and 0<first["start_seq"]<first["sample_seq"]<joins[0]["seq"]<joins[1]["seq"]==work["seq"]<end["seq"]
                and 0<joins[0]["guest_ns"]<joins[1]["guest_ns"]==work["guest_ns"]<end["guest_ns"]
                and near(_pose(work),p.home,.002,.25) and near(_pose(end),p.home,.002,.25)
                and result["acknowledged"]==["START","POWER","OPEN","STACK_UP","STACK_ACROSS","STACK_DOWN",
                                             "CLOSE","STACK_UP","STACK_ACROSS","STACK_DOWN","OPEN","STACK_UP","STACK_ACROSS"]
                and result["return_steps"]==["LOCK"] and result["entry_steps"]==["LOCK"])
    except (KeyError, TypeError, ValueError, IndexError):
        return False


class _Transfer(BatchStackOperator):
    returning=False
    startup_index=0

    def home_observation(self, sample):
        # Preserve the raw measured TCP. The twin also needs the actually
        # commanded orientation at departure, distinct from live feedback.
        if self.next_index in (0,3):
            return dict(sample,locked_tcp_xyzw=list(self.target.rotation))
        return sample

    def action_target(self, action):
        if self.next_index == len(self.transfer.actions)-1:
            if action.name!="return_overhead" or action.command!="STACK_ACROSS":
                raise ValueError("Missing final Stack9 return traverse")
            return return_home_target(self.target,self.transfer.home,action.position_base_m)
        return super().action_target(action)

    def confirm_scene(self,checkpoint,now,*,allow_wait=False):
        # The two original handoff checks use the committed Home task and
        # camera liveness. No new scene is selected in transit.
        if checkpoint=="power":
            stages=("before_vm","before_start")
            while self.startup_index<len(stages):
                if not super().confirm_scene(stages[self.startup_index],now,allow_wait=not self.resuming):
                    return False
                self.startup_index+=1
        return super().confirm_scene(checkpoint,now,allow_wait=allow_wait)

    def at_return(self, now, pong):
        # Remain ACTIVE until the full Home window has been checked.
        self.returning=True
        return pong


class StationTask(RouteOperator):
    def __init__(self, p, work, emit, record, *, at_work, new_work_session):
        super().__init__(work.trial.ref,p,emit,record,to_work=False,allow_enable=False,
                         authorized=True,scope="stack")
        if not p.stack9 or work.transfer.home!=p.home or work.transfer.overhead_home!=p.home:
            raise ValueError("Direct task must use the observation Home at both ends")
        self.work=work
        self.at_work=at_work
        self.kind="station-resume" if at_work else "station-task"
        self.guest_feature=stack9_link.TASK_FEATURES[self.kind]
        self.new_work_session=new_work_session
        self.stage="entry"
        self.entry_steps=[]
        self.joins=[]
        self.boundary=[]
        self.join_pending=None
        self.return_sample=None
        self.handoff_reason=None

    def starting_origin(self,tcp):
        if not near(tcp,self.poses.home,.002,.25):
            raise ValueError(("RESUME" if self.at_work else "Task") + " requires verified observation Home")
        return "home"

    def locked_steps(self):
        self.starting_origin(self.locked)
        return [("LOCK",self.poses.home)]

    def controller_stop_context(self):
        context = (self.work.controller_stop_context() if self.stage=="work"
                   else super().controller_stop_context())
        transfer=self.work.transfer
        context.update(station_phase=self.stage,site=transfer.site,layer=transfer.layer,
                       color=transfer.color,object_id=transfer.object_id)
        if self.stage=="return":
            context["last_acknowledged_jaw_command"]="OPEN"
        if self.join_pending:
            context.update(pending_command=self.join_pending,pending_seq=self.seq)
        return context

    def _boundary(self,op,tcp):
        sample=self.state_joint_sample
        if (self.pending or self.work.pending or self.join_pending or not self.start_confirmed
                or not sample or sample["seq"]!=self.seq or len(self.boundary)>=10
                or not near(tcp,self.poses.home,.002,.25)
                or not near(_pose(sample),self.poses.home,.002,.25)):
            raise ValueError("Missing stationary Home or outstanding motion")
        stamp=sample["guest_ns"]
        self.boundary.append((stamp,tcp))
        t0,first=self.boundary[0]
        span=(stamp-t0)*1e-9
        if (span>1. or (len(self.boundary)>1 and not 0<stamp-self.boundary[-2][0]<=120000000)
                or not near(tcp,first,.00065,.25)):
            raise ValueError("Unstable Home handover")
        if len(self.boundary)<10:
            return f"PONG {self.seq}"
        if span<.15:
            raise ValueError("Insufficient Home stability interval")
        self.join_pending=op
        self.emit(f"REQUEST {op} {self.seq}")
        return f"{op} {self.seq}"

    def terminal(self,tcp,now):
        if self.stage=="entry":
            return self._boundary("JOIN_WORK",tcp)
        if (self.stage!="return" or len(self.joins)!=2 or not self.state_joint_sample
                or self.state_joint_sample["seq"]!=self.seq
                or not near(_pose(self.state_joint_sample),self.poses.home,.002,.25)):
            raise ValueError("Final station Home not verified")
        return super().terminal(tcp,now)

    def _joined(self,line):
        op=self.join_pending
        if (line!=f"PK DONE {self.seq} {op}" or len(self.boundary)!=10
                or self.pending or self.work.pending or not self.state_joint_sample
                or self.state_joint_sample["seq"]!=self.seq):
            raise ValueError("Missing or mismatched Home acknowledgment")
        join=dict(op=op,seq=self.seq,guest_ns=self.state_joint_sample["guest_ns"],frames=len(self.boundary),
                  span_s=(self.boundary[-1][0]-self.boundary[0][0])*1e-9)
        self.record(dict(phase=op,joint_sample=self.state_joint_sample,**join))
        self.joins.append(join)
        self.join_pending=None
        self.boundary.clear()
        self.emit(line)
        work=self.work
        if op=="JOIN_WORK" and self.stage=="entry":
            self.entry_steps=[kind for kind,_ in self.steps]
            self.stage="work"
            work.seq=self.seq
            work.start_confirmed=True
            work.completed.append("START")
            work.trial.phase="TRANSFER"
            # Preserve the commanded orientation, including a supervised
            # resume that starts from a measured, already stationary pose.
            # LOCK checks the nominal pose without commanding a correction.
            # Only the final empty return blends back to the fixed Home pose.
            work.target=self.locked
            if self.new_work_session:
                self.new_work_session()
        elif op=="JOIN_HOME" and self.stage=="work" and work.returning:
            self.stage="return"
            self.return_sample=self.state_joint_sample
            self.locked=work.target
            self.steps=self.locked_steps()
            self.received=self.finished=0
        else:
            raise ValueError("Unexpected station task handover")

    def done(self,line,now):
        if self.join_pending:
            return self._joined(line)
        if self.stage=="work":
            return self.work.done(line,now)
        return super().done(line,now)

    def route_step(self,line):
        if self.stage=="work" or self.join_pending:
            raise ValueError("Unexpected route during transfer")
        return super().route_step(line)

    def state(self,line,row,now,char=""):
        if self.join_pending:
            raise ValueError("New feedback before handover acknowledgment")
        if self.stage!="work":
            return super().state(line,row,now,char)
        work=self.work
        work.state_joint_sample=self.state_joint_sample
        reply=work.state(line,row,now,char)
        self.seq=work.seq
        if reply=="STOP":
            if (work.trial.phase!="HANDOFF_STOP" or not work.handoff_reason or work.pending
                    or work.expected or work.next_index not in (0,3) or not self.state_joint_sample
                    or not near(_pose(self.state_joint_sample),self.poses.home,.002,.25)):
                raise ValueError("Work did not stop at a verified empty handover")
            self.trial.phase="HANDOFF_STOP"
            self.handoff_reason=work.handoff_reason
            return "STOP"
        if work.returning:
            if (work.next_index!=len(work.transfer.actions)
                    or work.completed!=["START"]+[a.command for a in work.transfer.actions]
                    or reply!=f"PONG {self.seq}"):
                raise ValueError("Incomplete work phase")
            return self._boundary("JOIN_HOME",work.actual)
        return reply

    def annotate_task(self,result):
        result.update(station_phase=self.stage,joins=self.joins,entry_steps=self.entry_steps,
                      return_steps=[k for k,_ in self.steps] if self.stage=="return" else [],
                      settle_frames=len(self.stable),acknowledged=list(self.work.completed),
                      transfer_number=self.work.part_number,requested_site=self.work.transfer.site,
                      layer=self.work.transfer.layer,rdk_segment_kind=self.kind)
        if result["complete"]:
            # Keep both samples distinct. Only the final Home packet supplies
            # STOP. The last work sample is the measured seed for the twin.
            result["station_home_sample"]=result.pop("home_joint_sample",None)
            result["home_joint_sample"]=self.return_sample
            result["return_command_m_xyzw"]=[*self.locked.position,*self.locked.rotation]
            if (self.finished!=len(self.steps) or not verified_task_home(result,self.poses)):
                result.update(complete=False,stop_reason="Incomplete single-NRT Home receipt")
        if result.get("clean_handoff_stop"):
            sample=result.get("home_joint_sample")
            if not (self.stage=="work" and len(self.joins)==1 and sample and
                    sample["seq"]==self.seq and near(_pose(sample),self.poses.home,.002,.25)):
                result.update(clean_handoff_stop=False,stop_reason="Unverified Home stop")


def run_task(folder,p,transfer,index,*,verify_startup,verify_scene,verify_approach,verify_descent,
             on_home_sample,new_work_session,at_work,resuming):
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    trial=KeyboardTrial(read_json(DEFAULT_STATION)["robot"]["configured_tcp"])
    with MotionAudit(folder) as log, MotionStateLog(folder/"motion-states.jsonl") as record:
        log.prepare("motion-console.log","camera-checks.jsonl","startup_poses.jsonl","host-timing.jsonl")
        def emit(msg):
            write_motion_message(log,msg)
        work=_Transfer(trial,transfer,verify_scene,emit,record,allow_enable=False,
                       verify_startup=verify_startup,verify_approach=verify_approach,
                       verify_descent=verify_descent,from_home_stage=True,advance=None,
                       record_check=lambda r: log.jsonl("camera-checks.jsonl",r))
        work.station_transfer=True
        work.part_number=index
        work.resuming=resuming
        work.on_home_sample=on_home_sample
        op=StationTask(p,work,emit,record,at_work=at_work,new_work_session=new_work_session)
        op.record_trace=lambda r: log.jsonl("startup_poses.jsonl",r)
        op.wrench_path=folder/"motion-wrench.jsonl"
        emit(f"Station task #{index} | {transfer.color} -> {transfer.site} L{transfer.layer} | one NRT interval")
        command=stack9_link.session_command(LAUNCH+op.kind,guest_address,ssh_command)
        with console_keys(single_press=True) as key:
            result=run_session(command,op,lambda _:None,key,emit)
        write_json(folder/"motion-result.json",result)
        return result
