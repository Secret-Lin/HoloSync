"""Station-start only. Validate the locked arm while the device stays still."""
from concurrent.futures import ThreadPoolExecutor
import math

from holosync.spatial import RigidTransform
from tools.rizon_home_first import near


def _pose(v):
    if len(v)!=7 or not all(map(math.isfinite,v)) or abs(math.hypot(*v[3:])-1.)>.001:
        raise ValueError("Invalid Home arm pose")
    return RigidTransform(v[:3],v[3:])


def _inputs(ref,steps):
    q=ref.get("q_rad",())
    if len(q)!=7 or not all(map(math.isfinite,q)):
        raise ValueError("Missing locked seven-axis Home reference")
    return dict(q_rad=list(q),tcp_m_xyzw=list(ref["tcp_m_xyzw"]),
                flange_m_xyzw=list(ref["flange_m_xyzw"]),
                steps=[[kind,*target.position,*target.rotation] for kind,target in steps])


def _same_hold(inputs,sample,flange):
    q=sample["q_rad"]
    if (len(q)!=7 or not all(math.isfinite(a) and abs(a-b)<=math.radians(.25)
                             for a,b in zip(q,inputs["q_rad"]))
            or not near(_pose(sample["tcp_base_m_xyzw"]),_pose(inputs["tcp_m_xyzw"]),.00065,.25)
            or not near(_pose(flange),_pose(inputs["flange_m_xyzw"]),.00065,.25)):
        raise ValueError("Arm moved while checking Home path. Motion blocked.")


def _verified(result):
    fields=("min_table_gap_mm","min_panel_stack_gap_mm","min_self_gap_mm","min_arm_tool_gap_mm",
            "min_tool_stack_gap_mm","min_joint_margin_deg")
    return (isinstance(result,dict) and result.get("verified") is True
            and result.get("model")=="nominal_rizon4_surveyed_empty_home"
            and type(result.get("samples")) is int and result["samples"]>=2
            and all(type(result.get(k)) in (int,float) and math.isfinite(result[k]) and result[k]>0
                    for k in fields))


def verify_receipt(reference,steps,checks):
    """Bind completion to the actual NRT sample and the exact path declared by the guest."""
    proof=checks["arm_review"]
    sample=checks["reviewed_start"]
    inputs=_inputs(reference,steps)
    _same_hold(inputs,sample,proof["approved_flange_m_xyzw"])
    if (proof["verified"] is not True or not _verified(proof["assessment"])
            or proof["inputs"]!=inputs or proof["locked_seq"]!=reference["sample_seq"]
            or not proof["locked_seq"]<proof["submitted_seq"]<proof["approved_seq"]==sample["seq"]
            or not 0<=proof["elapsed_s"]<8.):
        raise ValueError("Missing or mismatched whole-arm Home verification")


class HomeArmReview:
    """One immutable solve per NRT lock. The worker has no controller or IO access."""
    def __init__(self):
        from holosync.stack9_home_arm import prepare_home_arm
        prepare_home_arm()
        self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix="home-arm")
        self.job=None

    def close(self):
        self.pool.shutdown(wait=False,cancel_futures=True)

    def poll(self,op,sample,flange,now):
        from holosync.stack9_home_arm import verify_home_arm
        inputs=_inputs(op.reference,op.steps)
        _same_hold(inputs,sample,flange)
        if sample["seq"]!=op.seq or op.received!=len(op.steps) or not op.steps:
            raise ValueError("Incomplete Home route or stale arm review")
        if self.job is None:
            self.started=now
            proof=dict(verified=False,locked_seq=op.reference["sample_seq"],
                       submitted_seq=op.seq,inputs=inputs)
            op.entry_checks["arm_review"]=proof
            op.record(dict(phase="HOME_ARM_REVIEW",seq=op.seq,inputs=inputs))
            op.emit("HOME | NRT stable. Checking the full arm path. Holding still.")
            self.job=self.pool.submit(verify_home_arm,tuple(inputs["q_rad"]),_pose(inputs["tcp_m_xyzw"]),
                                      tuple(op.steps),flange=_pose(inputs["flange_m_xyzw"]))
            return False
        proof=op.entry_checks["arm_review"]
        if proof["inputs"]!=inputs or proof["verified"] or not 0<=now-self.started<8.:
            raise ValueError("Home arm review expired or changed")
        if not self.job.done():
            return False
        try:
            result=self.job.result()
        except Exception as exc:
            proof["error"]=str(exc)
            raise ValueError(f"Home arm review failed: {exc}") from exc
        if not _verified(result):
            raise ValueError("Missing whole-arm clearance evidence")
        proof.update(verified=True,assessment=result,approved_seq=op.seq,
                     approved_flange_m_xyzw=list(flange),elapsed_s=now-self.started)
        op.entry_checks["reviewed_start"]=sample
        verify_receipt(op.reference,op.steps,op.entry_checks)
        op.record(dict(phase="HOME_ARM_VERIFIED",seq=op.seq,assessment=result))
        op.emit(f"HOME | Arm model passed {result['samples']} samples. Checking launch pose.")
        return True
