"""Offline-only replay. Explicitly separate pre-action input and post-action checks."""
from dataclasses import asdict
from pathlib import Path
import json

import numpy as np
from scipy.spatial.transform import Rotation

from .twin_archive import neighbor_changes
from .twin_arm import fk_errors
from .twin_body_check import check_arm
from .twin_tool import Tool, envelope, screen


def predict(case, layout, person, tool=Tool(), *, descent=False, objects_only=False):
    """Static pose scenario. No post-event data or controller feedback in this call."""
    tool_check = screen(case,layout,person,tool,descent=descent,objects_only=objects_only)
    if layout.get("layout_kind") == "surveyed_panels":
        from .stack9_station_profile import survey_for
        from .spatial import rotate
        survey = survey_for(layout)
        base = case["base_from_ots"]
        n = np.asarray(rotate(base.rotation,layout["table_normal_xyz"]))
        origin = np.asarray(base.point(survey.ots_from_workcell.position))
        case = dict(case,upper_workcell_plane=(origin+n*survey.upper_datum_mm()*.001,n))
    arm = check_arm(case,person,case["descent_cubes" if descent else "cubes"],cube_side_m=tool.side)
    if descent:
        # IK starts at the same seed to preserve the branch. The approach already
        # happened and cannot justify a new stop at the same-waypoint recheck.
        remaining = {phase["phase"] for phase in tool_check["phases"]}
        arm["contacts"] = [r for r in arm["contacts"] if r["phase"] in remaining]
    hits = [dict(phase=row["phase"],**hit) for row in tool_check["phases"] for hit in row["contacts"]]
    status = "no_predicted_intersection"
    if not arm["ik_valid"]:
        status = "unknown_ik"
    elif hits or arm["contacts"]:
        status = "review_margin" if (not arm["contacts"] and all(
            h["grade"]=="margin_only" for h in hits)) else "predicted_overlap"
    return dict(status=status, tool=tool_check, arm=arm, motion_authorized=False)


def simulate_messages(case, forecast):
    """Publish an offline task/obstacle message. No controller command or permission."""
    task = f"{case['site']} / {case['color'].upper()} / L{case['layer']}"
    event = forecast["tool"]["first"]
    human = any(t["kind"]=="person" for t in forecast["arm"]["contacts"]) or any(
        t["kind"]=="person" for row in forecast["tool"]["phases"] for t in row["contacts"])
    point, obstacle = None, None
    if human:
        reason, label = "person_in_sweep", "Person in planned sweep"
    elif not forecast["arm"]["ik_valid"]:
        reason, label = "ik_unknown", "Arm pose uncertain"
    elif event:
        reason = event["kind"]+"_in_sweep"
        obstacle = event["obstacle"]
        label = " ".join([event.get("site") or "Object", event.get("color","").upper(),
                          "in finger sweep" if event["part"].startswith("finger") else "in tool sweep"])
        point = event.get("center_m")
    elif forecast["arm"]["contacts"]:
        reason, label = "arm_conflict", "Robot arm obstruction"
    else:
        reason, label = "unverified", "No predicted overlap"
    return dict(kind="offline_twin_notice", frame="rizon_base", task=task, reason=reason,
                object_id=obstacle, position_base_m=point, motion_authorized=False,
                lines=[f"SIM  |  HOLD   {task}",label,"Wait for station clearance"])


def _track_window(case, change):
    """Post-event comparison only. Track handles may change during occlusion."""
    start = case["evidence"]["departure_s"]
    result = json.loads(Path(case["outcome"]["placement"]).read_text(encoding="utf8"))
    end = result["scene"]["observed_at_s"]
    path = Path(case["evidence"]["plan"]).parent.parent/"tracks.jsonl"
    if not path.is_file() or change["status"]!="matched":
        return None
    center = np.array(change["before_m"])
    base = case["base_from_ots"]
    ref = np.array(base.inverse().point(center))*1000
    positions, times = [], []
    with path.open(encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            t = row["observed_at_s"]
            if not start <= t <= end or row.get("calibration_id")!=case["evidence"]["calibration_id"]:
                continue
            pts = [x["xyz_mm"] for x in row["tracks"] if x["color"]==change["color"]
                   and np.linalg.norm(np.subtract(x["xyz_mm"],ref)) < 25.]
            if len(pts)==1:
                positions.append(base.point(np.array(pts[0])/1000))
                times.append(t)
    if len(times)<200 or times[99]-start>8 or end-times[-100]>8:
        return None
    a, b = [np.median(seq,axis=0) for seq in (positions[:100], positions[-100:])]
    return dict(first_m=a.tolist(),last_m=b.tolist(),median_shift_mm=float(np.linalg.norm(a-b)*1000),
                count_per_window=100, first_s=[times[0],times[99]], last_s=[times[-100],times[-1]],
                max_gap_s=float(max(np.diff(times))),association_radius_mm=25)


def check_after(case, forecast):
    """Call only after both predictions are finalized. Labels cannot alter the screen."""
    item = forecast["tool"]["first"]
    if case["label"]!="placement_confirmed":
        return {}
    changes = neighbor_changes(case)
    flagged = next((x for x in changes if item and x["id"]==item.get("obstacle")),None)
    return dict(neighbors=changes, flagged=flagged, robust=_track_window(case, flagged) if flagged else None)


def actual_descent(case, layout, tool=Tool()):
    """Diagnostic *after* forecast. Compare measured TCP against frozen pre-descent cubes."""
    folder=Path(case["evidence"]["plan"]).parent.parent
    trigger=json.loads((folder/"motion-result.json").read_text(encoding="utf8"))["controller_status_before_stop"]
    if trigger["motion_op"]!="STACK_DOWN" or not trigger["torque_limit_hit"]:
        raise ValueError("Expected recorded descent and torque event")
    tf=trigger["trigger_feedback"]
    recorded=[json.loads(s) for s in (folder/"motion-states.jsonl").read_text(encoding="utf8").splitlines()]
    records=[r for r in recorded if trigger["motion_seq"]<=r["seq"]<trigger["seq"]]
    w=[json.loads(s) for s in (folder/"motion-wrench.jsonl").read_text(encoding="utf8").splitlines()]
    clocks={r["seq"]:r["guest_ns"] for r in w if r["sample_id"]<=trigger["sample_id"]}
    parts, ctrs, half = envelope(tool,0.)
    base=case["base_from_ots"]
    normal=Rotation.from_quat(base.rotation).apply(layout["table_normal_xyz"])
    contacts = []
    for r in records:
        tcp=r["tcp_base_m"]
        mat=Rotation.from_quat(tcp["rotation"])*Rotation.from_euler("z",tool.mount_yaw_deg,degrees=True)
        tilt=np.linalg.norm(mat.inv().apply(normal)[:2])
        candidates=[]
        for cube in case["descent_cubes"]:
            if cube["is_source"]:
                continue
            offset=mat.inv().apply(np.subtract(cube["center_m"],tcp["position"]))
            diff=np.abs(ctrs-offset)-half
            hgap=np.linalg.norm(np.maximum(diff[:,:2],0),axis=1)-tool.side*(2**-.5+tilt/2)
            vgap=diff[:,2]-tool.side*(.5+tilt*2**-.5)
            gaps=np.maximum(hgap,vgap)
            j=int(np.argmin(gaps))
            candidates.append((float(gaps[j]),cube["id"],parts[j]))
        d,obstacle,part=min(candidates)
        contacts.append(dict(seq=r["seq"],gap_mm=round(d*1000,3),part=part,obstacle=obstacle,
                             base_z_mm=round(tcp["position"][2]*1000,3),
                             lead_s=(trigger["guest_ns"]-clocks[r["seq"]])*1e-9 if r["seq"] in clocks else None))
    return dict(status="post_event_only", recorded_samples=len(records),
                first_outer_overlap=next((h for h in contacts if h["gap_mm"]<=0),None),
                trigger_seq=trigger["seq"], torque_Nm=trigger["torque_Nm"],force_N=trigger["force_N"],
                limits=[trigger["torque_limit_Nm"],trigger["force_limit_N"]],
                feedback_z_mm=tf["tcp_base_m_xyzw"][2]*1000,
                model_difference=fk_errors(tf["q_rad"],tf["flange_base_m_xyzw"],tf["tcp_base_m_xyzw"]),
                trace=contacts)
