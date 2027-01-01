"""Display-only extraction from a completed Stack9 collision forecast.

The solver has already decided whether this candidate is usable. No sensor,
transport, control state, IK solver or second choice of arm posture here.
"""
from functools import lru_cache
from itertools import groupby

import numpy as np
from scipy.spatial.transform import Rotation

from .twin_arm import arm_capsules, arm_fk
from .twin_attitude import ReturnAttitude
from .twin_tool import FINGERS, _phase_boxes, envelope


MAX_FRAMES = 32
_LOADED = ("grip", "lift_loaded", "carry", "lower_to_support")


def empty_preview(move, number, status="unavailable"):
    return dict(frame="ots_world", part_number=number, site=move["site"], layer=move["layer"],
                color=move["color"], object_id=move["object_id"], status=status, frames=[],
                hit_m=None, hit_frame=-1, hit_kind="none", part="", obstacle="")


def _select(arm, hit):
    """Preserve phase boundaries, gripper events and the collision sample.

    The IK trace has nonuniform spacing, including half-leg stops and refined
    poses. Use distance along each Cartesian leg for playback progress.
    """
    tcp = np.asarray(arm["tcp_m"], float)
    phases = arm["phases"]
    if tcp.shape != (len(phases), 3) or not phases or len(arm["q_rad"]) != len(phases):
        raise ValueError("Incomplete preview trace")
    progress = np.ones(len(phases))
    lengths = np.r_[0., np.cumsum(np.linalg.norm(np.diff(tcp, axis=0), axis=1))]
    keep = set()
    for _, group in groupby(range(len(phases)), key=phases.__getitem__):
        indices = list(group)
        a, b = indices[0], indices[-1]
        keep.update((a, b))
        distance = lengths[b]-lengths[a]
        if distance>1.e-9:
            progress[a:b+1] = (lengths[a:b+1]-lengths[a])/distance
        elif b>a:
            progress[a:b+1] = np.linspace(0., 1., b-a+1)
    collision = None
    if hit:
        if "sample" in hit:  # direct link/obstacle contact in the arm IK trace
            collision = hit["sample"]
        else:  # tool sweep has finer spatial sampling and a separate finger stroke
            matching = [i for i,name in enumerate(phases) if name==hit["phase"]]
            collision = min(matching, key=lambda i:abs(progress[i]-hit["fraction"]))
        if phases[collision] != hit["phase"]:
            raise ValueError("Unmatched clearance sample")
        keep.add(collision)
    # Repeatedly bisect the longest remaining travel, retaining actual IK rows.
    indices = sorted(keep)
    while len(indices)<MAX_FRAMES:
        gaps = np.diff(lengths[indices])
        gaps[np.diff(indices)<=1] = 0.
        j = int(gaps.argmax()) if len(gaps) else -1
        if j<0 or gaps[j]<=1.e-9:
            break
        a,b = indices[j:j+2]
        middle = (lengths[a]+lengths[b])*.5
        k = a+1+int(np.argmin(abs(lengths[a+1:b]-middle)))
        indices.insert(j+1,k)
    return indices,progress,collision


@lru_cache(maxsize=8)
def _tips(tool, stroke):
    """Four distal section tips in the same approximation as the sweep."""
    labels, ctr, half = envelope(tool, float(stroke))
    tips = []
    for finger in FINGERS:
        i = labels.index(finger + "_5")
        tip = ctr[i].copy()
        tip[2] += half[i,2]
        radial = 0 if finger.endswith("X") else 1
        tip[radial] -= np.sign(tip[radial]) * (half[i,radial]-tool.thickness/2)
        tips.append(tip)
    mount = Rotation.from_euler("z", tool.mount_yaw_deg, degrees=True)
    return mount.apply(tips)


def _stroke(phase, progress):
    if phase == "grip":
        return progress
    if phase == "release":
        return 1.-progress
    return float(phase in _LOADED)


def _contact_pose(arm, timing, hit, index):
    """Interpolate the two neighbouring IK solutions for display only.

    Tool alerts are sampled every 2 mm, whereas IK samples can be 10 mm
    apart. A stopped preview should not freeze a few mm before the alert.
    """
    fraction = hit["fraction"]
    j = index + (1 if timing[index]<fraction else -1)
    if (j<0 or j>=len(timing) or arm["phases"][j]!=hit["phase"]
            or timing[j]==timing[index]):
        return arm["q_rad"][index]
    weight = np.clip((fraction-timing[index])/(timing[j]-timing[index]),0.,1.)
    q = np.asarray(arm["q_rad"][index])
    return q + weight*(arm["q_rad"][j]-q)


def _tool_hit(case, layout, tool, hit):
    """Estimate the closest point on the named tool box at the first alert.

    The screening algorithm uses inflated sweep volumes. A proximity warning
    can therefore be drawn even without contact between physical surfaces.
    """
    phase = hit["phase"]
    stroke = _stroke(phase,hit["fraction"])
    labels, centers, halves = _phase_boxes(tool,np.array([stroke]),phase)
    k = labels.index(hit["part"])
    center, half = centers[0,k], halves[0,k]
    tcp = np.asarray(hit["tcp_m"])
    orientation = ReturnAttitude(case).at(phase,tcp)
    axes = (orientation * Rotation.from_euler("z", tool.mount_yaw_deg, degrees=True)).as_matrix()
    if hit["kind"]=="cube":
        delta = (np.asarray(hit["center_m"])-tcp) @ axes - center
        offset = np.clip(delta,-half,half)
    elif hit["kind"]=="table":
        normal = Rotation.from_quat(case["base_from_ots"].rotation).apply(layout["table_normal_xyz"])
        offset = -np.sign(normal @ axes)*half
    elif hit["kind"]=="qr":
        corners = np.asarray(layout["qr_corners_ots_mm"])*.001
        origin = np.asarray(case["base_from_ots"].point(corners.mean(axis=0)))
        offset = np.clip((origin-tcp) @ axes - center,-half,half)
    else:
        raise ValueError("No diagnostic location for this obstacle")
    return tcp+axes @ (center+offset)


def _arm_hit(case, layout, arm, hit, cubes):
    """Locate the contact on the nominal link capsule, without inflating it."""
    i = hit["sample"]
    _,a,b,r = next(row for row in arm_capsules(arm["q_rad"][i]) if row[0]==hit["part"])
    if hit["kind"]=="table":
        normal = Rotation.from_quat(case["base_from_ots"].rotation).apply(layout["table_normal_xyz"])
        return (a if a@normal < b@normal else b)-r*normal
    cube = next(x for x in cubes if x["id"]==hit["obstacle"])
    point = np.asarray(cube["center_m"])
    if cube["is_source"]:
        if hit["phase"] in _LOADED:
            grasp = arm["tcp_m"][arm["phases"].index("grip")]
            point = point+np.subtract(arm["tcp_m"][i],grasp)
        elif hit["phase"] in ("release","withdraw","return_overhead"):
            point = np.asarray(case["target_m"])
    axis = b-a
    closest = a+axis*np.clip((point-a)@axis/(axis@axis),0.,1.)
    normal = point-closest
    return closest+normal*min(1., r/max(1.e-9,np.linalg.norm(normal)))


def from_prediction(case, layout, predicted, tool, *, descent=False):
    """Map one solved candidate to a small, detached OTS skeleton in metres."""
    arm = predicted["arm"]
    payload = empty_preview(case["move"],case.get("part",1),predicted["status"])
    if not arm["ik_valid"] or predicted["status"]=="unknown_ik":
        return payload
    hit = predicted["tool"]["first"] or next(iter(arm["contacts"]),None)
    indices,timing,collision = _select(arm,hit)
    inverse = case["base_from_ots"].inverse()
    axes = Rotation.from_quat(inverse.rotation).as_matrix()
    def world(positions):
        xyz = np.asarray(positions) @ axes.T + inverse.position
        if not np.isfinite(xyz).all():
            raise ValueError("Invalid preview geometry")
        return xyz.round(5).tolist()

    for i in indices:
        phase = arm["phases"][i]
        closed = phase in _LOADED
        progress = float(timing[i])
        q = arm["q_rad"][i]
        if i==collision and "fraction" in hit:
            q = _contact_pose(arm,timing,hit,i)
            progress = float(hit["fraction"])
        chain = arm_fk(q)
        tcp = chain["tcp"]
        fingers = _tips(tool,_stroke(phase,progress)) @ tcp[:3,:3].T + tcp[:3,3]
        nodes = np.vstack(([t[:3,3] for t in chain.values()],fingers))
        payload["frames"].append(dict(phase=phase, progress=round(progress,6),
                                      points=world(nodes), closed=closed))
    if hit:
        cubes = case["descent_cubes" if descent else "cubes"]
        point = (_arm_hit(case,layout,arm,hit,cubes) if "sample" in hit
                 else _tool_hit(case,layout,tool,hit))
        payload.update(hit_m=world(point),hit_frame=indices.index(collision),hit_kind="contact_estimate",
                       part=hit["part"],obstacle=hit["obstacle"])
    return payload


def rechecked(payload, result):
    """A newer static-sweep veto supersedes the worker's original clear path.

    The exact updated obstacle position is available. The old predicted
    contact location no longer applies, so only show the obstacle centre.
    """
    hit = result["first"]
    phase = next(p for p in result["tool"]["phases"] if p["phase"]==hit["phase"])
    fraction = hit["sample"]/max(1,phase["samples"]-1)
    frames = payload["frames"]
    matching = [i for i,f in enumerate(frames) if f["phase"]==hit["phase"]]
    index = min(matching, key=lambda i:abs(frames[i]["progress"]-fraction))
    return dict(payload,status=result["status"],hit_kind="obstacle_center",hit_frame=index,
                hit_m=list(hit["center_ots_m"]),part=hit["part"],obstacle=hit["obstacle"])
