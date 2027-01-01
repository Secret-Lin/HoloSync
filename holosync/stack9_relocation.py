"""Stopped-only staging advice. No path, command or edited scene leaves this module."""
from copy import deepcopy
import json
import math
from pathlib import Path

import numpy as np

from .rizon_stack9_motion import build_transfer
from .rgb_stack9 import work_surface_offset_m
from .stack9_pick_plan import FingerClearance, plan_stack9
from .stack9_scope import TransferScope
from .stack9_twin import CLEAR, current_cubes, forecast_case, make_case
from .twin_archive import snapshot_cubes


def _survey(layout):
    root = Path(__file__).resolve().parents[1]
    ref = (root/layout["layout_evidence"]["surface_plane_reference"]).resolve()
    if not ref.is_relative_to(root/"artifacts"/"ots_registration") or ref.name != "targets.json":
        raise ValueError("Missing registered surface")
    data = json.loads(ref.read_text(encoding="utf8"))
    table = data["table"]
    tri = np.asarray(table["points_ots_mm"][:3], float)
    normal = np.asarray(layout["table_normal_xyz"], float)
    datum = 1000*np.array(layout["sites"][0]["surface_center_xyz"])
    survey_datum = datum - 1000 * work_surface_offset_m(layout) * normal
    if (layout["frame"] != "ots_world" or data["ref"]["ots_reference_id"] != layout["world_reference_id"]
            or tri.shape != (3,3) or not np.isfinite(tri).all()
            or not np.allclose(normal, table["normal_ots"]) or normal[1] < .99
            or np.max(np.abs((tri-survey_datum)@normal)) > 1):
        raise ValueError("Inconsistent table survey")
    return (tri + (datum-survey_datum))[:,[0,2]]


def _inset(triangle, xz):
    edges = np.roll(triangle,-1,axis=0)-triangle
    lengths = np.linalg.norm(edges,axis=1)
    if min(lengths) <= 0:
        return -math.inf
    dx, dz = (xz-triangle).T
    signed = (edges[:,0]*dz-edges[:,1]*dx)/lengths
    return max(min(signed),-max(signed))


def _options(layout, geometry, cubes, source, home_mm):
    """Offsets from named sites. Avoid staging under the stationary tool."""
    survey = None
    if layout.get("layout_kind") == "surveyed_panels":
        from .stack9_station_profile import survey_for, footprint_info
        survey = survey_for(layout)
    else:
        triangle = _survey(layout)
    n = np.array(layout["table_normal_xyz"])
    side = 1000*layout["cube_side_m"]
    spacing = FingerClearance(geometry,side,n).spacing_mm
    sites = {s["id"]:1000*np.array(s["surface_center_xyz"]) for s in layout["sites"]}
    occupied = [1000*np.array(c["center_ots_m"]) for c in cubes if not c["source"]]
    occupied.extend(sites.values())
    choices = []
    for name, ref in sites.items():
        # A ~120 mm ring including off-axis locations, plus two cardinal rings.
        for dx,dz in ((i,j) for a,b in ((120,0),(110,50),(150,0),(100,0))
                      for u in (-a,a) for v in ((-b,b) if b else (0,)) for i,j in ((u,v),(v,u))):
            point = ref + [dx,(side/2-dx*n[0]-dz*n[2])/n[1],dz]
            if survey is None:
                inset = _inset(triangle, point[[0,2]])
            else:
                # The raw probe ring can be concave. Keep the entire staging
                # footprint clear of both the ring and the junction, and
                # reserve the same space at the QR rim as at other obstacles.
                local = footprint_info(layout,survey,point*.001)
                if local["issue"] or local["qr_distance_mm"] < spacing+side:
                    continue
                inset = min(local["edge_distance_mm"],local["seam_distance_mm"])
                point = 1000*np.array(local["surface_center_xyz"]) + n*side/2
            gap = min(math.hypot(p[0]-point[0],p[2]-point[2]) for p in occupied)
            home_gap = math.hypot(home_mm[0]-point[0],home_mm[2]-point[2])
            travel = math.dist(source,point)
            if inset < side or gap < spacing+side or travel < side or home_gap < 2*spacing:
                continue
            # Prefer open space outside Home's projection and a short relocation.
            # This is a ranking heuristic, not a human clearance measurement.
            score = min(gap,125)+min(inset,55)+.25*min(home_gap,200)-.1*travel
            choices.append((score,name,dx,dz,point))
    return sorted(choices,key=lambda x:-x[0])[:10]


def _source_block(pred):
    if not pred.get("blocked") or pred.get("descent"):
        return False
    if pred["status"] == "unknown_ik":
        bound = pred.get("arm",{}).get("reach_bound") or {}
        return bound.get("phase") in ("above_source","down_to_source","lift_loaded") and bound.get("excess_mm",0)>0
    return (pred["status"] in ("predicted_overlap","review_margin") and
            (pred.get("first") or {}).get("phase") in ("above_source","down_to_source","grip","lift_loaded"))


def _find(layout, geometry, motion, inventory, hold, scene, now, preview):
    pred = hold["prediction"]
    if (not _source_block(pred) or not inventory or inventory.get("held_conflicts")
            or hold.get("motion_authorized") is not False or hold.get("entry_authorized") is not False):
        return None
    seed = pred.get("home_joint_sample")
    if not preview and (not seed or scene is None or now is None or not math.isfinite(now)):
        return None
    base, home, _ = motion
    tol = 1000*min(layout["observation_tolerance_m"].values())
    source = 1000*np.asarray(hold["source_ots_m"])
    target = hold["target_ots_m"]

    def same_role(m):
        return all(m[k] == hold[k] for k in ("color","site","layer")) and math.dist(
            m["place_center_ots_m"],target)*1000 <= tol

    plan = plan_stack9(layout, inventory, geometry, next_only=True, eligible_first=lambda m: same_role(m)
                       and math.dist(m["source_center_ots_m"],hold["source_ots_m"])*1000 <= tol)
    if plan["status"] != "ready":
        return None
    move = plan["moves"][0]
    if preview:
        cubes = snapshot_cubes(layout,base,move,dict(inventory,last_exposure_s=inventory["observed_at_s"]),"preview")
    else:
        measured, check = scene.local_inspection(geometry,move,now=now)
        if not measured:
            return None
        ev = check["evidence"]
        review = TransferScope(layout,geometry,move,1000*np.array(base.inverse().point(home.position))).review(
            inventory,ev["window_observations"],hidden_base=ev.get("support_memory",{}).get("used",False))
        if review["conflicts"] or review["deferred_count"]:
            return None
        cubes,_,_ = current_cubes(layout,base,inventory,move,ev,"advice",now)
    # A different observation can invalidate the earlier HOLD. Do not direct
    # someone to move a block that can already be picked in the current scene.
    def test(m, objects):
        path = build_transfer(m,layout,*motion)
        return forecast_case(make_case(layout,base,m,path,1,objects,home_sample=seed),layout)

    original = test(move,cubes)
    if not _source_block(original):
        return None
    roles = [x for x in original["scene"] if x["source"]]
    if len(roles)!=1 or not roles[0]["visible"] or roles[0]["site"] is not None:
        return None
    # Only hypothetical copies change. Keep even occluded non-source obstacles.
    trial = deepcopy(inventory)
    track = next(t for t in trial["tracks"] if t["object_id"]==move["object_id"])
    def selected(m):
        return same_role(m) and m["object_id"]==move["object_id"]
    obstacles = deepcopy(cubes)
    block = next(c for c in obstacles if c["is_source"])
    home_mm = 1000*np.array(base.inverse().point(home.position))
    points = _options(layout,geometry,original["scene"],source,home_mm)
    for attempt, (_, site, dx, dz, point) in enumerate(points,1):
        track["xyz_mm"] = point.tolist()
        variant = plan_stack9(layout,trial,geometry,eligible_first=selected,next_only=True)
        if variant["status"]!="ready" or variant["site_prefix_layers"]!=plan["site_prefix_layers"]:
            continue
        candidate = variant["moves"][0]
        block["center_m"] = list(base.point(candidate["source_center_ots_m"]))
        try:
            prediction = test(candidate, obstacles)
        except ValueError:
            continue
        if prediction["blocked"] or prediction["status"] != CLEAR:
            continue
        return dict(anchor=site,offset_xz_mm=[dx,dz],center_mm=point.round(1).tolist(),
                    sites_xz_mm={s["id"]:[round(s["surface_center_xyz"][i]*1000) for i in (0,2)]
                                 for s in layout["sites"]},
                    tested=attempt, reserve_mm=round(prediction["reserve_mm"],2),
                    status=prediction["status"], source_status=original["status"],
                    basis="nominal_preview" if preview else "measured_home", hypothetical=True,
                    motion_authorized=False,entry_authorized=False,person_checked=False)
    return None


def staging_advice(layout, geometry, motion, inventory, hold, *, scene=None, now=None, preview=False):
    """Optional and veto-only. Missing or inconsistent evidence means no location."""
    try:
        return _find(layout,geometry,motion,inventory,hold,scene,now,preview)
    except (KeyError,TypeError,ValueError,IndexError,OSError,StopIteration):
        return None
