"""A counterfactual collision clip for camera-only Stack9 preflight.

Only a detached overlay can leave this module. No altered task, track, report,
or controller command is returned to the live scene.
"""
import math

import numpy as np
from scipy.spatial.transform import Rotation

from .stack9_station_profile import footprint_info, survey_for
from .stack9_twin import CLEAR, preview
from .twin_tool import Tool


def _counterfactual(layout, base, row, move, transfer):
    tool = Tool()
    source = np.array(move["source_center_ots_m"],float)
    normal = np.asarray(layout["table_normal_xyz"],float)
    survey = survey_for(layout) if layout.get("layout_kind")=="surveyed_panels" else None
    if (row.get("status")!="in_progress" or not math.isfinite(row["observed_at_s"])
            or source.shape!=(3,) or not np.isfinite(source).all()
            or not math.isclose(np.linalg.norm(normal),1.,abs_tol=1.e-6)
            or row.get("calibration_id",layout["calibration_id"])!=layout["calibration_id"]
            or not math.isclose(layout["cube_side_m"],tool.side)):
        return None
    tracks = row["tracks"]
    if any(not t.get("visible",True) or t["object_id"].startswith("held:") for t in tracks):
        return None
    if row.get("scope")=="stationary_inventory_window":
        counts = row["observations_per_position"]
        if len(counts)!=len(tracks) or min(counts)<4:
            return None
    # Re-screen the real candidate unchanged. A rejected candidate cannot be
    # presented as a successful task followed by a hypothetical collision.
    original = preview(layout,base,row,move,transfer)
    if (original["blocked"] or original["status"]!=CLEAR or not original["arm"]["ik_valid"]):
        return None
    scene = original["scene"]
    if not any(c["source"] and move["object_id"] in (c["id"],t.get("measured_handle"))
               for c,t in zip(scene,tracks,strict=True)):
        return None
    anchor = np.asarray(layout["sites"][0]["surface_center_xyz"])
    def floor(point):
        if survey is not None:
            return np.asarray(survey.project(point*1000)["surface_center_xyz"])
        return point-normal*((point-anchor)@normal)

    xyz = np.asarray([c["center_ots_m"] for c in scene])
    candidates = [i for i,c in enumerate(scene) if not c["source"] and c["site"] is None
                  and abs((xyz[i]-floor(xyz[i]))@normal-tool.side/2)
                  <= layout["observation_tolerance_m"]["height"]]
    if not candidates:
        return None
    axes = (Rotation.from_quat(base.rotation).inv() * Rotation.from_quat(transfer.home.rotation)
            * Rotation.from_euler("z",tool.mount_yaw_deg,degrees=True)).as_matrix()
    # Use the centreline of each open finger. Respect the real board footprint
    # and avoid visually overlapping any *actual* block, even the virtual donor.
    radius = (tool.opening+tool.thickness)/2
    minimum = math.sqrt(2.)*tool.side+tool.margin
    options = []
    for axis in (axes[:,0],axes[:,1],-axes[:,0],-axes[:,1]):
        point = floor(source+radius*axis) + normal*(tool.side/2)
        if survey is not None and footprint_info(layout,survey,point)["issue"]:
            continue
        delta = xyz-point
        gaps = np.linalg.norm(delta-np.outer(delta@normal,normal),axis=1)
        if min(gaps)<minimum:
            continue
        i = min(candidates,key=lambda j:(gaps[j],j))
        options.append((float(gaps[i]),i,point))
    for _,i,point in sorted(options,key=lambda x:x[0]):
        moved = list(tracks)
        moved[i] = dict(tracks[i],xyz_mm=(point*1000).tolist())
        report = preview(layout,base,dict(row,tracks=moved),move,transfer,include_preview=True)
        hit = report["first"] or {}
        clip = report["twin_preview"]
        if (report["blocked"] and report["status"]=="predicted_overlap"
                and hit.get("obstacle")==scene[i]["id"] and hit["phase"]=="down_to_source"
                and hit["part"].startswith("finger_") and hit.get("grade")=="core_overlap"
                and clip["hit_kind"]=="contact_estimate" and clip["hit_m"] and clip["frames"]):
            return dict(clip,demo_only=True,motion_authorized=False,
                        demo_color=scene[i]["color"],demo_obstacle_m=point.tolist())
    return None


def demo_collision(layout, base, row, move, transfer):
    """Return a verified, hypothetical finger collision or omit the optional clip."""
    try:
        return _counterfactual(layout,base,row,move,transfer)
    except (ValueError, TypeError, KeyError, AttributeError, IndexError, OSError, ArithmeticError):
        return None
