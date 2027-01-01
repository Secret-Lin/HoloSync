"""Offline Stack9 perimeter, work height, Home and reach screening. No robot I/O."""
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0,str(ROOT))

from holosync.home_recovery_geometry import WORK_TRANSIT_M
from holosync.rizon_home import PICK_BASE_RADIUS_MM
from holosync.rizon_stack9_motion import TRAVEL_GAP_MM, preview_survey_transfer
from holosync.spatial import RigidTransform, rotate
from holosync.stack9_scene import load_base_context
from holosync.stack9_twin import check_model
from holosync.stack9_surface import PanelSurvey, last_perimeter, fit_plane, observation_geometry, qr_axes
from holosync.station_init import DEFAULT_STATION, read_json, resolve_file
from holosync.twin_arm import solve_arm_ik, arm_fk
from holosync.twin_body_check import _SEED, _POS_MM, _ROT_DEG, _errors, _reach_failure
from holosync.twin_tool import Tool, envelope, _cube_distances
from holosync.workcell_registration import revalidate_report, measurement_digest
from tools.rizon_station_route import poses


def _static_check(point, rotation):
    pt = np.asarray(point)
    failure = _reach_failure(["static"], pt[None,:], rotation)
    if failure:
        return dict(ok=False, reach=failure)
    seeds = [_SEED, [np.arctan2(pt[1],pt[0]),-.7,0,1.4,0,.6,.8],
             [0,-.35,-.6,1.5,.2,.2,-.7], [0,.3,.3,1.8,.3,.4,.4], [0,-.5,.1,1.1,.6,.65,-.7]]
    best = math.inf
    for seed in seeds:
        q = solve_arm_ik([*pt,*rotation.as_quat()],seed,max_iterations=90)
        mm, deg = _errors(arm_fk(q)["tcp"],pt,rotation.inv())
        score = max(mm/_POS_MM,deg/_ROT_DEG)
        if score < best:
            best = score
            out = dict(ok=bool(score<=1.),xyz_base_mm=(pt*1000).tolist(),fk_mm=float(mm),fk_deg=float(deg))
            if score <= 1.:
                return out
    if not math.isfinite(best):
        raise ValueError("Nonfinite IK residual")
    return out


def _review_geometry(points, board, base, home, layout, height, travel, qr, axes, tool, qr_half):
    """All neighbouring columns are occupied simultaneously, even if already picked."""
    nb = np.asarray(travel["normal_base"])
    R = Rotation.from_quat(home.rotation)
    T = R.as_matrix()
    side = tool.side
    profiles = [envelope(tool, v) for v in np.linspace(0,1,tool.closure_steps+1)]
    names = profiles[0][0]
    centers = np.stack([p[1] for p in profiles])
    halves = np.stack([p[2] for p in profiles])
    axis = nb@T
    tilt = math.hypot(*axis[:2])
    cube_radius = side/math.sqrt(2)+tilt*side/2
    half_h = side/2+tilt*side/math.sqrt(2)
    pad = 1000*tool.soft*math.pi/(4*tool.closure_steps)
    floors = {k:np.asarray(base.point(r["surface_center_xyz"])) for k,r in points.items()}
    obstacles = [(k,i,p+nb*side*(i+.5)) for k,p in floors.items()
                 for i in range(3 if k.startswith("S") else 1)]
    qr_frame = np.vstack((Rotation.from_quat(base.rotation).apply(axes),nb))@T
    projected = centers@qr_frame.T*1000
    sizes = halves@abs(qr_frame.T)*1000
    top = max(board.inverse().point(p*.001)[2]*1000 for p in qr[:4])
    lower = height.descent_target_mm
    errors = []
    for k,p in floors.items():
        r = points[k]
        up = travel["transit_wc_height_mm"]-r["workcell_mm"][2]
        levels = [lower+i*side*1000 for i in range(3 if k.startswith("S") else 1)]
        r["static_ik"] = [_static_check(p+nb*d*.001,R) for d in levels+[up]]
        # Vertical envelope of the entire tool from open through closed.
        sweep = axis*(up-lower)/2000
        c = centers+sweep+axis*lower*.001
        b = halves+abs(sweep)
        distances = []
        for label,level,x in obstacles:
            if label == k:
                continue
            d = _cube_distances(c,b,(x-p)@T,cube_radius,half_h)[0]
            i,j = np.unravel_index(d.argmin(),d.shape)
            distances.append((float(d[i,j])*1000-pad,label,level+1,names[j]))
        gap,other,layer,part = min(distances)
        r["vertical_neighbor"] = dict(clearance_mm=gap,other=other,layer=layer,part=part)
        delta = np.maximum(np.abs(projected[:,:,:2]+r["right_down_mm"])-sizes[:,:,:2]-qr_half,0)
        dz = np.maximum(0,r["workcell_mm"][2]+lower+projected[:,:,2]-sizes[:,:,2]-top)
        qr_gap = float(np.sqrt(np.sum(delta**2,axis=2)+dz**2).min())-pad
        r["qr_gap_mm"] = qr_gap
        r["footprint_to_edge_mm"] = r["edge_distance_mm"]-1000*side/math.sqrt(2)
        if not all(item["ok"] for item in r["static_ik"]):
            errors.append(f"{k} static IK")
        if min(gap, qr_gap, r["footprint_to_edge_mm"],r["seam_distance_mm"]-1000*side/math.sqrt(2)) <= tool.margin*1000:
            errors.append(f"{k} tool, QR, seam or edge clearance")
    # Same unloaded finger-root reach bound as Home entry. Include the highest datum.
    sockets = [j for j,s in enumerate(names) if s.endswith("_socket")]
    roots = centers[0,sockets].copy()
    roots[:,2] += halves[0,sockets,2]
    low = min(float((centers[0]@axis-halves[0]@abs(axis)).min()),
              float((roots@axis).min()) - tool.soft - math.hypot(tool.width,tool.thickness)/2)
    top_band = (3*side+layout["observation_tolerance_m"]["height"])*1000
    travel["opening_to_full_stack_mm"] = travel["transit_wc_height_mm"]-travel["upper_datum_mm"]+1000*low-top_band
    travel["home_ik"] = _static_check(home.position,R)
    entry = layout["entry_via_base_m"]
    travel["entry_via_ik"] = _static_check(entry,R)
    travel["entry_via_wc_height_mm"] = float((np.asarray(entry)-base.point(board.position))@nb*1000)
    if (not travel["entry_via_ik"]["ok"] or
            travel["entry_via_wc_height_mm"] < travel["min_wc_height_mm"]):
        errors.append("Entry via pose IK or elevation")
    if not travel["home_ik"]["ok"] or travel["opening_to_full_stack_mm"]<=1000*tool.margin:
        errors.append("Observation Home IK or empty opening clearance")
    return errors


def _tool_profile(station):
    # The old contact witness binds the *tool extension* only. Neither its
    # old OTS pose nor its old site coordinates are used in the new layout.
    from holosync.rizon_check_target import read_target
    from holosync.rizon_grasp_height import load_grasp_height
    from tools.rizon_inward import station as tool_reference
    robot = station["robot"]
    ref,_ = tool_reference()
    bind = read_json(resolve_file(DEFAULT_STATION.parent,robot["grasp_center_reference"]))
    if (bind.get("operator_decision") != "accepted" or
            any(bind[k] != ref[k] for k in ("robot_serial","tool_id"))):
        raise ValueError("Unverified tool witness")
    ref.update({k:bind[k] for k in ("ots_reference_id","cube_side_mm","handeye_source_sha256")})
    table = read_target(ROOT/"grasp_check_A.csv",ref["cube_side_mm"],top_sample=5)
    height = load_grasp_height(ref,table,robot["gripper_geometry"])
    tool = Tool()
    if (tool.side*1000 != ref["cube_side_mm"] or tool.tip_beyond_tcp*1000 != height.extension_mm
            or any(robot["gripper_geometry"][f"opening_{a}_mm"] != tool.opening*1000 for a in "xy")):
        raise ValueError("Twin geometry differs from grasp profile")
    return tool,height


def _write(path, data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def replay_heights(log, sources, survey, side, tolerance):
    """Check unique exposures against measured local heights without modifying the tracker."""
    clips = {}
    with log.open(encoding="utf-8-sig") as stream:
        for line in stream:
            frame = json.loads(line)
            stamp = frame["observed_at_s"]
            if stamp is not None:
                clips[stamp] = frame["tracks"]
    ids = {c["object_id"]:c["color"] for c in sources}
    valid, deviations, margins = 0, [], []
    for stamp,tracks in clips.items():
        current = [t for t in tracks if t["last_seen"] == stamp]
        if len(current) != len(ids) or {t["object_id"]:t["color"] for t in current} != ids:
            continue
        readings = [survey.project(np.asarray(t["world_position"])*1000) for t in current]
        diff = [r["height_above_mm"]-side*500 for r in readings]
        room = [min(r["edge_distance_mm"],r["seam_distance_mm"])-side*1000/math.sqrt(2) for r in readings]
        deviations.extend(diff)
        margins.extend(room)
        valid += int(max(map(abs,diff)) <= tolerance*1000 and min(room)>0.)
    if not deviations:
        raise ValueError("No matching complete camera exposures")
    return dict(total=len(clips),valid=valid,median_bias_mm=float(np.median(deviations)),
                max_abs_height_error_mm=max(map(abs,deviations)),min_footprint_margin_mm=min(margins))


def review(scene_dir, perimeter, offsets, out, seam_x_mm, qr_half_mm):
    scene = read_json(scene_dir/"analysis.json")
    station = read_json(DEFAULT_STATION)
    workbook = resolve_file(DEFAULT_STATION.parent,station["measurements"]["workcell"])
    calibration = revalidate_report(read_json(workbook.parent/"workcell_registration.json"))
    if (scene["ots_reference_id"] != station["workcell_ots_reference_id"]
            or scene["calibration_id"] != calibration["calibration_id"]
            or measurement_digest(read_json(workbook)) != calibration["calibration_id"]
            or calibration["numerical_checks_passed"] is not True):
        raise ValueError("Camera, probe and active station must share one calibration")
    board = RigidTransform(**calibration["ots_from_workcell"])
    base,meta = load_base_context(dict(world_reference_id=scene["ots_reference_id"]))
    data = last_perimeter(perimeter)
    survey = PanelSurvey.fit(board,data[:,:3],seam_x_mm)
    normal = np.asarray(rotate(board.rotation,[0,0,1]))
    qr = np.asarray(scene["qr_corners_ots_mm"])
    ctr,axes = qr_axes(qr,normal)
    if "base_side_edge_qr_mm" in scene:
        survey = survey.with_base_edge(ctr,axes,scene["base_side_edge_qr_mm"])
    if not math.isfinite(qr_half_mm) or not qr_half_mm > np.max(abs((qr-ctr)@axes.T)):
        raise ValueError("QR envelope must include its rim")
    tool,height = _tool_profile(station)
    sources = scene["cubes"]
    if (Counter(c["color"] for c in sources) != Counter(red=4,green=4,blue=4)
            or len({c["object_id"] for c in sources}) != 12):
        raise ValueError("Expect 12 distinct tracks, four of each colour")
    if set(offsets) != {"S1","S2","S3","S4"}:
        raise ValueError("Expected four QR-relative sites")
    initial = {c["color"][0].upper()+c["object_id"][-2:]:c for c in sources}
    if len(initial) != 12:
        raise ValueError("Ambiguous short track labels")
    points = {}
    for key,c in initial.items():
        p = np.array(c["ots_mm"])
        points[key] = dict(survey.project(p),right_down_mm=((p-ctr)@axes.T).tolist(),
                           object_id=c["object_id"],color=c["color"],observed_ots_mm=p.tolist())
    for key,delta in offsets.items():
        p = ctr+np.asarray(delta)@axes
        points[key] = dict(survey.project(p),right_down_mm=delta)
    old_home = poses(stack9=True,legacy_stack9=True).home
    upper = survey.upper_datum_mm()
    home,travel = observation_geometry(board,base,old_home,height,tool.side,TRAVEL_GAP_MM,
                                       upper,PICK_BASE_RADIUS_MM)
    travel["upper_datum_mm"] = upper
    profile = dict(schema_version=1,station_id="station01",frame="ots_world",position_units="m",
        layout_kind="survey_preview",motion_authorized=False,world_reference_id=scene["ots_reference_id"],
        calibration_id=scene["calibration_id"],robot_calibration_id=meta["calibration_id"],
        cube_side_m=tool.side,table_normal_xyz=normal.tolist(),layers_bottom_to_top=["red","green","blue"],
        observation_tolerance_m=dict(planar=.010,height=.009),max_stack_offset_m=.01475,
        sites=[dict(id=k,surface_center_xyz=points[k]["surface_center_xyz"],right_down_mm=offsets[k])
               for k in sorted(offsets)],qr_corners_ots_mm=qr.tolist(),qr_half_width_mm=qr_half_mm,
        panel_survey=dict(planes=survey.planes,split_x_mm=seam_x_mm,points_workcell_mm=survey.points.tolist(),
            ots_from_workcell=asdict(board),source_sha256=hashlib.sha256(perimeter.read_bytes()).hexdigest()),
        observation_home_base_m=asdict(home),entry_base_z_m=home.position[2],
        entry_via_base_m=[*WORK_TRANSIT_M[:2],home.position[2]],
        transit_wc_height_mm=travel["transit_wc_height_mm"],grasp_above_support_mm=height.descent_target_mm)
    if "base_side_edge_qr_mm" in scene:
        profile["base_side_edge_qr_mm"] = scene["base_side_edge_qr_mm"]
    check_model(profile,station["robot"]["gripper_geometry"],station["robot"]["configured_tcp"],height)
    issues = _review_geometry(points,board,base,home,profile,height,travel,qr,axes,tool,qr_half_mm)
    replay = replay_heights(scene_dir/"live.jsonl",sources,survey,tool.side,profile["observation_tolerance_m"]["height"])
    if replay["valid"] != scene["n_frames"] or replay["valid"] != replay["total"]:
        issues.append("Incomplete or inconsistent exposure replay")
    planned = {}
    for k,c in initial.items():
        for name in offsets:
            layer = profile["layers_bottom_to_top"].index(c["color"])+1
            place = points[name]["surface_center_xyz"]+normal*(layer-.5)*tool.side
            move = dict(site=name,layer=layer,object_id=c["object_id"],color=c["color"],
                        source_center_ots_m=np.asarray(c["ots_mm"])*.001,place_center_ots_m=place)
            try:
                trial = preview_survey_transfer(move,profile,base,home,height,survey)
                planned[f"{k}_{name}"] = [asdict(a) for a in trial.actions if a.position_base_m is not None]
            except ValueError as exc:
                issues.append(f"{k} to {name}: {exc}")
    previous = [(-145,-20),(145,-20),(145,130),(-145,130)]
    old = {f"S{i}":survey.project(ctr+np.array(d)@axes)["edge_distance_mm"] for i,d in enumerate(previous,1)}
    def spacing(a,b):
        return math.dist(points[a]["right_down_mm"],points[b]["right_down_mm"])
    report = dict(motion_authorized=False,limited_to="Offline registered geometry / static IK / neighboring tool envelope",
        observed_frames=scene["n_frames"],camera_replay=replay,profile_digest=measurement_digest(profile),
        table_common_fit=fit_plane(survey.points),probe_rmse_mm=data[:,3].tolist(),
        qr_center_above_white_mm=survey.project(ctr)["height_above_mm"],
        previous_site_edge_mm=old,travel=travel,points=points,issues=issues,planned_pairs=len(planned),
        min_cube_distance_mm=min(spacing(a,b) for a,b in combinations(initial,2)),
        min_site_distance_mm=min(spacing(a,b) for a,b in combinations(offsets,2)),
        min_cube_to_site_mm=min(spacing(a,b) for a in initial for b in offsets))
    out.mkdir(exist_ok=True,parents=True)
    _write(out/"survey.preview.json",profile)
    _write(out/"geometry.json",report)
    _write(out/"paths.preview.json",dict(motion_authorized=False,units="m",frame="rizon_base",paths=planned))
    _write(out/"local_heights.json",{k:v["workcell_mm"][2] for k,v in points.items()})
    _write(out/"site_offsets.json",offsets)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scene",type=Path,required=True,help="Recorded camera scene with analysis.json")
    ap.add_argument("--perimeter",type=Path,required=True,help="Last Motive session must be the ordered perimeter")
    ap.add_argument("--offsets",type=Path,required=True,help="Four sites in QR right/down mm")
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--seam-x-mm",type=float,required=True)
    ap.add_argument("--qr-half-mm",type=float,required=True,help="QR square including white rim")
    args = ap.parse_args()
    result = review(args.scene,args.perimeter,read_json(args.offsets),args.output,args.seam_x_mm,args.qr_half_mm)
    print(f"Offline survey | {result['planned_pairs']}/48 transfer geometries | {args.output}")
    for name,item in result["points"].items():
        print(f"{name} | floor {item['workcell_mm'][2]:.2f} mm | edge {item['edge_distance_mm']:.1f} mm | "
              f"QR {item['qr_gap_mm']:.1f} mm | neighbors {item['vertical_neighbor']['clearance_mm']:.1f} mm")
    if result["issues"]:
        raise SystemExit(", ".join(result["issues"]))
