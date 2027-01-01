"""Reviewed station01 panel survey. This binds geometry, never operator consent."""
from functools import lru_cache
import math
from pathlib import Path

import numpy as np

from .spatial import RigidTransform, rotate
from .stack9_surface import PanelSurvey, observation_geometry, qr_axes
from .stack9_reviewed_layout import registered_layout
from .station_init import DEFAULT_STATION, read_json, resolve_file
from .workcell_registration import measurement_digest, revalidate_report

LAYOUT = DEFAULT_STATION.parent / "rgb_stack12.surveyed.station01.json"
KIND = "surveyed_panels"
DIGEST = "98a00a95437f1c119d273a916d3f2bc188ab74bd53b5cacacce713f7cb7f75bc"
WORLD = "station01-motive-20261224-probe01"
OBSERVATION = (.31549361153546696,-.2919904885344351,.160)
VIA = (.6984051861958523,-.04069468507627347,.160)


def survey_for(layout):
    """Decode the small immutable survey from the approved geometry only."""
    layout = registered_layout(layout)
    if layout.get("layout_kind") != KIND or measurement_digest(layout) != DIGEST:
        raise ValueError("Stack9 survey or targets differ from approved station01 geometry")
    return _approved_survey()


@lru_cache(maxsize=1)
def _approved_survey():
    from .rgb_stack9 import load_layout
    layout = load_layout(LAYOUT)
    if measurement_digest(layout) != DIGEST:
        raise ValueError("Installed panel survey differs from the reviewed layout")
    raw = layout["panel_survey"]
    board = RigidTransform(**raw["ots_from_workcell"])
    xyz = np.asarray(raw["points_workcell_mm"])
    survey = PanelSurvey.fit(board, [np.asarray(board.point(p*.001))*1000 for p in xyz],
                             raw["split_x_mm"])
    survey.points.setflags(write=False)
    n = np.asarray(rotate(board.rotation, (0,0,1)))
    center,axes = qr_axes(layout["qr_corners_ots_mm"],n)
    if not np.allclose(layout["table_normal_xyz"],n,rtol=0,atol=1.e-9):
        raise ValueError("Survey normal differs from registered workcell")
    if "base_side_edge_qr_mm" in layout:
        survey = survey.with_base_edge(center,axes,layout["base_side_edge_qr_mm"])
    for s in layout["sites"]:
        p = survey.project(center+np.asarray(s["right_down_mm"])@axes)
        if not np.allclose(p["surface_center_xyz"],s["surface_center_xyz"],rtol=0,atol=1.e-9):
            raise ValueError("Stack site does not match QR and panel survey")
    return survey


def footprint_info(layout, survey, xyz):
    """Both source and actual destination must fit, including the seam and QR rim."""
    from .twin_tool import Tool
    pt = np.asarray(xyz)*1000
    info = survey.project(pt)
    center,axes = qr_axes(layout["qr_corners_ots_mm"],layout["table_normal_xyz"])
    gap_qr = np.linalg.norm(np.maximum(0.,np.abs((pt-center)@axes.T)-layout["qr_half_width_mm"]))
    radius = 1000*(layout["cube_side_m"]/math.sqrt(2.) + Tool().margin)
    limits = ((info["edge_distance_mm"],"outside measured perimeter"),
              (info["seam_distance_mm"],"panel seam"),(gap_qr,"QR footprint"))
    return dict(info,qr_distance_mm=float(gap_qr),
                issue=next((label for gap,label in limits if gap<=radius),None))


def check_footprint(layout, survey, xyz):
    return footprint_info(layout,survey,xyz)["issue"] is None


def tool_profile(station):
    """Reuse the installed tool's contact calibration without its historical base or world."""
    from .rizon_check_target import read_target
    from .rizon_grasp_height import load_grasp_height
    from .twin_tool import Tool
    from tools.rizon_inward import station as tool_reference
    robot = station["robot"]
    ref,_ = tool_reference()
    bind = read_json(resolve_file(DEFAULT_STATION.parent,robot["grasp_center_reference"]))
    if (bind.get("kind") != "operator_accepted_grasp_center" or bind.get("operator_decision") != "accepted"
            or any(bind[k] != ref[k] for k in ("robot_serial","tool_id"))):
        raise ValueError("Unverified tool witness")
    ref.update({k:bind[k] for k in ("ots_reference_id","cube_side_mm","handeye_source_sha256")})
    table = read_target(DEFAULT_STATION.parents[1]/"grasp_check_A.csv",ref["cube_side_mm"],top_sample=5)
    height = load_grasp_height(ref,table,robot["gripper_geometry"])
    tool = Tool()
    if (tool.side*1000 != ref["cube_side_mm"] or tool.tip_beyond_tcp*1000 != height.extension_mm
            or any(robot["gripper_geometry"][f"opening_{a}_mm"] != tool.opening*1000 for a in "xy")):
        raise ValueError("Twin geometry differs from grasp profile")
    return tool,height


def context(layout, geometry):
    """Revalidate current source measurements, physical tool and guest reference at startup."""
    from .rizon_home import PICK_BASE_RADIUS_MM
    from .rizon_stack9_motion import TRAVEL_GAP_MM
    from .stack9_scene import load_base_context
    from .stack9_twin import check_model
    from tools.rizon_station_route import poses
    survey = survey_for(layout)
    station = read_json(DEFAULT_STATION)
    book = resolve_file(DEFAULT_STATION.parent,station["measurements"]["workcell"])
    report = revalidate_report(read_json(book.parent/"workcell_registration.json"))
    if (station["workcell_ots_reference_id"] != WORLD or station["ots_reference_id"] != WORLD
            or report["source_measurements"]["ots_reference_id"] != WORLD
            or report["numerical_checks_passed"] is not True
            or report["calibration_id"] != layout["calibration_id"]
            or measurement_digest(read_json(book)) != layout["calibration_id"]
            or RigidTransform(**report["ots_from_workcell"]) != survey.ots_from_workcell):
        raise ValueError("Workcell or Motive reference changed since the accepted panel survey")
    base, binding = load_base_context(layout)
    if (binding["calibration_id"] != layout["robot_calibration_id"]
            or station["robot"]["gripper_geometry"] != geometry):
        raise ValueError("Changed robot or tool since the accepted panel survey")
    tool, height = tool_profile(station)
    check_model(layout,geometry,station["robot"]["configured_tcp"],height)
    route = poses(stack9=True)
    recorded = RigidTransform(**layout["observation_home_base_m"])
    home, details = observation_geometry(survey.ots_from_workcell,base,route.home,height,
        tool.side,TRAVEL_GAP_MM,survey.upper_datum_mm(),PICK_BASE_RADIUS_MM)
    if (recorded != home or route.home != home or route.home.position != OBSERVATION
            or route.work.position != VIA or route.work.rotation != home.rotation
            or tuple(layout["entry_via_base_m"]) != VIA or route.above != OBSERVATION
            or abs(details["transit_wc_height_mm"]-layout["transit_wc_height_mm"]) > 1.e-5
            or layout["grasp_above_support_mm"] != height.descent_target_mm):
        raise ValueError("Stack9 controller and surveyed transit geometry differ")
    return (base, home, height), dict(binding,scope="stack12_surveyed_panels",survey_digest=DIGEST,
        site_surface_ots_m=[s["surface_center_xyz"] for s in layout["sites"]],
        home_xyz_m=list(home.position),source_witness=height.source_capture)
