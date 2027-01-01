"""Generate one camera-selected pick/place in the configured TCP frame, without device I/O."""
from dataclasses import dataclass
import math

import numpy as np

from .rizon_home import PICK_BASE_RADIUS_MM
from .home_recovery_geometry import STATION_ABOVE_M, LEGACY_ABOVE_M
from .rgb_stack9 import work_surface_offset_m
from .stack9_column import ColumnRules
from .stack9_reviewed_layout import registered_layout
from .spatial import RigidTransform, rotate


TRAVEL_GAP_MM = 30.
_GUEST_ENVELOPE_M = .600
_ACROSS_LEG_M = .590


@dataclass(frozen=True)
class Action:
    name: str
    command: str
    position_base_m: tuple | None = None


@dataclass(frozen=True)
class Transfer:
    object_id: str
    color: str
    site: str
    layer: int
    home: RigidTransform
    overhead_home: RigidTransform
    transit_tcp_height_m: float
    actions: tuple


def _vector(value):
    xyz = np.array(value, dtype=float)
    if xyz.shape != (3,) or not np.all(np.isfinite(xyz)):
        raise ValueError("Expected three finite coordinates")
    return xyz


def _transit_plane(layout, base_from_ots, home, grasp_height, travel_gap_mm, *, direct=False):
    # Use one surveyed plane for the whole batch. S1/S2/S3 surface coordinates
    # are individually rounded; a change of destination must not move Home.
    sites = {row["id"]: row["surface_center_xyz"] for row in registered_layout(layout)["sites"]}
    anchor = _vector(sites["S1"])
    normal = _vector(layout["table_normal_xyz"])
    if not math.isclose(float(np.linalg.norm(normal)), 1., abs_tol=1e-6):
        raise ValueError("Expected surveyed unit table normal")
    side = layout["cube_side_m"]
    if not math.isfinite(side) or side <= 0:
        raise ValueError("Expected measured cube side in metres")
    if not math.isfinite(travel_gap_mm) or travel_gap_mm <= 0:
        raise ValueError("Expected positive transit clearance")
    tcp_above_support = grasp_height.descent_target_mm * .001
    if not 0 < grasp_height.raise_mm <= tcp_above_support * 1000:
        raise ValueError("Expected raised four-finger tool profile")
    # Clear a full tower with either the held cube or the extended open tips.
    travel_height = 3*side + max(tcp_above_support, grasp_height.extension_mm*.001) + travel_gap_mm*.001
    # A lower work surface changes the pick and placement endpoints. Keep the
    # horizontal path at the old height.
    travel_height -= min(0., work_surface_offset_m(layout))
    n_base = _vector(rotate(base_from_ots.rotation, normal))
    tool_down = _vector(rotate(home.rotation, [0., 0., 1.]))
    if -float(tool_down @ n_base) < math.cos(math.radians(5.)):
        raise ValueError("Saved Home tool orientation is incompatible with the registered table normal")
    home_ots = _vector(base_from_ots.inverse().point(home.position))
    home_height = float((home_ots - anchor) @ normal)
    lift = travel_height - home_height
    standby = home
    if direct:
        # The recorded sites round independently to nanometres. Keep the signed
        # observation pose exactly, and project the other points on the original
        # surveyed plane, not on a second plane through the rounded Home XYZ.
        if not abs(lift) <= 1.e-9:
            raise ValueError("Stack9 observation Home does not match the surveyed transit plane")
    elif lift > 1.e-12:  # Reusing the projected Home is idempotent up to roundoff.
        standby = RigidTransform(base_from_ots.point(home_ots + lift*normal), home.rotation)
    if math.hypot(*standby.position) > PICK_BASE_RADIUS_MM/1000:
        raise ValueError("Stack9 Home outside station base-radius envelope")
    return standby, anchor, normal, travel_height if direct else max(travel_height, home_height)


class TransferOutOfReach(ValueError):
    """A single proposed path exceeds a travel bound. Do not run that path."""


def _direct_home(home):
    # Do not grant the split-leg policy to a supplied pose merely near the station.
    if home.position not in (STATION_ABOVE_M, LEGACY_ABOVE_M):
        return False
    from tools.rizon_station_route import poses
    return home == poses(stack9=True,legacy_stack9=home.position==LEGACY_ABOVE_M).home


def stack9_home(layout, base_from_ots, home, grasp_height, travel_gap_mm=TRAVEL_GAP_MM):
    """Keep the observation Home fixed or project a legacy Home to transit height."""
    if layout.get("layout_kind") == "surveyed_panels":
        _verified_survey(layout,base_from_ots,home,grasp_height,travel_gap_mm)
        return home
    return _transit_plane(layout, base_from_ots, home, grasp_height, travel_gap_mm,
                          direct=_direct_home(home))[0]


def _verified_survey(layout, base_from_ots, home, grasp_height, travel_gap_mm):
    from .stack9_station_profile import survey_for
    survey = survey_for(layout)
    if (home != RigidTransform(**layout["observation_home_base_m"]) or home.position != STATION_ABOVE_M
            or not _direct_home(home) or grasp_height.descent_target_mm != layout["grasp_above_support_mm"]
            or travel_gap_mm < TRAVEL_GAP_MM):
        raise ValueError("Wrong surveyed station Home, tool or transit clearance")
    ref = survey.ots_from_workcell
    xyz = ref.inverse().point(base_from_ots.inverse().point(home.position))
    if abs(1000*xyz[2]-layout["transit_wc_height_mm"])>1.e-6:
        raise ValueError("Surveyed Home is not on the approved transit plane")
    return survey


def _check_direct_segments(actions, home):
    """Mirror the guest's fixed references. Midpoints do not add protocol actions."""
    reference = previous = home.position
    for action in actions:
        goal = action.position_base_m
        if goal is None:
            continue
        across = action.command == "STACK_ACROSS"
        length = math.dist(previous, goal)
        if across and length > 2 * _ACROSS_LEG_M:
            raise TransferOutOfReach(f"{action.name}: exceeds two horizontal legs")
        endpoints = [goal]
        if across and length > _ACROSS_LEG_M:
            endpoints.insert(0, tuple((a+b)/2 for a, b in zip(previous, goal)))
        for point in endpoints:
            if max(math.dist(previous, point), math.dist(reference, point)) > _GUEST_ENVELOPE_M:
                raise TransferOutOfReach(f"{action.name}: TCP outside guest segment envelope")
            previous = point
            # A settled midpoint or horizontal destination starts a new local
            # envelope. Descent, IO and withdrawal share the same reference.
            if across or action.name in ("lift_loaded", "withdraw"):
                reference = point


def build_transfer(move, layout, base_from_ots, home, grasp_height, travel_gap_mm=TRAVEL_GAP_MM):
    """Source is a cube on the table. Target height is relative to that layer's support."""
    if layout.get("layout_kind") == "surveyed_panels":
        survey = _verified_survey(layout,base_from_ots,home,grasp_height,travel_gap_mm)
        return _transfer(move,layout,base_from_ots,home,grasp_height,travel_gap_mm,survey=survey)
    if "panel_survey" in layout or layout.get("layout_kind") == "survey_preview":
        raise ValueError("Survey preview requires a matching station controller before live use")
    return _transfer(move, layout, base_from_ots, home, grasp_height, travel_gap_mm)


def preview_survey_transfer(move, layout, base_from_ots, home, grasp_height, survey):
    """Offline-only replay. The live controller still fixes its own Home."""
    if layout.get("layout_kind") != "survey_preview" or layout.get("motion_authorized") is not False:
        raise ValueError("Expected an unarmed survey layout")
    return _transfer(move, layout, base_from_ots, home, grasp_height, TRAVEL_GAP_MM, survey=survey)


def _transfer(move, layout, base_from_ots, home, grasp_height, travel_gap_mm, *, survey=None):
    color, layer = move["color"], move["layer"]
    sites = {row["id"]: row["surface_center_xyz"] for row in layout["sites"]}
    if (type(layer) is not int or not 1 <= layer <= 3 or color != layout["layers_bottom_to_top"][layer-1]
            or move["site"] not in sites):
        raise ValueError("Wrong destination layer, site or color")
    direct = survey is not None or _direct_home(home)
    standby, datum, normal, travel_height = _transit_plane(
        layout, base_from_ots, home, grasp_height, travel_gap_mm, direct=direct and survey is None)
    if survey is not None:
        if standby != home:
            raise ValueError("Survey Home is below the required travel plane")
        reference = _vector(survey.ots_from_workcell.position)
        if not np.allclose(normal,rotate(survey.ots_from_workcell.rotation,[0,0,1]),atol=1.e-9,rtol=0):
            raise ValueError("Wrong survey normal")
        h = float((_vector(base_from_ots.inverse().point(home.position))-reference) @ normal)
        minimum = (3*layout["cube_side_m"] + .001*(survey.upper_datum_mm() + travel_gap_mm
                   + max(grasp_height.descent_target_mm,grasp_height.extension_mm)))
        if h < minimum:
            raise ValueError("Survey Home below the upper table reference")
    anchor = _vector(sites[move["site"]])
    side = layout["cube_side_m"]
    source = _vector(move["source_center_ots_m"])
    place = _vector(move["place_center_ots_m"])
    # Normally the command and the intended supported centre coincide. The
    # one-green experiment additionally checks the independent TCP path and
    # predicted load without moving the physical support in the obstacle map.
    command = place
    landing = place
    if "s4_trial" in move:
        from .stack9_green_trial import validate_trial_move
        landing = validate_trial_move(layout,move)
        place = _vector(move["s4_trial"]["support_goal_ots_m"])
    if "nominal_stack" in move:
        from .stack9_nominal import validate_nominal_move
        landing = validate_nominal_move(layout,move)
        place = _vector(move["nominal_stack"]["support_goal_ots_m"])
    pick_datum = anchor
    if survey is not None:
        from .stack9_station_profile import check_footprint
        if (layout.get("layout_kind") == "surveyed_panels"
                and not all(check_footprint(layout,survey,p) for p in (source,place,command,landing))):
            raise TransferOutOfReach("Source or destination crosses the measured edge, seam or QR")
        pick_datum = _vector(survey.project(1000*source)["surface_center_xyz"])
        goal = survey.project(1000*anchor)
        if abs(goal["height_above_mm"]) > 1.e-5:
            raise ValueError("Site differs from the surveyed panel")
    source_height = np.dot(source - pick_datum, normal)
    if abs(source_height - side / 2) > layout["observation_tolerance_m"]["height"]:
        raise ValueError("Pick source is not on the surveyed tabletop")
    # The plan may use the observed support center when placing onto a tower.
    expected = anchor + (layer - .5) * side * normal
    error = place - expected
    rules = ColumnRules(layout)
    offset = rules.lateral(error*1000)
    if abs(error @ normal)*1000 > rules.height or offset > rules.limit:
        raise ValueError("Destination is outside its site/layer")
    if move["site"] in rules.reviewed:
        # A reviewed column is a measured support, never an alternative site
        # for dropping red. Bind every higher landing to its measured neighbours.
        support = np.asarray(move.get("support_centers_ots_m",[]),dtype=float)*1000
        if (layer < 2 or support.shape != (layer-1,3) or not np.isfinite(support).all()
                or not all(rules.candidate(p-anchor*1000,i)
                           and rules.inside_registered(move["site"],p,i) for i,p in enumerate(support))
                or not rules.inside_registered(move["site"],place*1000,layer-1)
                or not rules.chain([*support,place*1000])
                or rules.lateral(place*1000-support[-1]) > 1.e-6):
            raise ValueError("Reviewed destination requires measured supports inside the registered column")
    elif offset > rules.planar:
        # Only blue can require a target beyond the base circle. Bind it
        # to an actual supported green, never to a free-form waypoint.
        pair = np.asarray(move.get("support_centers_ots_m",[]),dtype=float)*1000
        if (layer != 3 or pair.shape != (2,3) or not np.isfinite(pair).all()
                or not all(rules.candidate(p-anchor*1000,i) for i,p in enumerate(pair))
                or not rules.chain(pair) or rules.lateral(place*1000-pair[1]) > 1.e-6):
            raise ValueError("Offset blue destination requires the measured red and green support pair")
    source_floor = source - source_height * normal
    place = command
    target_support = place - .5 * side * normal
    if survey is not None:
        target_floor = _vector(survey.project(1000*place)["surface_center_xyz"])
        target_support = target_floor + (layer-1)*side*normal
    tcp_above_support = grasp_height.descent_target_mm * .001
    def overhead(p):
        return p + (travel_height - (p-datum) @ normal) * normal
    def point(p):
        return base_from_ots.point(p)
    actions = (
        Action("power", "POWER"), Action("open_empty", "OPEN"),
        Action("raise_at_home", "STACK_UP", standby.position),
        Action("above_source", "STACK_ACROSS", point(overhead(source_floor))),
        Action("down_to_source", "STACK_DOWN", point(source_floor + tcp_above_support*normal)),
        Action("grip", "CLOSE"),
        Action("lift_loaded", "STACK_UP", point(overhead(source_floor))),
        Action("carry", "STACK_ACROSS", point(overhead(target_support))),
        Action("lower_to_support", "STACK_DOWN", point(target_support + tcp_above_support*normal)),
        Action("release", "OPEN"),
        Action("withdraw", "STACK_UP", point(overhead(target_support))),
        Action("return_overhead", "STACK_ACROSS", standby.position),
    )
    for action in actions:
        position = action.position_base_m
        if position is None:
            continue
        if math.hypot(*position) > PICK_BASE_RADIUS_MM/1000:
            raise TransferOutOfReach(f"{action.name}: TCP outside station base-radius envelope")
        if not direct and max(math.dist(position, origin.position) for origin in (home, standby)) > _GUEST_ENVELOPE_M:
            raise TransferOutOfReach(f"{action.name}: TCP outside guest session envelope")
    if direct:
        _check_direct_segments(actions, home)
    return Transfer(str(move["object_id"]), color, move["site"], layer, home, standby,
                    travel_height, actions)
