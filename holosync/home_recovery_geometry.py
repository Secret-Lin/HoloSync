"""Passive station01 geometry for empty-tool Home entry and correction.

The full table is covered by a hypothetical three-layer stack for travel.
An inspected, vertical Stack9 withdrawal may start with soft fingers below
that height. This model cannot identify hooks, people, other obstacles,
actual jaw state or a safe robot link configuration.
"""
from dataclasses import dataclass, replace
from functools import lru_cache
import math
from pathlib import Path

import numpy as np

from .rgb_stack9 import load_layout, work_surface_offset_m
from .spatial import RigidTransform, multiply, rotate
from .station_init import DEFAULT_STATION, read_json
from .twin_tool import FINGERS, Tool, envelope
from .stack9_station_profile import OBSERVATION as STATION_ABOVE_M, VIA as WORK_TRANSIT_M


LEGACY_WORK_TRANSIT_M = (.6984051861958523, -.04069468507627347, .14548415909660953)
LEGACY_ABOVE_M = (.31549361153546696, -.2919904885344351, .14266136790970832)
STARTUP_LIFT_XY_M = .006


@dataclass(frozen=True)
class _Model:
    home: RigidTransform
    normal: tuple
    plane_m: float
    centers: np.ndarray
    halves: np.ndarray
    rigid: np.ndarray
    radius_m: float
    finger_roots: np.ndarray
    root_radius_m: float
    finger_reach_m: float
    stack_m: float
    height_band_m: float
    margin_m: float
    surface_offset_m: float
    surveyed: bool


@lru_cache(maxsize=1)
def prepare_model() -> _Model:
    """Validate fixed references once before starting the session heartbeat."""
    try:
        # Use the active station reference even for a standalone empty entry.
        # The nonpersistent route still has its own fixed transit waypoints.
        from tools.rizon_park import station
        from tools.rizon_stack9 import LAYOUTS, motion_context
        from .stack9_twin import check_model
        home = station().park
        from .stack9_station_profile import WORLD, context, survey_for
        station_spec = read_json(DEFAULT_STATION)
        robot = station_spec["robot"]
        geometry = robot["gripper_geometry"]
        survey = None
        if station_spec["ots_reference_id"] == WORLD:
            layout = load_layout(LAYOUTS["surveyed"])
            (base, _, height), _ = context(layout, geometry)
            survey = survey_for(layout)
        else:
            layout = load_layout(LAYOUTS["qr"])
            if layout.get("layout_kind") != "dual_qr" or len(layout["sites"]) != 4:
                raise ValueError("Expected the four-site station01 QR layout")
            witness = Path(__file__).resolve().parents[1]/"artifacts/rgb_stack9/pick_20261209_210155_376525"
            (base, _, height), _ = motion_context(layout, geometry, s1_session=witness)
        check_model(layout, geometry, robot["configured_tcp"], height)
        normal = np.asarray(rotate(base.rotation, layout["table_normal_xyz"]))
        if not math.isclose(float(np.linalg.norm(normal)), 1., abs_tol=1.e-6):
            raise ValueError("Invalid table normal")
        normal /= np.linalg.norm(normal)
        # Site XYZ already includes the surveyed work-surface adjustment.
        plane = max(float(normal @ base.point(s["surface_center_xyz"])) for s in layout["sites"])
        if survey is not None:
            plane = max(plane, float(normal @ base.point(survey.ots_from_workcell.position))
                        + survey.upper_datum_mm()*.001)
        tool = Tool()
        names, centers, halves = envelope(tool, 0.)
        required = {"adapter", "rail_0", "rail_1", *(f"marker_{i}" for i in range(5))}
        required.update(f"{finger}_{part}" for finger in FINGERS for part in ("socket",1,2,3,4,5))
        if (not required.issubset(names) or centers.shape != (len(names), 3) or halves.shape != centers.shape
                or not np.isfinite(centers).all() or not np.isfinite(halves).all()
                or not np.all(halves > 0) or tool.mount_yaw_deg != 0. or not math.isfinite(plane)):
            raise ValueError("Invalid open-gripper geometry")
        # Bound every point of all boxes, including the adapter and EE markers.
        # Keep at least the lever used by HOME_TURN in the controller.
        radius = max(.300, float(np.linalg.norm(np.abs(centers)+halves,axis=1).max()))
        # Only the soft sections of the empty fingers can
        # withdraw from below the hypothetical stack. Include every socket,
        # mount, marker and any additional part in the rigid check.
        soft = {f"{f}_{n}" for f in FINGERS for n in range(1,6)}
        rigid = np.array([name not in soft for name in names])
        if len(set(names))!=len(names) or not soft.issubset(names):
            raise ValueError("Invalid finger sections")
        # The loaded closure=1 shape in twin_tool assumes a 29.5 mm cube.
        # For an unloaded, unobserved stroke, bound each flexible section by
        # a sphere about its socket tip. This assumes an inextensible centreline
        # and the catalog cross section. It cannot account for extra fittings,
        # a held object, inflation beyond that section, or a snagged finger.
        sockets = [names.index(f"{finger}_socket") for finger in FINGERS]
        roots = centers[sockets].copy()
        roots[:,2] += halves[sockets,2]
        root_radius = float(np.linalg.norm(roots,axis=1).max())
        reach = tool.soft + math.hypot(tool.width,tool.thickness)/2
        if not math.isfinite(reach) or not 0 < root_radius < root_radius+reach <= radius:
            raise ValueError("Unverified empty finger reach")
        roots.setflags(write=False)
        rigid.setflags(write=False)
        centers, halves = centers.copy(), halves.copy()
        centers.setflags(write=False)
        halves.setflags(write=False)
        return _Model(home, tuple(map(float, normal)), plane, centers, halves, rigid, radius,
                      roots, root_radius, reach,
                      len(layout["layers_bottom_to_top"])*tool.side,
                      layout["observation_tolerance_m"]["height"], tool.margin,
                      work_surface_offset_m(layout), survey is not None)
    except (ImportError, OSError, KeyError, TypeError, ArithmeticError, AttributeError, SyntaxError,
            IndexError, RuntimeError, ValueError) as exc:
        raise ValueError(f"Home recovery model or reference unavailable: {exc}") from exc


def _angle(a, b):
    relative = multiply(a.rotation, b.inverse().rotation)
    return 2*math.atan2(math.hypot(*relative[:3]), abs(relative[3]))


def _lowest_offset(model, pose, *, rigid=False):
    # Support of each oriented box along the surveyed normal, relative to TCP.
    axis = np.asarray(rotate(pose.inverse().rotation, model.normal))
    bounds = model.centers @ axis - model.halves @ np.abs(axis)
    return float((bounds[model.rigid] if rigid else bounds).min())


def _floor(model, pose, *, rigid=False):
    h = math.fsum(x*y for x,y in zip(model.normal,pose.position)) - model.plane_m
    floor = h + _lowest_offset(model,pose,rigid=rigid)
    if not math.isfinite(floor):
        raise ValueError("Nonfinite entry geometry")
    return floor


def _entry_floor(model, pose, open_at_home, chord=0.):
    """Minimum clearance against the table for this endpoint and its arc."""
    # Preserve the original whole-tool bound, including straight fingers.
    floor = _floor(model,pose) - model.radius_m*chord
    if not open_at_home:
        return floor
    axis = np.asarray(rotate(pose.inverse().rotation,model.normal))
    h = math.fsum(x*y for x,y in zip(model.normal,pose.position)) - model.plane_m
    # A sphere has rotation-invariant support. Only its centre sweeps an
    # arc about the TCP. Use the furthest socket for that displacement.
    swept = (h + float((model.finger_roots @ axis).min())
             - model.finger_reach_m - model.root_radius_m*chord)
    if not math.isfinite(swept):
        raise ValueError("Nonfinite empty finger envelope")
    return min(floor,swept)


def _lift_floor(model, pose):
    """Downward reach of all finger states during a straight empty-tool lift.

    Bound the centreline by its entire length in the direction of the table.
    Each section of the calibrated twin has its width and rib thickness in
    the tool XY plane, including at intermediate closure. Project that radial
    section onto the table normal. This does not use a jaw command as feedback.
    It cannot cover a snag, a held part or a finger stretched beyond the model.
    """
    axis = np.asarray(rotate(pose.inverse().rotation, model.normal))
    height = math.fsum(x*y for x,y in zip(model.normal,pose.position)) - model.plane_m
    tool = Tool()
    section = math.hypot(tool.width,tool.thickness)/2
    bound = (height + float((model.finger_roots @ axis).min())
             - tool.soft - section*math.hypot(*axis[:2]))
    if not math.isfinite(bound):
        raise ValueError("Nonfinite vertical finger envelope")
    return min(_floor(model,pose),bound)


def _inspected_column(model, pose):
    """Maximum local stack under an inspected empty tool during vertical separation.

    None means the normal unknown-finger, full-table test already suffices.
    A smaller local height requires explicit operator inspection at START.
    No vision snapshot or previous IO write can confirm the finger state.
    """
    rigid = _floor(model, pose, rigid=True)
    if (_entry_floor(model, pose, True) > model.margin_m and
            rigid - model.stack_m - model.height_band_m > model.margin_m):
        return None
    for layers in (3, 2, 1):
        if rigid - model.stack_m * layers / 3 - model.height_band_m > model.margin_m:
            return layers
    raise ValueError("Vertical Home exit blocked: insufficient rigid clearance above a single layer")


def check_lift_xy(start, actual):
    """Radial TCP error about the fixed post-NRT line, in base XY only."""
    xy = math.dist(start.position[:2], actual.position[:2])
    if not xy < STARTUP_LIFT_XY_M - 1.e-12:
        raise ValueError(f"Home UP TCP XY limit: {1000*xy:.4f} mm (limit <6 mm)")
    return xy


def _panel_lift(model, start):
    """Certify the *entire* standing column before using the panel separation.

    On the nominal fixed-attitude lift the X support is constant and the
    minimum table gap is at the start. Cover all allowed XY deviations plus
    an independent bound for rotation and vertical end excursions. The
    original 3 mm clearance must remain after expanding the column.
    """
    from .stack9_home_arm import lift_panel_gaps
    fingers, rigid = lift_panel_gaps(start)
    panel = min(fingers, rigid) - STARTUP_LIFT_XY_M - model.margin_m
    table = (_entry_floor(model, start, True)
             - STARTUP_LIFT_XY_M * math.hypot(*model.normal[:2]) - model.margin_m)
    return dict(separated=min(panel, table) > model.margin_m,
                finger_panel_mm=1000*fingers, rigid_panel_mm=1000*rigid,
                column_panel_mm=1000*panel, column_table_mm=1000*table,
                xy_limit_mm=1000*STARTUP_LIFT_XY_M, clearance_mm=1000*model.margin_m,
                live_obstacles_checked=False, person_checked=False)


def check_vertical_exit_sample(start, actual, *, model=None, open_at_home=False, inspected_layers=None,
                               audit=None):
    """Only for Stack9's first straight UP, before and during withdrawal.

    Bound departures from the locked line, including the swept radius from
    orientation error. The operator inspects the empty fingers' vertical path.
    There is no nearby-object or gripper-state sensor in this model.
    """
    if model is None:
        model = prepare_entry_model()
    travel = WORK_TRANSIT_M[2] - start.position[2]
    axis = rotate(start.rotation, (0.,0.,1.))
    if not travel>0 or not axis[2]<0 or not model.normal[2]>0:
        raise ValueError("Invalid orientation for vertical Home exit")
    # The guest monitors the native TCP on both RDK reads. The host also
    # checks the flange-derived TCP used to position the collision geometry.
    xy = check_lift_xy(start, actual) if open_at_home else math.dist(start.position[:2],actual.position[:2])
    line_z = min(WORK_TRANSIT_M[2], max(start.position[2], actual.position[2]))
    z_excursion = abs(actual.position[2]-line_z)
    rotation_reserve = 2*model.radius_m*math.sin(_angle(start,actual)/2)
    panel = None
    if open_at_home and model.surveyed and inspected_layers is None:
        panel = _panel_lift(model,start)
    if panel and panel["separated"]:
        from .stack9_home_arm import lift_panel_gaps
        fingers, rigid = lift_panel_gaps(actual)
        if (not z_excursion+rotation_reserve < model.margin_m
                or not min(fingers,rigid) > model.margin_m):
            raise ValueError(f"Home UP twin outside surveyed corridor: fingers/panel {1000*fingers:.3f}, "
                             f"rigid/panel {1000*rigid:.3f}, Z/rotation sweep "
                             f"{1000*(z_excursion+rotation_reserve):.3f} mm")
    else:
        # Below possible stack height with no panel separation, the only
        # known free space is the operator-inspected withdrawal column.
        # Do not treat unknown clutter as free or widen that column to 6 mm.
        sweep = travel*math.hypot(*axis[:2]) + math.hypot(xy,z_excursion) + rotation_reserve
        if not sweep < model.margin_m:
            raise ValueError(f"Home UP twin outside inspected corridor: {1000*sweep:.3f} mm "
                             f"(no verified panel separation, clearance {1000*model.margin_m:g} mm)")
    local = model.stack_m
    if inspected_layers is not None:
        if (not open_at_home or type(inspected_layers) is not int or
                not 1 <= inspected_layers <= 3):
            raise ValueError("Invalid inspected vertical exit")
        local = model.stack_m * inspected_layers / 3
    floor = (_lift_floor(model,actual) if inspected_layers is not None
             else _entry_floor(model,actual,open_at_home))
    rigid_gap = _floor(model,actual,rigid=True) - local - model.height_band_m
    if not min(floor,rigid_gap) > model.margin_m:
        raise ValueError(f"Vertical Home exit blocked: table {1000*floor:.3f} mm, "
                         f"rigid parts above stack {1000*rigid_gap:.3f} mm")
    if audit is not None:
        audit.update(xy_mm=1000*xy, table_mm=1000*floor, rigid_stack_mm=1000*rigid_gap,
                     z_excursion_mm=1000*z_excursion, rotation_sweep_mm=1000*rotation_reserve,
                     geometry="surveyed_panel" if panel and panel["separated"] else "inspected_column")
        if panel and panel["separated"]:
            audit.update(finger_panel_mm=1000*fingers, rigid_panel_mm=1000*rigid)
    return rigid_gap


def check_lift_start(start, measured, from_flange, locked_check):
    """Prevent a nominally high start from silently becoming a low withdrawal."""
    model = prepare_entry_model()
    open_at_home = locked_check.get("open_at_home",False)
    for pt in (measured,from_flange):
        if math.dist(pt.position,start.position)>.002 or _angle(pt,start)>math.radians(.25):
            raise ValueError("Measured Home lift moved from the locked start")
        if locked_check["vertical_exit"]:
            check_vertical_exit_sample(start,pt,model=model,open_at_home=open_at_home,
                                       inspected_layers=locked_check.get("inspected_layers"))
        elif not _entry_floor(model,pt,open_at_home)-model.stack_m-model.height_band_m > model.margin_m:
            raise ValueError("Vertical Home exit was not inspected before START")


def check_after_up(planned, measured, from_flange, locked_check):
    """Check the measured top of UP before issuing the next fixed waypoint."""
    model = prepare_entry_model()
    segments = locked_check["segments"]
    if len(segments)<2 or segments[0]["kind"]!="UP" or abs(planned.position[2]-WORK_TRANSIT_M[2])>1.e-9:
        raise ValueError("Missing planned Home lift")
    remaining = min(s["min_stack_clearance_mm"] for s in segments[1:]) * .001
    top = model.stack_m + model.height_band_m
    # Retain the locked commands. Reserve the worst displacement due to the
    # current position and orientation residual against the remaining path.
    reserve = max(math.dist(pt.position,planned.position)
                  + 2*model.radius_m*math.sin(_angle(pt,planned)/2)
                  for pt in (measured,from_flange))
    actual = min(_entry_floor(model,pt,locked_check.get("open_at_home",False))
                 for pt in (measured,from_flange)) - top
    gap = min(actual, remaining-reserve)
    if not math.isfinite(gap) or not gap > model.margin_m:
        raise ValueError(f"Home travel blocked after UP: stack clearance {1000*gap:.3f} mm, "
                         f"margin {1000*model.margin_m:g} mm")
    return dict(actual_stack_clearance_mm=1000*actual, displacement_reserve_mm=1000*reserve,
                min_stack_clearance_mm=1000*gap, margin_mm=1000*model.margin_m)


def prepare_entry_model() -> _Model:
    """Cover the higher of the surveyed board and the QR work surface.

    The signed QR offset (-1 mm in station01) is already included in site XYZ.
    Leave the near-Home correction model and its cached references untouched.
    """
    model = prepare_model()
    plane = max(model.plane_m, model.plane_m - model.surface_offset_m)
    return replace(model, plane_m=plane)


def check_stationary_entry(start, *, stack9, open_at_home):
    """Check the footprint authorized for brake release, without constructing a route."""
    model = prepare_entry_model()
    gap = _entry_floor(model,start,open_at_home)-model.stack_m-model.height_band_m
    layers = None
    low = gap <= model.margin_m
    if low:
        if not stack9 or start.position[2]>=WORK_TRANSIT_M[2]-1.e-9:
            raise ValueError("Home entry clearance inadequate before brake release")
        if open_at_home:
            layers = _inspected_column(model,start)
        gap = check_vertical_exit_sample(start,start,model=model,open_at_home=open_at_home,
                                         inspected_layers=layers)
    if not math.isfinite(gap) or gap<=model.margin_m:
        raise ValueError("Insufficient stationary clearance before brake release")
    return dict(vertical_exit=low, inspected_layers=layers, open_at_home=open_at_home,
                stationary_gap_mm=1000*gap, margin_mm=1000*model.margin_m)


@lru_cache(maxsize=1)
def _stack9_entry_home():
    from tools.rizon_park import station
    return RigidTransform(STATION_ABOVE_M, station().home.rotation)


def check_home_open(actual_tcp: RigidTransform, from_flange: RigidTransform) -> dict:
    """Check the full empty opening sweep at the two observed TCP estimates.

    The station controller independently verifies standstill before any IO.
    """
    model = prepare_entry_model()
    home = _stack9_entry_home()
    for pt in (actual_tcp,from_flange):
        if (not isinstance(pt,RigidTransform) or math.dist(pt.position,home.position)>.002
                or _angle(pt,home)>math.radians(.25)):
            raise ValueError("Opening requires both TCP estimates at Stack9 Home")
    floor = min(_entry_floor(model,pt,True) for pt in (actual_tcp,from_flange))
    gap = floor-model.stack_m-model.height_band_m
    if not math.isfinite(gap) or not gap > model.margin_m:
        raise ValueError(f"Home opening blocked: stack clearance {1000*gap:.3f} mm, "
                         f"margin {1000*model.margin_m:g} mm")
    return dict(frame="rizon_base", scope="empty_finger_sweep_at_stack9_home",
                min_table_clearance_mm=1000*floor, min_stack_clearance_mm=1000*gap,
                finger_reach_mm=1000*model.finger_reach_m, margin_mm=1000*model.margin_m,
                person_checked=False, arm_links_checked=False, live_obstacles_checked=False)


def check_entry_path(start: RigidTransform, steps, *, stack9=False, open_at_home=False,
                     manual_stack_start=False) -> dict:
    """Screen all segments of a measured-start route to the fixed station Home.

    Call for each fresh plan before dispatch. This checks the tool envelope
    only. The controller separately enforces allowed routes and arrival.
    """
    if (not isinstance(start, RigidTransform) or not isinstance(steps, (list, tuple))
            or len(steps)<2):
        raise ValueError("Expected a measured TCP and a non-empty Home route")
    if not isinstance(open_at_home,bool) or (open_at_home and stack9 is not True):
        raise ValueError("Opening on entry is only supported at Stack9 Home")
    if manual_stack_start and (manual_stack_start is not True or not open_at_home):
        raise ValueError("Inspecting the local column is limited to manual Stack9 startup")
    model = prepare_entry_model()
    if stack9:
        # Select from the fixed station references, never trust a caller-supplied goal.
        model = replace(model, home=_stack9_entry_home())
    top = model.stack_m + model.height_band_m

    order = ("UP", "VIA_WORK", "ACROSS", "TURN", "DOWN", "LOCK")
    last = -1
    here = start
    floor = _entry_floor(model,start,open_at_home)
    vertical_exit = False
    inspected_layers = None
    travel = turn = 0.
    segments = []
    for index, step in enumerate(steps, 1):
        if (not isinstance(step, (tuple,list)) or len(step)!=2
                or not isinstance(step[0],str) or step[0] not in order
                or not isinstance(step[1],RigidTransform)):
            raise ValueError("Invalid Home entry segment")
        kind, goal = step
        rank = order.index(kind)
        if rank < last or (rank == last and kind != "TURN"):
            raise ValueError("Out-of-order Home entry segment")
        last = rank
        length = math.dist(here.position,goal.position)
        theta = _angle(here,goal)
        if not math.isfinite(length) or not math.isfinite(theta):
            raise ValueError("Nonfinite entry segment")
        end_floor = _entry_floor(model,goal,open_at_home)
        # At a fixed orientation the support height varies affinely.
        bound = min(floor,end_floor)
        if kind == "LOCK":
            if (math.dist(goal.position,model.home.position)>1.e-10
                    or _angle(goal,model.home)>1.e-9 or length>1.e-9 or theta>1.e-9):
                raise ValueError("Home entry LOCK must verify the recorded Home without a move")
            length = theta = 0.
        elif kind == "TURN":
            if length>1.e-9 or theta>math.radians(2.95)+1.e-10:
                raise ValueError("Invalid Home entry rotation about TCP")
            # For each small turn separately, every intermediate orientation
            # is at most half its angle away from a checked endpoint.
            chord = 2*math.sin(theta/4)
            bound = min(_entry_floor(model,pt,open_at_home,chord) for pt in (here,goal))
        else:
            if theta>1.e-9:
                raise ValueError("Home entry translation must hold orientation")
            theta = 0.
            dz = goal.position[2] - here.position[2]
            if kind=="UP" and stack9:
                if (index!=1 or math.dist(goal.position[:2],here.position[:2])>1.e-9
                        or abs(goal.position[2]-WORK_TRANSIT_M[2])>1.e-9):
                    raise ValueError("Stack9 UP must rise vertically to the fixed transit height")
            if kind == "VIA_WORK":
                transit = WORK_TRANSIT_M if stack9 else LEGACY_WORK_TRANSIT_M
                via = (*transit[:2], max(start.position[2], transit[2]))
                if (math.dist(goal.position, via)>1.e-9 or index>=len(steps)
                        or not isinstance(steps[index], (tuple,list)) or len(steps[index])!=2
                        or steps[index][0]!="ACROSS"):
                    raise ValueError("Unexpected work transit point or missing Home crossing")
            if ((kind=="UP" and dz<=0) or (kind=="DOWN" and dz>=0)
                    or (kind in ("VIA_WORK","ACROSS") and abs(dz)>1.e-9)):
                raise ValueError("Unexpected Home entry translation direction")
        gap = bound - top
        withdrawal = {}
        if stack9 and index==1 and kind=="UP" and gap<=model.margin_m:
            # Only the first vertical extraction may start with fingers below
            # the stack plane. Full-tool clearance is mandatory at its endpoint.
            if manual_stack_start:
                inspected_layers = _inspected_column(model, start)
                if inspected_layers is not None:
                    # Only vertical departure uses the projected all-stroke envelope.
                    # The endpoint and every later segment still include all
                    # unloaded finger shapes against a three-layer table.
                    bound = min(_lift_floor(model,start),end_floor)
            rigid_gap = check_vertical_exit_sample(start,start,model=model,open_at_home=open_at_home,
                                                   inspected_layers=inspected_layers)
            vertical_exit = True
            withdrawal = dict(initial_full_tool_stack_gap_mm=1000*(bound-top),
                              rigid_stack_clearance_mm=1000*rigid_gap,
                              end_stack_clearance_mm=1000*(end_floor-top))
            if open_at_home and model.surveyed and inspected_layers is None:
                withdrawal["lift_twin"] = _panel_lift(model,start)
            gap = min(rigid_gap,end_floor-top)
        if not math.isfinite(gap) or not gap > model.margin_m:
            raise ValueError(f"Home entry clearance inadequate at {index} {kind}: "
                             f"stack envelope {1000*gap:.3f} mm, margin {1000*model.margin_m:g} mm")
        travel += length
        turn += theta
        segments.append(dict(kind=kind, min_table_clearance_mm=1000*bound,
                             min_stack_clearance_mm=1000*gap, **withdrawal))
        here, floor = goal, end_floor
    if steps[-1][0]!="LOCK":
        raise ValueError("Home entry must finish with LOCK")
    return dict(frame="rizon_base", travel_mm=1000*travel, turn_deg=math.degrees(turn),
                sweep_radius_mm=1000*model.radius_m, segments=segments,
                min_table_clearance_mm=min(s["min_table_clearance_mm"] for s in segments),
                stack_height_mm=1000*model.stack_m, height_band_mm=1000*model.height_band_m,
                min_stack_clearance_mm=min(s["min_stack_clearance_mm"] for s in segments),
                margin_mm=1000*model.margin_m, vertical_exit=vertical_exit, open_at_home=open_at_home,
                inspected_layers=inspected_layers,
                scope=("inspected_empty_vertical_then_full_envelope" if inspected_layers is not None else
                       "empty_finger_sweep_then_open_at_home" if open_at_home else
                       "inspected_open_finger_exit_then_full_table_stack" if vertical_exit
                       else "open_empty_tool_vs_full_table_stack_envelope"),
                person_checked=False, arm_links_checked=False, live_obstacles_checked=False)


def check_path(start: RigidTransform, goal: RigidTransform) -> dict:
    """Check straight translation at fixed orientation, then rotation about TCP."""
    if not isinstance(start, RigidTransform) or not isinstance(goal, RigidTransform):
        raise ValueError("Expected finite Rizon-base TCP poses")
    model = prepare_model()
    if math.dist(goal.position, model.home.position) > 1.e-10 or _angle(goal, model.home) > 1.e-9:
        raise ValueError("Only the recorded station Home is a recovery destination")
    travel = math.dist(start.position, goal.position)
    theta = _angle(start, goal)
    if not (travel <= .003 + 1.e-15 and theta <= math.radians(.5) + 1.e-15):
        raise ValueError(f"Outside Home recovery envelope: {1000*travel:.4f} mm, "
                         f"{math.degrees(theta):.5f} deg (limits 3 mm, 0.5 deg)")

    h0, h1 = (sum(a*b for a,b in zip(model.normal,pose.position))-model.plane_m
              for pose in (start, goal))
    first = _lowest_offset(model, start)
    last = _lowest_offset(model, goal)
    # Translation is affine. Every intermediate turn pose is within half
    # the angular excursion of an endpoint, hence the quarter-angle chord.
    line_floor = min(h0,h1) + first
    turn_floor = h1 + min(first,last) - 2*model.radius_m*math.sin(theta/4)
    floor = min(line_floor,turn_floor)
    stack_gap = floor - model.stack_m - model.height_band_m
    if not math.isfinite(floor) or not stack_gap > model.margin_m:
        raise ValueError(f"Home recovery clearance inadequate: table {1000*floor:.3f} mm, "
                         f"stack envelope {1000*stack_gap:.3f} mm, margin {1000*model.margin_m:g} mm")
    return dict(frame="rizon_base", travel_mm=1000*travel, turn_deg=math.degrees(theta),
                sweep_bound_mm=1000*(travel+2*model.radius_m*math.sin(theta/2)),
                sweep_radius_mm=1000*model.radius_m, min_table_clearance_mm=1000*floor,
                stack_height_mm=1000*model.stack_m, height_band_mm=1000*model.height_band_m,
                min_stack_clearance_mm=1000*stack_gap, margin_mm=1000*model.margin_m,
                scope="open_empty_tool_vs_full_table_stack_envelope",
                person_checked=False, arm_links_checked=False, live_obstacles_checked=False)
