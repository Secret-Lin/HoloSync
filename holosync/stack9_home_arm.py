"""Nominal whole-arm veto for the surveyed station's empty-tool Home route.

The seed is one simultaneous post-switch RDK sample. The interpolated joints
are diagnostic IK only. They never become commands and cannot predict the
controller's exact redundancy resolution, people, cables or live obstacles.
"""
from dataclasses import replace
from functools import lru_cache
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .home_recovery_geometry import (_angle, _floor, check_entry_path, check_home_open,
                                     prepare_entry_model)
from .rgb_stack9 import load_layout
from .rizon_home import PICK_BASE_RADIUS_MM
from .spatial import RigidTransform, rotate
from .stack9_station_profile import LAYOUT, context, survey_for
from .station_init import DEFAULT_STATION, read_json
from .twin_arm import (IK_STEP_RAD, TCP_M, _ENVELOPES, _fmt, _model, arm_capsules,
                       arm_fk, arm_xml, joint_seed, solve_arm_ik)
from .twin_body_check import _errors, _start, _sweep_padding
from .twin_tool import Tool, envelope


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _expanded_tool(model, binding):
    """Enclose both the catalog model's wrist and the active mounted array."""
    registration = read_json(Path(binding["path"]))
    source = registration["source_measurements"]
    points = source["model_geometry"]["points"]
    _require(registration["calibration_id"] == binding["calibration_id"] and
             source["model_hash"] == registration["model_hash"] and len(points) == 5,
             "Unverified Home wrist geometry")
    mount = RigidTransform(**registration["flange_from_marker"])
    tool = Tool()
    names = envelope(tool, 0.)[0]
    centers, halves = model.centers.copy(), model.halves.copy()
    bottom = tool.tip_beyond_tcp - tool.length - .006
    for j, pt in enumerate(points):
        i = names.index("marker_" + str(j))
        p = np.asarray(mount.point(pt)) - [0., 0., TCP_M]
        anchor = np.clip(p, [-.085, -.085, bottom], [.085, .085, bottom])
        low = np.minimum(centers[i] - halves[i], np.minimum(p, anchor) - .007)
        high = np.maximum(centers[i] + halves[i], np.maximum(p, anchor) + .007)
        centers[i], halves[i] = (low + high)/2, (high - low)/2
    _require(np.linalg.norm(abs(centers)+halves, axis=1).max() <= model.radius_m,
             "Wrist outside Home sweep radius")
    return replace(model, centers=centers, halves=halves)


def _mesh(tool):
    import mujoco as mj
    assets, body = arm_xml()
    parts = []

    def add(name, kind, center, size):
        pos = _fmt(center + [0., 0., TCP_M])
        parts.append(f'<geom type="{kind}" name="tool_{name}" pos="{pos}" size="{_fmt(size)}" '
                     'contype="0" conaffinity="0" mass="0"/>')
    for name, c, h, rigid in zip(envelope(Tool(), 0.)[0], tool.centers, tool.halves, tool.rigid):
        if rigid:
            add(name, "box", c, h)
    for i, root in enumerate(tool.finger_roots):
        add(f"reach_{i}", "sphere", root, [tool.finger_reach_m])
    site = '<site name="rizon_tcp"'
    _require(body.count(site) == 1, "Missing nominal TCP site")
    body = body.replace(site, "".join(parts)+site)
    model = mj.MjModel.from_xml_string(
        f'<mujoco><compiler angle="radian"/><asset>{assets}</asset><worldbody>{body}</worldbody></mujoco>')
    arm = [i for i in range(model.ngeom) if model.geom(i).name.endswith("_collision")]
    tips = [i for i in range(model.ngeom) if model.geom(i).name.startswith("tool_")]
    _require(len(arm) == 8 and len(tips) == 16 and model.nq == 7, "Invalid Home collision mesh")
    return model, arm, tips


@lru_cache(maxsize=1)
def prepare_home_arm():
    """Preload the station and read-only MuJoCo geometry before the heartbeat."""
    try:
        layout = load_layout(LAYOUT)
        (base, home, _), binding = context(layout, read_json(DEFAULT_STATION)["robot"]["gripper_geometry"])
        survey = survey_for(layout)
        tool = _expanded_tool(prepare_entry_model(), binding)
        board = base.compose(survey.ots_from_workcell)
        # A separating plane on the robot side of the surveyed panels. Leave
        # room for tilted stacks and the cuboid's circumscribed horizontal radius.
        min_x = min(board.point(p*.001)[0] for p in survey.perimeter)
        panel_x = min_x - (tool.stack_m + tool.height_band_m)*abs(tool.normal[0]) - Tool().side
        return home, tool, panel_x, _mesh(tool)
    except Exception as exc:
        raise ValueError(f"Home arm model unavailable: {exc}") from exc


def lift_panel_gaps(pose):
    """Signed X separation from the measured panel half-space in the Rizon base.

    Use the same enlarged wrist/marker boxes and four full-stroke spheres as
    the arm check. No assumed finger opening, cube identity or camera frame.
    """
    _, tool, panel_x, _ = prepare_home_arm()
    axis = np.asarray(rotate(pose.inverse().rotation, (1., 0., 0.)))
    support = tool.centers @ axis + tool.halves @ abs(axis)
    edge = panel_x - pose.position[0]
    rigid = float(edge - support[tool.rigid].max())
    fingers = float(edge - (tool.finger_roots @ axis).max() - tool.finger_reach_m)
    _require(math.isfinite(rigid) and math.isfinite(fingers), "Invalid Home tool/panel separation")
    return fingers, rigid


def _samples(start, steps, tool):
    """Maximum step 1 mm or 0.1 degrees. Include the origin and every boundary."""
    points = [start]
    for kind, goal in steps:
        prev = points[-1]
        length, turn = math.dist(prev.position, goal.position), _angle(prev, goal)
        _require(length <= .550 and 1000*max(math.hypot(*p.position) for p in (prev, goal))
                 <= PICK_BASE_RADIUS_MM, "Home arm path exceeds station reach")
        _require(kind != "DOWN" or math.dist(prev.position[:2], goal.position[:2]) < 1e-9,
                 "Home descent must be vertical")
        # The enlarged marker array must never reduce the established rigid
        # floor. All other finger and tool checks are in check_entry_path.
        for pose in (prev, goal):
            _require(_floor(tool, pose, rigid=True) + 1.e-10 >=
                     _floor(prepare_entry_model(), pose, rigid=True), "Wrist below inspected tool envelope")
        n = max(1, math.ceil(length/.001), math.ceil(math.degrees(turn)/.1))
        _require(len(points)+n <= 2600, "Unbounded Home arm sample count")
        t = np.arange(1, n+1)/n
        xyz = np.linspace(prev.position, goal.position, n+1)[1:]
        rot = Slerp([0., 1.], Rotation.from_quat([prev.rotation, goal.rotation]))(t).as_quat()
        points.extend(RigidTransform(x, q) for x, q in zip(xyz, rot))
    return points


def _joint_path(seed, points):
    qs = [seed]
    for index, target in enumerate(points):
        q = joint_seed(solve_arm_ik(target.position + target.rotation, qs[-1]))
        mm, deg = _errors(arm_fk(q)["tcp"], np.asarray(target.position),
                          Rotation.from_quat(target.rotation).inv())
        _require(mm <= 1. and deg <= .25 and np.max(abs(q - qs[-1])) <= IK_STEP_RAD,
                 f"Unverified Home arm IK at sample {index}: {mm:.3f} mm, {deg:.3f} deg")
        qs.append(q)
    return np.array(qs)


def _table(qs, tool, panel_x, pad):
    caps = [arm_capsules(q) for q in qs]
    a = np.array([[c[1] for c in row] for row in caps])
    b = np.array([[c[2] for c in row] for row in caps])
    radius = _ENVELOPES[:,6] + pad + _sweep_padding(qs, a, b)
    floor = np.minimum(a @ tool.normal, b @ tool.normal) - tool.plane_m - radius
    # The base is bolted to the tabletop. Screen all moving links against
    # both the robot-base plane and the measured tabletop.
    table = np.minimum(floor, np.minimum(a[:,:,2], b[:,:,2])-radius)[:,1:]
    _require(table.min() > 0., "Home arm intersects table envelope")
    outside = panel_x - np.maximum(a[:,:,0], b[:,:,0]) - radius
    stack = np.maximum(outside, floor-tool.stack_m-tool.height_band_m)
    _require(stack.min() > 0., "Home arm intersects surveyed work area stack envelope")
    return float(table.min()*1000), float(stack.min()*1000)


def _mesh_pair_bounds(qs, arm, pairs, tool_radius, pad):
    """Required separation in metres, indexed by sample and collision pair.

    In link i's frame all common upstream joints cancel. For a point of
    body j, the lever about joint k is bounded by the sum of the intervening
    link lengths and the body's outer radius. Summing lever * |dq| bounds
    the path length of every such point over a linearly interpolated interval.
    Each half-interval is checked from its own endpoint, including the
    measured seed to first IK sample. Both bodies retain the full padding.
    """
    qs = np.asarray(qs)
    _require(qs.ndim == 2 and qs.shape[1] == 7 and 2 <= len(qs) <= 2601
             and qs.dtype.kind in "ufi" and np.isfinite(qs).all(),
             "Invalid Home mesh joint path")
    _require(all(isinstance(v, (float, int, np.floating, np.integer))
                 and not isinstance(v, (bool, np.bool_)) and math.isfinite(v)
                 for v in (tool_radius, pad)) and tool_radius > 0. and pad >= .010,
             "Invalid Home mesh radius or padding")
    dq = np.abs(np.diff(qs.astype(float, copy=False), axis=0))
    _require(np.max(dq) <= IK_STEP_RAD, "Home mesh joint step exceeds IK bound")
    lengths = np.linalg.norm(_model()[0][:,:3,3], axis=1)
    radii = np.linalg.norm(_ENVELOPES[:,:6].reshape(8,2,3), axis=2).max(axis=1)+_ENVELOPES[:,6]
    levers = np.zeros((len(pairs), 7))
    for col, (a,b) in enumerate(pairs):
        i, j = arm.index(a), arm.index(b) if b in arm else 7
        final = radii[j] if b in arm else lengths[8:].sum()+tool_radius
        levers[col,i:j] = [final + lengths[k+1:j+1].sum() for k in range(i+1,j+1)]
    half = .5 * np.einsum("nk,pk->np", dq, levers)
    # Sample n must cover the incoming AND outgoing half for the same pair.
    # Neither an unrelated pair nor a distant interval moves this geometry.
    bounds = np.zeros((len(qs), len(pairs)))
    bounds[:-1] = half
    np.maximum(bounds[1:], half, out=bounds[1:])
    bounds += 2*pad
    _require(np.isfinite(bounds).all() and np.all(bounds >= 2*pad),
             "Invalid Home mesh swept clearance")
    return bounds


def _mesh_clearance(qs, tool, geometry, pad):
    import mujoco as mj
    model, arm, tips = geometry
    data = mj.MjData(model)
    names = ["rizon_base_link_collision"] + [f"rizon_link{i}_collision" for i in range(1,8)]
    _require([model.geom(a).name for a in arm] == names and len(set(tips)) == 16
             and all(model.geom(b).name.startswith("tool_") for b in tips),
             "Invalid Home collision mesh ordering")
    # Exclude adjacent links and the actual tool attachment (link 7).
    groups = [[(a,b) for i,a in enumerate(arm[:-2]) for b in arm[i+2:]],
              [(a,b) for a in arm[:-1] for b in tips]]
    bounds = [_mesh_pair_bounds(qs, arm, pairs, tool.radius_m, pad) for pairs in groups]
    minima = [math.inf, math.inf]
    for index,q in enumerate(qs):
        data.qpos[:] = q
        mj.mj_forward(model, data)
        _require(data.ncon == 0 and
                 math.dist(data.site("rizon_tcp").xpos, arm_fk(q)["tcp"][:3,3]) < 1.e-7,
                 f"Home arm contact or inconsistent FK at sample {index}")
        for group,pairs in enumerate(groups):
            for (a,b), bound in zip(pairs, bounds[group][index], strict=True):
                gap = mj.mj_geomDistance(model, data, a, b, 2., None) - bound
                if not math.isfinite(gap) or gap <= 0.:
                    raise ValueError(f"Home arm clearance failed at sample {index}: "
                                     f"{model.geom(a).name} / {model.geom(b).name}, {1000*gap:.3f} mm")
                minima[group] = min(minima[group], gap)
    return [float(x*1000) for x in minima]


def verify_home_arm(q_rad, tcp: RigidTransform, steps, *, flange: RigidTransform):
    """Screen a locked measured Home entry. Any incomplete result must veto motion."""
    try:
        _require(isinstance(tcp, RigidTransform) and isinstance(flange, RigidTransform)
                 and isinstance(steps,(tuple,list)) and 2 <= len(steps) <= 15,
                 "Missing Home arm feedback or bounded route")
        tool_tcp = flange.compose(RigidTransform((0.,0.,TCP_M)))
        _require(math.dist(tool_tcp.position, tcp.position) <= .0001 and
                 _angle(tool_tcp,tcp) <= math.radians(.05), "Inconsistent Home flange and TCP")
        seed, mm, deg, model_pad_mm = _start(
            dict(seed_q_rad=q_rad, seed_tcp_m_xyzw=tcp.position+tcp.rotation),
            np.asarray(tcp.position), Rotation.from_quat(tcp.rotation))
        home, tool, panel_x, geometry = prepare_home_arm()
        check = check_entry_path(tcp, steps, stack9=True, open_at_home=True, manual_stack_start=True)
        # Up to five full increments plus a residual per 15 degree group.
        _require(check["turn_deg"] <= 30.+1.e-10 and sum(k == "TURN" for k,_ in steps) <= 12,
                 "Home rotation exceeds turn envelope")
        check_home_open(home,home)
        points = _samples(tcp, steps, tool)
        qs = _joint_path(seed, points)
        lo,hi = _model()[2]
        margin = float(np.minimum(qs-lo,hi-qs).min())
        _require(margin > 0., "Home arm at joint limit")
        pad = .010 + model_pad_mm*.001
        table, stack = _table(qs,tool,panel_x,pad)
        own, mounted = _mesh_clearance(qs,tool,geometry,pad)
        return dict(verified=True, model="nominal_rizon4_surveyed_empty_home", samples=len(qs),
                    measured_fk_mm=mm, measured_fk_deg=deg, link_padding_mm=pad*1000,
                    min_joint_margin_deg=math.degrees(margin), min_table_gap_mm=table,
                    min_panel_stack_gap_mm=stack, min_self_gap_mm=own, min_arm_tool_gap_mm=mounted,
                    min_tool_stack_gap_mm=check["min_stack_clearance_mm"],
                    person_checked=False, live_obstacles_checked=False, motion_authorized=False)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Home arm verification unavailable: {exc}") from exc
