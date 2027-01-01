"""Offline Stack9 four-finger sweep. Coordinates in the robot base, SI units.

This estimates geometric interference, not contact force or safe separation.
No dynamics, robot API, cameras or task controller are imported.
"""
from dataclasses import dataclass
from functools import lru_cache
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .twin_inventory import require_inventory, require_source
from .twin_attitude import ReturnAttitude
from .twin_s4 import payload_shift


@dataclass(frozen=True)
class Tool:
    # F-A5T/LS1 catalog dimensions. Hf bounds the profile, not a measured tip.
    length: float = .097
    soft: float = .069
    width: float = .024
    thickness: float = .028
    opening: float = .100
    tip_beyond_tcp: float = .025
    flange_to_tcp: float = .200
    side: float = .0295
    mount_yaw_deg: float = 0.
    # Numerical resolution. None of these parameters change RDK protection.
    step: float = .002
    closure_steps: int = 48
    margin: float = .003

    def __post_init__(self):
        if (not all(math.isfinite(x) for x in vars(self).values())
                or not 0 < self.side < self.opening or self.length <= self.soft
                or not 0 < self.soft < self.flange_to_tcp or self.width <= 0 or self.thickness <= 0
                or self.margin < 0 or not 0 < self.step <= .005 or self.closure_steps < 16
                or not isinstance(self.closure_steps, int)
                or not 0 < self.tip_beyond_tcp < self.soft):
            raise ValueError("Invalid tool dimensions or sweep resolution")


FINGERS = ("finger_+X", "finger_+Y", "finger_-X", "finger_-Y")


@lru_cache(maxsize=4)
def ee_ball_centers(flange_to_tcp):
    """Accepted five-ball local shape, diagnostic flange registration (not certified)."""
    from .spatial import RigidTransform
    folder = (Path(__file__).resolve().parents[1] / "artifacts/ots_registration/station01"
              / "rizon_handeye/20261207_145817_748515")
    ref = json.loads((folder / "registration.json").read_text(encoding="utf8"))
    shape = json.loads((folder / "accepted_ee_geometry.json").read_text(encoding="utf8"))
    if not shape["operator_accepted"] or shape["handeye_source_sha256"] != ref["source_sha256"]:
        raise ValueError("Stale wrist marker registration")
    wrist = RigidTransform(**ref["flange_from_marker"])
    return tuple(tuple(np.subtract(wrist.point(point), (0, 0, flange_to_tcp)))
                 for point in shape["model_geometry"]["points"])


@lru_cache(maxsize=256)
def envelope(tool, closure):
    """Axis-aligned sections in the installed finger frame; +Z points down.

    Five links bend progressively inwards. Their centreline length is constant.
    Each section bounds its entire radial projection, including the outer rib.
    Tooling dimensions besides the module, TCP and opening are provisional.
    """
    if not 0 <= closure <= 1:
        raise ValueError("Closure outside [0,1]")
    parts, xyz, half = [], [], []
    def box(name, center, sizes):
        parts.append(name)
        xyz.append(center)
        half.append(np.array(sizes) / 2)

    root = tool.tip_beyond_tcp - tool.soft
    mount = tool.tip_beyond_tcp - tool.length
    box("adapter", [0, 0, (mount - tool.flange_to_tcp) / 2],
        [.078, .078, tool.flange_to_tcp + mount])
    radius = (tool.opening + tool.thickness) / 2
    for axis, dims in enumerate(((.174, .031), (.031, .174))):
        box("rail_" + str(axis), [0, 0, mount - .006], [*dims, .012])
    for i, pt in enumerate(ee_ball_centers(tool.flange_to_tcp)):
        # Small supports from the rails to the optical balls. Nominal radius 7 mm.
        anchor = np.clip(pt, [-.085,-.085,mount-.006], [.085,.085,mount-.006])
        box("marker_" + str(i), (anchor + pt)/2, np.abs(anchor - pt)+.014)
    # Constant-curvature approximation for a loaded closing stroke. No pressure
    # or material model is inferred from the incident.
    angles = np.arange(1, 10, 2) / 10
    ds = tool.soft / len(angles)
    lo, hi = 0., math.pi / 2
    for _ in range(30):
        a = (lo + hi) / 2
        if ds * np.sin(angles*a).sum() < (tool.opening - tool.side)/2:
            lo = a
        else:
            hi = a
    if hi >= math.pi / 2:
        raise ValueError("Closing stroke not representable")
    theta = angles * hi * closure
    radial = radius - np.r_[0., np.cumsum(ds*np.sin(theta))]
    z = root + np.r_[0., np.cumsum(ds*np.cos(theta))]
    for idx, name in enumerate(FINGERS):
        sign = 1 if idx < 2 else -1
        def section(suffix, r, h, depth, height):
            center, sizes = [sign*r, 0., h], [depth, tool.width, height]
            if idx % 2:
                center[:2], sizes[:2] = center[1::-1], sizes[1::-1]
            box(name + suffix, center, sizes)
        section("_socket", radius, (root+mount)/2, tool.thickness, root-mount)
        for k in range(len(theta)):
            section("_" + str(k+1), (radial[k]+radial[k+1])/2, (z[k]+z[k+1])/2,
                    tool.thickness + radial[k]-radial[k+1], z[k+1]-z[k])
    return tuple(parts), np.array(xyz), np.array(half)


def tool_axes(case, tool):
    return (ReturnAttitude(case).locked *
            Rotation.from_euler("z", tool.mount_yaw_deg, degrees=True)).as_matrix()


def phases(case, tool):
    """Same translations as the logged Cartesian plan, without looking at its outcome."""
    start = "overhead_home" if case.get("part", 1) > 1 else "home"
    pos = np.array(case["path"][start]["position"])
    closed = 0
    for action in case["path"]["actions"]:
        name = action["name"]
        if name in ("power", "open_empty"):
            continue  # entry state is open and empty
        if name in ("grip", "release"):
            last = int(name == "grip")
            steps = np.linspace(closed, last, tool.closure_steps+1)
            xyz = np.broadcast_to(pos, (len(steps), 3))
            # Bound movement of any rib boundary between two adjacent samples.
            pad = tool.soft * math.pi / (4 * tool.closure_steps)
            closed = last
        else:
            goal = np.asarray(action["position_base_m"], dtype=float)
            if goal.shape != (3,) or not np.isfinite(goal).all():
                raise ValueError("Invalid phase endpoint")
            length = float(np.linalg.norm(goal-pos))
            n = max(1, math.ceil(length/tool.step))
            xyz = np.linspace(pos, goal, n+1)
            steps = np.full(n+1, closed)
            pad = length/(2*n)
            pos = goal
        yield name, xyz, steps, pad


def _human_spheres(person):
    """Circumscribe every capsule by a union of overlapping balls."""
    names, points, radii = [], [], []
    for cap in person.capsules:
        length = math.dist(cap.a, cap.b)
        count = max(1, math.ceil(length/.024))
        points.extend(np.linspace(cap.a, cap.b, count+1))
        names.extend([cap.name]*(count+1))
        radii.extend([math.hypot(cap.radius, length/(2*count))]*(count+1))
    return names, np.array(points), np.array(radii)


def _phase_boxes(tool, state, name):
    parts, center, half = envelope(tool, float(state[0]))
    count = len(state)
    if state[0] == state[-1]:
        centers = np.broadcast_to(center, (count, *center.shape))
        halves = np.broadcast_to(half, centers.shape)
    else:
        _, centers, halves = zip(*(envelope(tool, float(x)) for x in state))
        centers, halves = np.stack(centers), np.stack(halves)
    if name in ("lift_loaded", "carry", "lower_to_support"):
        # Source and destination TCP are 30.75 mm above their support on station01.
        parts += ("payload",)
        r = tool.side / math.sqrt(2)
        centers = np.concatenate((centers, np.tile([0, 0, .03075-tool.side/2], (count,1,1))), 1)
        halves = np.concatenate((halves, np.tile([r, r, tool.side/2], (count,1,1))), 1)
    return parts, centers, halves


def _geometry(case, tool, table_normal):
    axes = tool_axes(case, tool)
    from .spatial import rotate
    normal = np.asarray(rotate(case["base_from_ots"].rotation, table_normal))
    vertical = normal @ axes
    if abs(np.linalg.norm(normal)-1.) > 1.e-5 or -vertical[2] < math.cos(math.radians(5)):
        raise ValueError("Table or gripper orientation incompatible with vertical sweep")
    # Cubes have no reliable yaw. Bound every yaw by its horizontal circumcircle.
    tilt = np.linalg.norm(vertical[:2])
    radius = tool.side / math.sqrt(2) + tilt*tool.side/2
    height = tool.side/2 + tilt*tool.side/math.sqrt(2)
    return axes, normal, vertical, tilt, radius, height


def _swept_sections(case, tool, axes, remaining_only):
    attitude = ReturnAttitude(case)
    shift = payload_shift(case)
    for name, poses, state, pad in phases(case, tool):
        if remaining_only and name in ("raise_at_home", "above_source"):
            continue
        parts, centers, halves = _phase_boxes(tool, state, name)
        if shift is not None and parts[-1] == "payload":
            # Enclose both possible payload paths and all translations between
            # them. The tool, measured supports and commanded TCP never shift.
            half_shift = shift @ axes * .5
            centers[:,-1,:] += half_shift
            halves[:,-1,:] += np.abs(half_shift)
        if name == "return_overhead" and attitude.turn.any():
            # Express every rotated box in the same locked tool axes used by
            # the table, obstacle distances and cached sweeps. The enclosing
            # half-extents conservatively cover all eight rotated corners.
            spin = attitude.at(name, poses) * attitude.locked.inv()
            basis = axes.T @ spin.as_matrix() @ axes
            radius = np.linalg.norm(np.abs(centers[0])+halves[0], axis=1).max()
            centers = centers @ basis.transpose(0,2,1)
            halves = halves @ np.abs(basis).transpose(0,2,1)
            # Include arc travel to the nearest sample as well as XYZ travel.
            pad += float(radius*np.linalg.norm(attitude.turn)/(2*(len(poses)-1)))
        yield name, poses, pad, parts, centers + (poses @ axes)[:,None,:], halves


def _cube_distances(centers, halves, point, radius, height):
    dx, dy, dz = np.moveaxis(np.abs(centers-point)-halves, -1, 0)
    radial = np.hypot(np.maximum(dx,0.),np.maximum(dy,0.))
    return np.maximum(radial-radius, dz-height), radial, dz


def _support_contact(case, cube, phase):
    return (phase == "lower_to_support" and cube["site"] == case["site"]
            and cube["layer"] == case["layer"]-1 and cube.get("verified_support",True))


@dataclass
class StaticSweep:
    """A padded sweep, optionally pruned to a bounded region around one slot."""
    axes: np.ndarray
    radius: float
    height: float
    anchor: np.ndarray | None
    bound: float
    centers: np.ndarray
    halves: np.ndarray
    pads: np.ndarray
    labels: list

    def closest(self, center_m):
        point = np.asarray(center_m, dtype=float)
        if (point.shape != (3,) or not np.isfinite(point).all()
                or (self.anchor is not None and math.dist(point,self.anchor) > self.bound)):
            raise ValueError("Obstacle outside prepared sweep range")
        distances, _, _ = _cube_distances(self.centers,self.halves,point @ self.axes,self.radius,self.height)
        gaps = distances-self.pads
        index = int(np.argmin(gaps))
        if not math.isfinite(gaps[index]):
            raise ValueError("Invalid swept clearance")
        phase, part, sample = self.labels[index]
        return dict(phase=phase,part=part,sample=sample,gap_mm=float(gaps[index]*1000),
                    sampling_pad_mm=float(self.pads[index]*1000))


def prepare_unassigned_sweep(case, layout, tool, *, descent):
    """Full padded sweep with no payload/support exceptions or slot pruning."""
    axes, _, _, _, radius, height = _geometry(case,tool,layout["table_normal_xyz"])
    boxes, sizes, pads, labels = [], [], [], []
    for phase, _, pad, parts, centers, halves in _swept_sections(case,tool,axes,descent):
        boxes.append(centers.reshape(-1,3))
        sizes.append(halves.reshape(-1,3))
        pads.append(np.full(len(boxes[-1]),pad))
        labels.extend((phase,part,i) for i in range(len(centers)) for part in parts)
    return StaticSweep(axes,radius,height,None,0.,np.concatenate(boxes),
                       np.concatenate(sizes),np.concatenate(pads),labels)


def prepare_static_sweeps(case, layout, tool, gaps_mm, bounds_m, *, descent):
    """Run on the prediction worker. Never reuse this cache for a new path.

    Each padded sample distance is 1-Lipschitz in obstacle translation.
    A sample above the initial minimum by more than 2*bound cannot become
    the closest one anywhere inside the bound. Retain every other sample,
    including the entire closure/release stroke wherever relevant.
    """
    cubes = case["descent_cubes" if descent else "cubes"]
    require_inventory(layout, cubes)
    require_source(cubes, case["color"])
    if len(bounds_m) != len(cubes):
        raise ValueError("Expected a displacement bound for every initialized cube")
    axes, _, _, _, radius, height = _geometry(case,tool,layout["table_normal_xyz"])
    sections = None
    result = {}
    for i,cube in enumerate(cubes):
        if cube["is_source"]:
            continue
        best = gaps_mm[cube["id"]]*.001
        bound = bounds_m[i]+1.e-9
        if not math.isfinite(best) or not math.isfinite(bound) or bound <= 0:
            raise ValueError("Invalid obstacle sweep bound")
        if best > tool.margin + bound + 1.e-6:
            continue
        if sections is None:
            sections = list(_swept_sections(case,tool,axes,descent))
        anchor = np.asarray(cube["center_m"])
        point = anchor @ axes
        xyz, half, pads, labels = [], [], [], []
        for name, _, pad, parts, centers, halves in sections:
            gaps, _, _ = _cube_distances(centers,halves,point,radius,height)
            if parts[-1] == "payload" and _support_contact(case,cube,name):
                gaps[:,-1] = np.inf
            frames, parts_idx = np.nonzero(gaps-pad <= best+2*bound+1.e-9)
            if len(frames):
                xyz.append(centers[frames,parts_idx])
                half.append(halves[frames,parts_idx])
                pads.append(np.full(len(frames),pad))
                labels.extend((name,parts[k],int(j)) for j,k in zip(frames,parts_idx))
        if not labels:
            raise ValueError("Missing static sweep samples")
        sweep = StaticSweep(axes,radius,height,anchor,bound,np.concatenate(xyz),
                            np.concatenate(half),np.concatenate(pads),labels)
        if abs(sweep.closest(anchor)["gap_mm"]-1000*best) > 1.e-6:
            raise ValueError("Static sweep disagrees with full prediction")
        result[i] = sweep
    return result


def _survey_obstacles(layout, base, axes):
    """Project tool-frame boxes onto panel half-spaces and the raised QR rim."""
    from .stack9_station_profile import survey_for
    from .stack9_surface import qr_axes
    survey = survey_for(layout)
    frame = base.compose(survey.ots_from_workcell)
    basis = axes.T @ Rotation.from_quat(frame.rotation).as_matrix()
    wc_origin = np.asarray(frame.position) @ axes
    ctr, xy = qr_axes(layout["qr_corners_ots_mm"],layout["table_normal_xyz"])
    uvn = np.vstack((xy,layout["table_normal_xyz"]))
    qr_basis = axes.T @ Rotation.from_quat(base.rotation).apply(uvn).T
    origin = np.asarray(base.point(ctr*.001)) @ axes
    half = layout["qr_half_width_mm"]*.001
    top = max((np.asarray(layout["qr_corners_ots_mm"])-ctr) @ uvn[2])*.001
    split = survey.split_x_mm*.001
    planes = []
    for panel in ("left","right"):
        a,b,z = survey.planes[panel]["z_from_xy1"]
        norm = math.sqrt(1+a*a+b*b)
        planes.append((basis @ np.array([-a,-b,1.])/norm,z*.001/norm))

    def distances(centers,halves,pad):
        delta = centers-wc_origin
        x = delta @ basis[:,0]
        extent = halves @ abs(basis[:,0])+pad
        distances = []
        for (axis,z),mask in zip(planes,(x-extent<=split,x+extent>=split)):
            distance = delta @ axis - halves @ abs(axis) - z
            distances.append(np.where(mask,distance,np.inf))
        # The QR occupies its entire footprint below the highest measured corner.
        q = (centers-origin) @ qr_basis
        radii = halves @ abs(qr_basis)
        outside = np.maximum(0.,np.abs(q[...,:2])-radii[...,:2]-half)
        vertical = np.maximum(0.,q[...,2]-radii[...,2]-top)
        return np.minimum(*distances),np.sqrt((outside**2).sum(-1)+vertical**2)
    return distances


def _clearance_case(case, cubes, person, tool, remaining_only, *, objects_only=False):
    if objects_only and person is not None:
        raise ValueError("Cannot ignore supplied body observations")
    if not objects_only and (not person or not person.capsules):
        raise ValueError("A posed person is required for this offline scenario")
    source = require_source(cubes, case.get("color"))
    obs = [c for c in cubes if not c["is_source"]]
    axes, normal, vertical, tilt, radius, height = _geometry(case,tool,case["table_normal_xyz"])
    shift = payload_shift(case)
    datum = np.asarray(case["base_from_ots"].point(case["table_anchor_ots_m"]))
    obstacles_for_panels = (_survey_obstacles(case["survey_layout"],case["base_from_ots"],axes)
                            if "survey_layout" in case else None)
    humans, pts, radii = ([], np.empty((0,3)), np.empty(0)) if objects_only else _human_spheres(person)
    obstacle_xyz = np.array([x["center_m"] for x in obs])
    if not np.isfinite(obstacle_xyz).all():
        raise ValueError("Nonfinite obstacle coordinate")
    results, min_gap, obstacle_gap = [], {}, {}
    for name, poses, pad, parts, centers, halves in _swept_sections(case,tool,axes,remaining_only):
        contacts = []
        def record(kind, obstacle, distances, extra=None, inner=None):
            # Positive gap denotes separation of the envelopes, not real clearance.
            gap = distances - pad
            index = np.unravel_index(np.argmin(gap), gap.shape)
            d = float(gap[index])
            min_gap[kind] = min(min_gap.get(kind, math.inf), d)
            if objects_only and kind=="cube":
                obstacle_gap[obstacle]=min(obstacle_gap.get(obstacle,math.inf),d)
            if d > tool.margin:
                return
            first = int(np.flatnonzero((gap <= tool.margin).any(axis=1))[0])
            k = int(np.argmin(gap[first]))
            closest = float(np.min(distances))
            core = float(np.min(inner)) if inner is not None else closest
            grade = ("core_overlap" if core <= 0 else
                     "envelope_overlap" if closest <= 0 else "margin_only")
            contacts.append(dict(kind=kind, obstacle=obstacle, part=parts[k], grade=grade,
                                 sampled_gap_mm=round(1000*closest,3), core_gap_mm=round(1000*core,3),
                                 fraction=round(first/max(1,len(poses)-1),5),
                                 tcp_m=poses[first].tolist(), gap_mm=round(1000*d,3),
                                 closest_part=parts[index[1]], **(extra or {})))

        # Padding + samples bound the entire translation, including between poses.
        obstacles = list(zip(obs, obstacle_xyz @ axes))
        placed = None
        if name in ("raise_at_home", "above_source", "down_to_source"):
            obstacles.append((source, np.array(source["center_m"]) @ axes))
        elif name in ("withdraw", "return_overhead"):
            placed = dict(source, center_m=case["target_m"], site=case["site"], layer=case["layer"],
                          id="hypothetical_placement", visible=False)
            obstacles.append((placed, np.array(case["target_m"]) @ axes))
        for cube, point in obstacles:
            r,h = radius,height
            if shift is not None and cube is placed:
                # Circumscribe all possible positions from the nominal release
                # to the predicted one, including the whole withdrawal.
                half_shift = shift @ axes * .5
                point = point + half_shift
                r += math.hypot(*half_shift[:2])
                h += abs(half_shift[2])
            gap, radial, dz = _cube_distances(centers,halves,point,r,h)
            # A second, narrower inscribed cylinder helps attribute conservative
            # flags to unknown cube yaw. It never overrides the outer check.
            inner = np.maximum(radial, dz) - tool.side*(.5-tilt)
            if parts[-1] == "payload" and _support_contact(case,cube,name):
                # Only intentional payload-to-support contact; fingers stay checked.
                gap[:,-1] = np.inf
                inner[:,-1] = np.inf
            record("cube", cube["id"], gap, dict(color=cube["color"], site=cube["site"],
                   layer=cube["layer"], visible=cube["visible"], center_m=cube["center_m"]), inner)

        if obstacles_for_panels is None:
            table_gap = centers @ vertical - datum @ normal - halves @ np.abs(vertical)
        else:
            table_gap,qr_gap = obstacles_for_panels(centers,halves,pad+tool.margin)
            record("qr","QR rim",qr_gap)
        if parts[-1] == "payload" and (name=="lift_loaded" or
                                       (name=="lower_to_support" and case["layer"]==1)):
            table_gap[:,-1] = np.inf
        record("table", "table", table_gap)

        # Broad phase for the human, then sphere/box distances on the full sweep.
        low = (centers-halves).min(axis=(0,1))
        high = (centers+halves).max(axis=(0,1))
        local = pts @ axes
        bound = np.linalg.norm(np.maximum(np.maximum(low-local, local-high),0.), axis=1)-radii-pad
        for j in np.flatnonzero(bound <= tool.margin):
            gap = np.linalg.norm(np.maximum(np.abs(centers-local[j])-halves, 0.),axis=2) - radii[j]
            record("person", humans[j], gap)
        contacts.sort(key=lambda x:(x["fraction"], x["gap_mm"]))
        results.append(dict(phase=name, samples=len(poses), sampling_pad_mm=round(pad*1000,3),
                            contacts=contacts))
    first = next((dict(phase=r["phase"],**r["contacts"][0]) for r in results if r["contacts"]),None)
    return dict(blocked=first is not None, first=first, phases=results,
                **(dict(object_gaps_mm={k:1000*v for k,v in obstacle_gap.items()}) if objects_only else {}),
                minima_mm={k:round(1000*v,3) for k,v in min_gap.items()})


def screen(case, layout, person, tool=Tool(), *, descent=False, objects_only=False):
    """Independent forecasts at dispatch and at the last pre-descent observation."""
    if not math.isclose(layout["cube_side_m"], tool.side, abs_tol=1.e-8):
        raise ValueError("Layout and payload sizes differ")
    cubes = case["descent_cubes" if descent else "cubes"]
    require_inventory(layout, cubes, geometry_only=not objects_only and "move" not in case)
    anchor = next(x["surface_center_xyz"] for x in layout["sites"] if x["id"]=="S1")
    data = dict(case, table_anchor_ots_m=anchor, table_normal_xyz=layout["table_normal_xyz"])
    if layout.get("layout_kind") == "surveyed_panels":
        data["survey_layout"] = layout
    return _clearance_case(data, cubes, person, tool, descent, objects_only=objects_only)
