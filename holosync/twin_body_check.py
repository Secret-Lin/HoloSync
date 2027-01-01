"""Offline Rizon link screening for one planned Stack9 transfer.

Inputs are a pre-action scene, planned TCP path and optional measured Home
configuration. The real redundant-joint trajectory remains unknown. These results
are simulation diagnostics, not a personnel safeguard or a motion permit.
"""
from itertools import groupby
import math

import numpy as np
from scipy.spatial.transform import Rotation

from .twin_arm import (IK_STEP_RAD, TCP_M, arm_capsules, arm_fk, joint_seed,
                       joint_speed_limits, reach_geometry, solve_arm_ik)
from .twin_attitude import ReturnAttitude


# Fixed bent posture, independent of all observations and outcomes.
_SEED = (0., -.7, 0., 1.4, 0., .6, .8)
_REFINE_M = (.005, .0025, .001, .0005)
_MAX_EXTRA_SOLVES = 96
_POS_MM, _ROT_DEG = 1., .25
_ANCHOR_M = .040


def _dot(a, b):
    return np.einsum("...j,...j->...", a, b)


def _point_sq(point, start, end):
    """Squared distance to a segment, broadcasting all but the coordinate axis."""
    direction = end - start
    offset = point - start
    fraction = np.clip(_dot(offset, direction) / np.maximum(_dot(direction, direction), 1e-24), 0., 1.)
    diff = offset - fraction[..., None] * direction
    return _dot(diff, diff)


def _segment_distance(a0, a1, b0, b1):
    """Finite segments. Evaluate end-point minima and the interior stationary point."""
    x, y, r = a1 - a0, b1 - b0, a0 - b0
    xx, xy, yy = _dot(x, x), _dot(x, y), _dot(y, y)
    xr, yr = _dot(x, r), _dot(y, r)
    denom = xx * yy - xy**2
    u = (xy * yr - xr * yy) / np.maximum(denom, 1e-24)
    v = (xx * yr - xy * xr) / np.maximum(denom, 1e-24)
    inside = (denom > 1e-24) & (0. <= u) & (u <= 1.) & (0. <= v) & (v <= 1.)
    diff = r + u[..., None] * x - v[..., None] * y
    ends = np.minimum(np.minimum(_point_sq(a0, b0, b1), _point_sq(a1, b0, b1)),
                      np.minimum(_point_sq(b0, a0, a1), _point_sq(b1, a0, a1)))
    return np.sqrt(np.where(inside, np.minimum(ends, _dot(diff, diff)), ends))


def _direct_transfer(case):
    from .home_recovery_geometry import STATION_ABOVE_M, LEGACY_ABOVE_M
    return tuple(case["path"]["home"]["position"]) in (STATION_ABOVE_M, LEGACY_ABOVE_M)


def _path(case, cubes, step):
    from .rizon_stack9_motion import _ACROSS_LEG_M
    path = case["path"]
    direct = _direct_transfer(case)
    begin = "overhead_home" if case.get("part", 1) > 1 else "home"
    current = np.asarray(path[begin]["position"], dtype=float)
    sources = [i for i, cube in enumerate(cubes) if cube["is_source"]]
    if len(sources) != 1:
        raise ValueError("Need one pick source in the pre-action scene")
    source = sources[0]
    centers = np.array([cube["center_m"] for cube in cubes], dtype=float)
    if (centers.shape != (len(cubes), 3) or not np.isfinite(centers).all()
            or current.shape != (3,) or not np.isfinite(current).all()):
        raise ValueError("Invalid base-frame coordinates in transfer")
    held_offset = None
    phases, positions, obstacles = [], [], []
    for action in path["actions"]:
        phase = action["name"]
        end = action["position_base_m"]
        if phase == "grip":
            held_offset = centers[source] - current
        elif phase == "release":
            if held_offset is None:
                raise ValueError("Release without a planned grip")
            held_offset = None
            # The target after release is an assumption, never a post-action observation.
            centers[source] = case["target_m"]
        end = np.asarray(end if end is not None else current, dtype=float)
        if end.shape != (3,) or not np.isfinite(end).all() or np.linalg.norm(end - current) > 5.:
            raise ValueError("Invalid Stack9 path in metres")
        distance = np.linalg.norm(end - current)
        intervals = math.ceil(distance / step)
        samples = np.linspace(current, end, intervals + 1)
        # Include the guest's stationary boundary even on odd grids. Preserve
        # every previous sweep sample, including the loaded cube offset.
        if (direct and action.get("command") == "STACK_ACROSS" and
                distance > _ACROSS_LEG_M and intervals % 2):
            samples = np.insert(samples, intervals//2+1, (current+end)*.5, axis=0)
        for tcp in samples:
            if held_offset is not None:
                centers[source] = tcp + held_offset
            phases.append(phase)
            positions.append(tcp)
            obstacles.append(centers.copy())
        current = end
    if not phases or held_offset is not None or not np.isfinite(obstacles).all():
        raise ValueError("Incomplete or nonfinite planned transfer")
    return phases, np.array(positions), np.array(obstacles)


def _padded_endpoints(step_pad):
    # Use the larger of the two incident interval bounds at each sample.
    result = np.zeros((len(step_pad) + 1, *step_pad.shape[1:]))
    result[:-1] = step_pad
    result[1:] = np.maximum(result[1:], step_pad)
    return result


def _sweep_padding(q, a, b):
    """Cover inter-sample motion of a nominal linearly interpolated q trajectory.

    The chord costs half its length to the nearer sample. The interpolation
    remainder is bounded by max|p''|/8. Each rotated translation contributes
    at most its length times (sum |dq|)^2 to |p''|. 1.6 m exceeds the sum
    of the Rizon URDF joint translations plus either local capsule endpoint.
    """
    travel = np.maximum(np.linalg.norm(np.diff(a, axis=0), axis=2),
                        np.linalg.norm(np.diff(b, axis=0), axis=2))
    angle = np.cumsum(abs(np.diff(q, axis=0)), axis=1)
    curvature = 1.6 * np.pad(angle**2, ((0, 0), (1, 0))) / 8.
    return _padded_endpoints(.5 * travel + curvature)


def _errors(pose, xyz, inverse):
    distance = float(np.linalg.norm(pose[:3, 3] - xyz)) * 1000
    angle = math.degrees((inverse * Rotation.from_matrix(pose[:3, :3])).magnitude())
    return distance, angle


def _reach_failure(phases, tcp, orientation):
    """An impossibility certificate for the nominal model, never a pass."""
    shoulder, wrist, upper = reach_geometry()
    required = np.linalg.norm(tcp + orientation.apply(wrist) - shoulder, axis=1)
    worst = int(np.argmax(required))
    # Give the requested wrist point the full benefit of BOTH FK tolerances.
    tolerance = _POS_MM / 1000 + 2 * np.linalg.norm(wrist) * math.sin(math.radians(_ROT_DEG) / 2)
    excess = float(required[worst] - upper - tolerance)
    if excess > 1e-9:
        return dict(phase=phases[worst], required_mm=float(required[worst]*1000),
                    upper_mm=upper*1000, tolerance_mm=float(tolerance*1000), excess_mm=excess*1000)


def _start(case, home, orientation):
    """Validate the sensor packet independently of the numerical IK residual."""
    seed = joint_seed(case["seed_q_rad"])
    actual = case.get("seed_tcp_m_xyzw")
    measured_pose = arm_fk(seed)["tcp"]
    if "seed_tcp_m_xyzw" not in case:
        # Without simultaneous measured TCP we cannot distinguish model bias
        # from a robot away from Home. Require a direct fit in this case.
        mm, deg = _errors(measured_pose, home, orientation.inv())
        if mm > _POS_MM or deg > _ROT_DEG:
            raise ValueError(f"FK inconsistent with Home: {mm:.3f} mm, {deg:.3f} deg")
    else:
        raw = np.asarray(actual)
        if (raw.shape != (7,) or raw.dtype.kind not in "ufi"
                or any(isinstance(x, (bool, np.bool_)) for x in actual)):
            raise ValueError("Invalid simultaneous Home TCP")
        actual = np.asarray(actual, float)
        if (not np.isfinite(actual).all()
                or abs(np.linalg.norm(actual[3:])-1.) > 1e-4):
            raise ValueError("Invalid simultaneous Home TCP")
        rotation = Rotation.from_quat(actual[3:])
        if (np.linalg.norm(actual[:3] - home) > .002
                or (orientation.inv() * rotation).magnitude() > math.radians(1.)):
            raise ValueError("Measured TCP outside Home tolerance")
        mm, deg = _errors(measured_pose, actual[:3], rotation.inv())
    # Reject model disagreement exceeding one nominal geometry allowance
    # on either translation or the .2 m flange-to-TCP rotational lever.
    # Add BOTH discrepancies to every link regardless of direction.
    angular_mm = 2.*TCP_M*1000*math.sin(math.radians(deg)/2.)
    if max(mm, angular_mm) > 10.:
        raise ValueError(f"Home model mismatch: {mm:.3f} mm, {deg:.3f} deg")
    return seed, mm, deg, mm+angular_mm


def _trace(case, phases, tcp, centers, seed, measured):
    """Refine a difficult segment starting at its last accepted joint solution.

    The acceptance criterion depends only on continuity and FK. Never select
    an elbow branch using obstacle distance. Insert the carried object at the
    same interpolation fraction as the TCP and retain repeated phase edges.
    """
    attitude = ReturnAttitude(case)
    rows = []
    attempts = 0
    extra = 0
    reason = None
    first_jump = 0.

    def visit(phase, target, objects):
        nonlocal attempts, extra, reason, first_jump
        if rows and np.array_equal(target, rows[-1][1]):
            rows.append((phase, target, objects, *rows[-1][3:]))
            return
        q0 = rows[-1][3] if rows else seed
        rotation = attitude.at(phase, target)
        q = solve_arm_ik([*target, *rotation.as_quat()], q0)
        attempts += 1
        mm, deg = _errors(arm_fk(q)["tcp"], target, rotation.inv())
        jump = float(np.max(abs(q-q0))) if rows or measured else 0.
        if not rows:
            first_jump = math.degrees(jump)
        if reason is None and (mm > _POS_MM or deg > _ROT_DEG or jump > IK_STEP_RAD):
            if rows:
                _, start, initial = rows[-1][:3]
                length = np.linalg.norm(target-start)
                step = next((s for s in _REFINE_M if s+1.e-10 < length), None)
                # The final fallback terminates at a 0.5 mm maximum spacing.
                # Cap failed and inserted calls as well as accepted samples.
                count = math.ceil(length/step) if step is not None else 0
                if count and extra+count <= _MAX_EXTRA_SOLVES:
                    extra += count
                    for k in range(1, count):
                        f = k/count
                        visit(phase, start+f*(target-start), initial+f*(objects-initial))
                    visit(phase, target, objects)
                    return
            reason = (f"Unverified IK at {phase} sample {len(rows)+int(measured)}: {mm:.3f} mm, {deg:.3f} deg"
                      + (f", joint step {math.degrees(jump):.3f} deg" if jump > IK_STEP_RAD else ""))
        rows.append((phase,target,objects,q,mm,deg))

    for phase, target, objects in zip(phases,tcp,centers):
        visit(phase,target,objects)
    labels, points, obstacles, angles, position, rotation = zip(*rows)
    return (list(labels), np.array(points), np.array(obstacles), np.array(angles),
            max(position), max(rotation), first_jump, attempts, reason)


def _continue_trace(case, phases, tcp, centers, q, budget, info):
    """One deterministic continuation of an otherwise accurate but discontinuous fit.

    Fix both ends of every leg. A singular step can force a greedy solver to
    rotate the redundant axes too late. Interpolate neighbouring joint anchors
    as *seeds*, then solve the original TCP targets again. No clearance enters
    this procedure. There is no random restart or search over elbow branches.
    The result is a nominal geometric screen, never a command trajectory.
    """
    attitude = ReturnAttitude(case)
    speeds = np.asarray(joint_speed_limits())
    # Match the direct task's Cruise limits, retaining historical replay profiles.
    vmax, amax = (.080, .064) if _direct_transfer(case) else (.040, .032)
    rows = []
    peak = 0.
    info["continuation_solves"] = 0
    for phase, group in groupby(range(len(phases)), key=phases.__getitem__):
        idx = list(group)
        x, joints, scene = tcp[idx], q[idx], centers[idx]
        # _path repeats the exact previous endpoint at each action boundary.
        if rows and not (np.array_equal(x[0], rows[-1][1]) and np.array_equal(joints[0], rows[-1][3])):
            return None
        inverse = attitude.at(phase, x[0]).inv()
        rows.append((phase, x[0], scene[0], joints[0], *_errors(arm_fk(joints[0])["tcp"], x[0], inverse)))
        arc = np.linalg.norm(x-x[0], axis=1)
        jumps = np.flatnonzero(np.max(abs(np.diff(joints, axis=0)), axis=1) > IK_STEP_RAD)
        if len(jumps):
            left = max(0, int(np.searchsorted(arc, arc[jumps[0]]-_ANCHOR_M)))
            right = min(len(x)-1, int(np.searchsorted(arc, arc[jumps[-1]+1]+_ANCHOR_M)))

        def advance(i, start, end):
            nonlocal peak
            if not start < end:
                return False
            f = (end-arc[i-1])/(arc[i]-arc[i-1])
            original = end == arc[i]
            target = x[i] if original else x[i-1] + f*(x[i]-x[i-1])
            objects = scene[i] if original else scene[i-1] + f*(scene[i]-scene[i-1])
            if len(jumps) and arc[left] < end < arc[right]:
                fraction = (end-arc[left])/(arc[right]-arc[left])
                guess = joints[left] + fraction*(joints[right]-joints[left])
            elif not original:
                guess = joints[i-1] + f*(joints[i]-joints[i-1])
            else:
                guess = None
            rotation = attitude.at(phase, target)
            if guess is None:
                candidate = joints[i]
            else:
                if info["continuation_solves"] >= budget:
                    return False
                info["continuation_solves"] += 1
                candidate = joint_seed(solve_arm_ik([*target, *rotation.as_quat()], guess))
            _, prev, _, prior, *_ = rows[-1]
            mm, deg = _errors(arm_fk(candidate)["tcp"], target, rotation.inv())
            mid = .5*(target+prev)
            cm, cd = _errors(arm_fk(.5*(candidate+prior))["tcp"], mid, attitude.at(phase, mid).inv())
            change = np.abs(candidate-prior)
            # Bounds for Stack9's raised-cosine profile (session.cpp Cruise):
            # Direct paths use 80 mm/s and |a| <= pi/2 * .040 m/s².
            # Assuming continuous travel through a midpoint is conservative.
            # Check the nominal joint chord even on the shortest re-solved
            # intervals. Subdivision alone cannot cure excessive joint rates.
            velocity = min(vmax, math.sqrt(2*amax*min(end, arc[-1]-start)))
            ratio = float(np.max(change/speeds) * velocity / (end-start))
            if (max(mm, cm) > _POS_MM or max(deg, cd) > _ROT_DEG
                    or max(change) > IK_STEP_RAD or ratio > 1.):
                if end-start <= _REFINE_M[-1] + 1e-10:
                    return False
                middle = .5*(start+end)
                return advance(i, start, middle) and advance(i, middle, end)
            peak = max(peak, ratio)
            rows.append((phase, target, objects, candidate, max(mm, cm), max(deg, cd)))
            return True

        if not all(advance(i, arc[i-1], arc[i]) for i in range(1, len(x))):
            return None
    info["nominal_joint_speed_ratio"] = peak
    labels, points, obstacles, angles, position, rotation = zip(*rows)
    return list(labels), np.array(points), np.array(obstacles), np.array(angles), max(position), max(rotation)


def check_arm(case, person, cubes, *, margin_m=.010, cube_side_m=.0295,
              table_z_m=0., sample_step_m=.010):
    """Screen all nominal links against a static person, cubes and the table.

    Units are metres in base frame. Positive gaps are remaining separations
    after inflation. margin_m is provisional geometry padding only. A
    zero/negative gap is an envelope overlap, not proof of physical contact.
    """
    if (not np.isfinite([margin_m, cube_side_m, table_z_m, sample_step_m]).all()
            or margin_m < 0 or cube_side_m <= 0 or not .0001 <= sample_step_m <= .05):
        raise ValueError("Invalid geometric review settings")
    phases, tcp, centers = _path(case, cubes, sample_step_m)
    orientation = Rotation.from_quat(case["tcp_xyzw"])
    original = len(tcp)
    measured = "seed_q_rad" in case or "seed_tcp_m_xyzw" in case
    seed = np.array(_SEED)
    seed_mm = seed_deg = None
    model_pad = 0.
    info = dict(model="nominal_urdf_ik", measured_joint_trajectory=False,
                sample_step_mm=1000 * sample_step_m, margin_mm=1000 * margin_m,
                seed_source="measured_home" if measured else "synthetic",
                joint_step_limit_deg=math.degrees(IK_STEP_RAD))
    if measured:
        try:
            seed, seed_mm, seed_deg, model_pad = _start(case, tcp[0], orientation)
        except (TypeError, KeyError, OverflowError, ValueError) as exc:
            # No usable poses, no inferred obstacle, and no positive reserve.
            return dict(**info, ik_valid=False, reason=f"Unverified IK at Home: {exc}",
                        contacts=[], min_gap_mm=dict(table=0., cube=0., person=None),
                        seed_verified=False, seed_q_rad=None, sample_count=0, refined_samples=0,
                        seed_tcp_m_xyzw=None, ik_attempts=0, max_position_error_mm=None,
                        max_orientation_error_deg=None, max_sweep_pad_mm=None, max_joint_step_deg=None,
                        person_checked=False, q_rad=[], phases=[], tcp_m=[])
    bound = _reach_failure(phases, tcp, ReturnAttitude(case).along(phases, tcp))
    if bound:
        info["reach_bound"] = bound
        reach_reason = (f"Unverified IK at {bound['phase']}: nominal wrist reach exceeds "
                        f"the URDF upper bound by {bound['excess_mm']:.2f} mm after FK tolerances")
        if measured:
            # The Home measurement is valid but no nominal path can satisfy
            # the requested pose. Do not report contacts from fictitious IK.
            return dict(**info, ik_valid=False, reason=reach_reason,
                        contacts=[], min_gap_mm=dict(table=0., cube=0., person=None),
                        seed_verified=True, seed_q_rad=seed.tolist(),
                        seed_tcp_m_xyzw=(np.asarray(case["seed_tcp_m_xyzw"], float).tolist()
                                         if "seed_tcp_m_xyzw" in case else None),
                        seed_position_error_mm=seed_mm, seed_orientation_error_deg=seed_deg,
                        model_padding_mm=model_pad, sample_count=0, refined_samples=0, ik_attempts=0,
                        max_position_error_mm=None, max_orientation_error_deg=None, max_joint_step_deg=None,
                        max_sweep_pad_mm=None, person_checked=False, q_rad=[], phases=[], tcp_m=[])
    phases, tcp, centers, q, mm, deg, first_jump, attempts, reason = _trace(
        case, phases, tcp, centers, seed, measured)
    if bound:
        # Preserve the synthetic trace for offline residual analysis only.
        reason = reach_reason
    if (measured and reason and _REFINE_M and first_jump <= math.degrees(IK_STEP_RAD)
            and mm <= _POS_MM and deg <= _ROT_DEG):
        # All original endpoints already fit. Only a jump between them can
        # qualify, never a missing seed, bad initial alignment or failed FK.
        info["initial_ik_failure"] = reason
        continuation = _continue_trace(case, phases, tcp, centers, q,
                                       original + _MAX_EXTRA_SOLVES - attempts, info)
        attempts += info["continuation_solves"]
        if continuation is not None:
            phases, tcp, centers, q, mm, deg = continuation
            reason = None
    segments = [arm_capsules(row) for row in q]
    if measured:
        # Include the measured start AND the segment to the nominal solution.
        # Never assume that the correction of the FK bias has zero sweep.
        segments.insert(0,arm_capsules(seed))
        phases.insert(0,phases[0])
        q = np.vstack((seed,q))
        tcp = np.vstack((arm_fk(seed)["tcp"][:3,3],tcp))
        centers = np.concatenate((centers[:1],centers))
    a = np.array([[s[1] for s in row] for row in segments])
    b = np.array([[s[2] for s in row] for row in segments])
    radii = np.array([s[3] for s in segments[0]])
    sweep = _sweep_padding(q, a, b)
    expanded = radii + margin_m + model_pad/1000. + sweep
    names = [s[0] for s in segments[0]]
    contacts, min_gap = [], {}

    def record(kind, labels, distances, link_names=names):
        if not np.isfinite(distances).all():
            raise ValueError(f"Invalid {kind} clearance in review")
        min_gap[kind] = float(np.min(distances) * 1000)
        # Collapse repeated samples, retaining the deepest overlap of each pair per phase.
        worst = {}
        for i, j, k in np.argwhere(distances <= 0.):
            key = (phases[i], link_names[j], labels[k])
            gap = float(distances[i, j, k] * 1000)
            if key not in worst or gap < worst[key]["gap_mm"]:
                worst[key] = dict(kind=kind, phase=phases[i], part=link_names[j], obstacle=labels[k],
                                  gap_mm=gap, sample=int(i))
        contacts.extend(worst.values())

    # The base is mounted on the table. Other links see the whole support plane.
    table = np.minimum(a[:, :, 2], b[:, :, 2]) - table_z_m - expanded
    if "upper_workcell_plane" in case:
        # Retain the base-plane check, and also cover the tilted surveyed workcell.
        origin, n = map(np.asarray,case["upper_workcell_plane"])
        if origin.shape!=(3,) or n.shape!=(3,) or not np.isclose(n@n,1.) or n[2]<.99:
            raise ValueError("Invalid arm clearance reference")
        table = np.minimum(table,np.minimum((a-origin)@n,(b-origin)@n)-expanded)
    record("table", ["table"], table[:, 1:, None], names[1:])
    # Unknown yaw is covered by the cube circumsphere. During carry the source
    # follows the tool, so its original location is no longer an obstacle.
    cube_motion = _padded_endpoints(.5 * np.linalg.norm(np.diff(centers, axis=0), axis=2))
    cube_radius = math.sqrt(3.) * cube_side_m / 2 + cube_motion
    if "s4_trial" in case.get("move",{}) or "nominal_stack" in case.get("move",{}):
        from .twin_s4 import payload_shift
        # Preserve every link test on the commanded trajectory. The entire
        # possible payload shift is added to the moving source's swept radius.
        source, = (i for i,c in enumerate(cubes) if c["is_source"])
        source_error = math.dist(cubes[source]["center_m"], case["source_m"])
        cube_radius[:,source] += np.linalg.norm(payload_shift(case)) + source_error
    distance = np.sqrt(_point_sq(centers[:, None], a[:, :, None], b[:, :, None]))
    record("cube", [c["id"] for c in cubes], distance - expanded[:, :, None] - cube_radius[:, None])
    if person is not None:
        if not person.capsules:
            raise ValueError("Person requires body geometry")
        pa = np.array([c.a for c in person.capsules])
        pb = np.array([c.b for c in person.capsules])
        pr = np.array([c.radius for c in person.capsules])
        if np.any(pr <= 0):
            raise ValueError("Invalid person radius")
        distance = _segment_distance(a[:, :, None], b[:, :, None], pa, pb)
        record("person", [c.name for c in person.capsules], distance - expanded[:, :, None] - pr)
    else:
        min_gap["person"] = None

    jump = float(np.max(abs(np.diff(q,axis=0)),initial=0.))
    return dict(**info, contacts=sorted(contacts, key=lambda x: x["sample"]), min_gap_mm=min_gap,
                ik_valid=reason is None, reason=reason, sample_count=len(q), seed_q_rad=seed.tolist(),
                seed_tcp_m_xyzw=(np.asarray(case["seed_tcp_m_xyzw"], float).tolist()
                                 if "seed_tcp_m_xyzw" in case else None),
                seed_verified=measured, seed_position_error_mm=seed_mm, seed_orientation_error_deg=seed_deg,
                model_padding_mm=model_pad, seed_to_home_max_joint_deg=first_jump if measured else None,
                max_joint_step_deg=math.degrees(jump), refined_samples=len(q)-original-int(measured),
                ik_attempts=attempts, max_position_error_mm=mm, max_orientation_error_deg=deg,
                max_sweep_pad_mm=float(sweep.max(initial=0.) * 1000), person_checked=person is not None,
                q_rad=q.tolist(), phases=phases, tcp_m=tcp.tolist())
