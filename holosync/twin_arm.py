"""Offline Rizon 4 geometry in robot-base metres, +Z up.

The archived Flexiv RDK URDF is the *nominal* model. Its dynamics are blurred.
Keep feedback-based tool placement separate from this model. Neither the IK
approximation nor the geometric envelopes are suitable for issuing commands.
"""
from functools import lru_cache
import math
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


URDF = (Path(__file__).resolve().parents[1] / "from_ubuntu" / "flexiv_rdk" /
        "resources" / "flexiv_rizon4_kinematics.urdf")
TCP_M = .200
IK_STEP_RAD = .15
_NAMES = ("base_link", *(f"link{i}" for i in range(1, 8)), "flange", "tcp")

# Segment endpoints and radii, in local link mm. Volume-minimizing fits to
# the union of the archived visual and collision meshes, endpoints snapped to
# mm, radii rounded OUT after snapping. Tests check every vertex of both meshes.
# These include geometry only, not model disagreement or tracking uncertainty.
_ENVELOPES = np.array([
    [0, 0, 20, 0, 0, 90, 87],
    [0, 0, 33, 0, -11, 212, 72],
    [-1, 34, -2, 0, 36, 151, 73],
    [0, 0, 30, -20, 8, 192, 61],
    [0, 33, -3, -20, 24, 160, 61],
    [0, 0, 30, 0, -6, 191, 60],
    [-4, 34, 15, 4, 71, 112, 74],
    [0, 0, 21, 0, 0, 44, 57],
], float) / 1000.


def _vec(value, n):
    v = np.asarray(value, dtype=float)
    if v.shape != (n,) or not np.isfinite(v).all():
        raise ValueError(f"Expected {n} finite coordinates")
    return v


@lru_cache(maxsize=1)
def _model():
    root = ET.parse(URDF).getroot()
    joints = root.findall("joint")
    if (len(joints) != 8 or joints[-1].get("type") != "fixed"
            or [j.find("parent").get("link") for j in joints] != list(_NAMES[:8])
            or [j.find("child").get("link") for j in joints] != list(_NAMES[1:9])):
        raise ValueError("Expected the archived Rizon 4 chain through its fixed flange")
    origins = np.repeat(np.eye(4)[None], 10, axis=0)
    for i, joint in enumerate(joints, 1):
        origin = joint.find("origin")
        origins[i, :3, :3] = Rotation.from_euler("xyz", origin.get("rpy").split()).as_matrix()
        origins[i, :3, 3] = origin.get("xyz").split()
    origins[-1, 2, 3] = TCP_M
    axes = np.array([j.find("axis").get("xyz").split() for j in joints[:7]], float)
    limits = np.array([[j.find("limit").get(key) for j in joints[:7]]
                       for key in ("lower", "upper")], float)
    # Rodrigues: pre-multiply skew matrices by each constant joint orientation.
    skew = np.cross(np.eye(3), axes[:, None, :])
    linear = origins[1:8, :3, :3] @ skew
    return origins, axes, limits, linear, linear @ skew


def _relative(q):
    origins, _, _, linear, quadratic = _model()
    frames = origins.copy()
    frames[1:8, :3, :3] += (np.sin(q)[:, None, None] * linear
                             + (1 - np.cos(q))[:, None, None] * quadratic)
    return frames


def _chain(q):
    frames = _relative(q)
    for i in range(2, len(frames)):
        frames[i] = frames[i - 1] @ frames[i]
    return frames


@lru_cache(maxsize=1)
def reach_geometry():
    """Fixed shoulder, wrist point in TCP coordinates and path-length upper bound.

    Pick one point on each joint axis. Each adjacent pair belongs to the
    intervening rigid link, so its distance is invariant under all seven
    revolute joints. The sum bounds the shoulder-to-wrist chord by the
    triangle inequality. Offsets merely choose points on the nominal axes,
    independent of joint measurements, target positions or obstacles.
    """
    frames = _chain(np.zeros(7))
    axes = _model()[1]
    offsets = np.array([.210, -.030, 0., 0., 0., .070, -.055])
    joints = frames[1:8]
    points = joints[:, :3, 3] + np.einsum("ijk,ik->ij", joints[:, :3, :3], axes * offsets[:, None])
    tcp = frames[-1]
    wrist = tcp[:3, :3].T @ (points[-1] - tcp[:3, 3])
    upper = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
    return tuple(points[0]), tuple(wrist), float(upper)


@lru_cache(maxsize=1)
def joint_speed_limits():
    """Nominal URDF rad/s, only used to screen interpolated IK diagnostics."""
    joints = ET.parse(URDF).getroot().findall("joint")[:7]
    speeds = _vec([j.find("limit").get("velocity") for j in joints], 7)
    if not np.all(speeds > 0.):
        raise ValueError("Invalid URDF joint velocity limits")
    return tuple(speeds)


def arm_fk(q_rad):
    """Return base-from-frame matrices keyed by base_link, link1..7, flange, tcp."""
    return dict(zip(_NAMES, _chain(_vec(q_rad, 7))))


def joint_seed(q_rad):
    """Read a measured configuration. Never coerce a missing joint or clip a sensor value."""
    raw = np.asarray(q_rad)
    if (raw.shape != (7,) or raw.dtype.kind not in "ufi"
            or any(isinstance(v, (bool, np.bool_)) for v in q_rad)):
        raise ValueError("Expected numeric Home joint positions")
    q = _vec(q_rad, 7)
    lo, hi = _model()[2]
    if np.any(q < lo) or np.any(q > hi):
        raise ValueError("Home joints outside nominal URDF limits")
    return q.copy()


def fk_errors(q_rad, flange_base_m_xyzw, tcp_base_m_xyzw):
    """Compare nominal FK against simultaneous controller poses, not ground truth."""
    frames = arm_fk(q_rad)
    result = {}
    for name, pose in (("flange", flange_base_m_xyzw), ("tcp", tcp_base_m_xyzw)):
        pose = _vec(pose, 7)
        relative = Rotation.from_quat(pose[3:]).inv() * Rotation.from_matrix(frames[name][:3, :3])
        result[name + "_mm"] = float(1000 * np.linalg.norm(pose[:3] - frames[name][:3, 3]))
        result[name + "_deg"] = float(np.degrees(relative.magnitude()))
    return result


def arm_capsules(q_rad, margin_m=0.):
    """One (name, start, end, radius) per link, in base metres. Excludes the tool."""
    if not np.isfinite(margin_m) or margin_m < 0:
        raise ValueError("Expected non-negative finite envelope padding")
    frames = _chain(_vec(q_rad, 7))[:8]
    points = (_ENVELOPES[:, :6].reshape(8, 2, 3) @ frames[:, :3, :3].transpose(0, 2, 1)
              + frames[:, None, :3, 3])
    return [("rizon_" + name, a, b, float(radius + margin_m))
            for name, (a, b), radius in zip(_NAMES, points, _ENVELOPES[:, 6])]


def rotation_vector(relative):
    """Principal rotation vector of an SO(3) matrix from the FK chain.

    Avoid validating and converting two Rotation objects at every IK iteration.
    Near pi the antisymmetric part cannot determine the axis reliably.
    """
    cosine = .5 * (relative[0,0] + relative[1,1] + relative[2,2] - 1.)
    if cosine < -.99999:
        return Rotation.from_matrix(relative).as_rotvec()
    skew = np.array([relative[2,1]-relative[1,2], relative[0,2]-relative[2,0],
                     relative[1,0]-relative[0,1]]) * .5
    sine = math.sqrt(skew @ skew)
    return skew if sine < 1e-10 else skew * (math.atan2(sine, cosine) / sine)


def solve_arm_ik(tcp_base_m_xyzw, seed_q_rad, *, max_iterations=35):
    """Approximate a logged TCP pose for offline display, close to the previous seed.

    Bounded damped least squares returns the best iterate even if unreachable.
    The caller must check the FK residual. The actual elbow cannot be recovered
    uniquely from a six-dimensional TCP pose for a seven-axis arm.
    """
    goal = _vec(tcp_base_m_xyzw, 7)
    target = Rotation.from_quat(goal[3:]).as_matrix()
    _, axes, limits, _, _ = _model()
    q = np.clip(_vec(seed_q_rad, 7), *limits)

    def residual(frames):
        end = frames[-1]
        angular = rotation_vector(target @ end[:3, :3].T)
        return np.concatenate([goal[:3] - end[:3, 3], TCP_M * angular])

    frames = _chain(q)
    err = residual(frames)
    damping = .002
    jac = np.empty((6, 7))
    for _ in range(max_iterations):
        if err @ err < 1.e-12:
            break
        directions = (frames[1:8, :3, :3] @ axes[:, :, None])[:, :, 0]
        arms = frames[-1, :3, 3] - frames[1:8, :3, 3]
        # Cross products per joint for the fixed-size translational Jacobian.
        x, y, z = directions.T
        u, v, w = arms.T
        jac[0] = y*w - z*v
        jac[1] = z*u - x*w
        jac[2] = x*v - y*u
        jac[3:] = TCP_M * directions.T
        step = jac.T @ np.linalg.solve(jac @ jac.T + damping**2 * np.eye(6), err)
        proposed = np.clip(q + step / max(1., np.max(abs(step)) / IK_STEP_RAD), *limits)
        candidate = _chain(proposed)
        change = residual(candidate)
        if change @ change < err @ err:
            q, frames, err = proposed, candidate, change
            damping = max(.0005, damping / 2)
        else:
            damping *= 4
            if damping > 2.:
                break
    return q


def _meshes(index):
    """Read the RDK visual groups and binary STL. No edits to the original assets."""
    folder = URDF.parent / "meshes" / "rizon4"
    vertices, groups = [], {}
    # These OBJ files have truncated last faces/normal indices in the SDK copy.
    # Rebuild normals from complete triangles; keep the original material split.
    for line in (folder / "visual" / f"link{index}.obj").read_text(encoding="utf8").splitlines():
        if line.startswith("v "):
            vertices.append(line.split()[1:4])
        elif line.startswith("usemtl "):
            group = groups.setdefault(line.split()[1], [])
        elif line.startswith("f "):
            parts = line.split()[1:]
            if len(parts) == 3 and all("//" in part for part in parts):
                group.append([int(s.split("/")[0]) - 1 for s in parts])
    vertices = np.asarray(vertices, dtype=float)
    for material, faces in groups.items():
        used, inverse = np.unique(np.array(faces).ravel(), return_inverse=True)
        yield material, vertices[used], inverse.reshape(-1, 3)
    stl = np.fromfile(folder / "collision" / f"link{index}.stl",
                      dtype=[("normal", "<3f4"), ("xyz", "<9f4"), ("attr", "<u2")], offset=84)
    points, inverse = np.unique(stl["xyz"].reshape(-1, 3), axis=0, return_inverse=True)
    yield "collision", points, inverse.reshape(-1, 3)


def _fmt(data):
    return " ".join(f"{v:.12g}" for v in np.ravel(data))


@lru_cache(maxsize=1)
def _assets():
    meshes = []
    geoms = []
    shades = {"robot": ".86 .89 .92 1", "cover": ".57 .61 .66 1"}
    for i in range(8):
        parts = []
        for material, points, faces in _meshes(i):
            name = "rizon_" + _NAMES[i] + "_" + material
            shape = " ".join(map(str, faces.ravel().tolist()))
            meshes.append(f'<mesh name="{name}" vertex="{_fmt(points)}" face="{shape}"/>')
            if material == "collision":
                props = 'rgba="0 0 0 0" group="3" contype="1" conaffinity="1"'
            else:
                props = f'rgba="{shades[material]}" group="1" contype="0" conaffinity="0" mass="0"'
            parts.append(f'<geom type="mesh" name="{name}" mesh="{name}" {props}/>')
        geoms.append("".join(parts))
    return "".join(meshes), geoms


def arm_xml(q_rad=None):
    """Return inline MJCF (asset contents, worldbody contents), compiler radians.

    With q, freeze a recorded pose. Without q, expose rizon_joint1..7 for
    qpos replay via mj_forward. No actuators or calibrated dynamic model.
    """
    _, axes, limits, _, _ = _model()
    assets, geoms = _assets()
    frames = _relative(np.zeros(7) if q_rad is None else _vec(q_rad, 7))
    parts = []
    for i, name in enumerate(_NAMES[:-1]):
        pose = frames[i]
        quat = np.roll(Rotation.from_matrix(pose[:3, :3]).as_quat(), 1)
        parts.append(f'<body name="rizon_{name}" pos="{_fmt(pose[:3, 3])}" quat="{_fmt(quat)}">')
        if q_rad is None and 1 <= i <= 7:
            parts.append(f'<joint name="rizon_joint{i}" type="hinge" axis="{_fmt(axes[i-1])}" '
                         f'limited="true" range="{_fmt(limits[:, i-1])}"/>')
        if i < 8:
            parts.append(geoms[i])
    parts.append(f'<site name="rizon_tcp" pos="0 0 {TCP_M}" size=".002" rgba="0 0 0 0"/>')
    return assets, "".join(parts) + "</body>" * 9
