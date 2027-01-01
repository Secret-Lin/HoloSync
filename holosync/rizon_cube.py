"""Fit the measured, exposed square face of a cube in the EE marker frame.

Looking straight at the face from OUTSIDE the cube, probe upper left, upper
right, lower right and lower left. With this winding, +x is along P1 to P2,
+y along P1 to P4, and +z points inside. A single face cannot verify the sign
of its normal or the axes of a gripper. All four tips must first be mapped
into the same marker frame at their respective measurement times.
"""
import math
from numbers import Real

import numpy as np
from scipy.spatial.transform import Rotation

from .spatial import RigidTransform


# Engineering gates for the 30 mm reference object, not a TCP accuracy claim.
LIMITS = {"edge_error_max_mm": 1.5, "diagonal_error_max_mm": 1.5,
          "angle_error_max_deg": 5., "plane_max_mm": .6,
          "fit_rms_mm": .8, "fit_max_mm": 1.25}


def _numeric(value, shape, name):
    a = np.asarray(value, dtype=object)
    if a.shape != shape or any(isinstance(v, bool) or not isinstance(v, Real)
                               or not math.isfinite(v) for v in a.flat):
        raise ValueError(f"{name} must contain finite numbers with shape {shape}")
    return a.astype(float)


def _mount(value):
    if value is None or isinstance(value, RigidTransform):
        return value
    if not isinstance(value, dict):
        raise ValueError("Expected flange_from_marker pose")
    p = _numeric(value.get("position"), (3,), "flange_from_marker.position")
    q = _numeric(value.get("rotation"), (4,), "flange_from_marker.rotation")
    if abs(math.hypot(*q)-1) > .001 or math.hypot(*p) > 3.:
        raise ValueError("Check flange_from_marker units (m) and unit quaternion (xyzw)")
    return RigidTransform(p, q)


def _pose(transform):
    return dict(position=list(transform.position), rotation=list(transform.rotation))


def solve_face(corners, side_mm=30., flange_from_marker=None):
    """Return geometry diagnostics and, only on success, the measured cube pose.

    A passing square test cannot distinguish reverse winding: opposite centers
    are a full side apart. Never use the face's in-plane axes as a calibrated
    tool orientation without an independent gripper reference.
    """
    if (isinstance(side_mm, bool) or not isinstance(side_mm, Real) or
            not math.isfinite(side_mm) or not 0 < side_mm <= 1000):
        raise ValueError("Expected a positive side length in mm, at most 1000 mm")
    side = float(side_mm)
    p = _numeric(corners, (4, 3), "corners")
    if np.max(np.abs(p)) > 3.:
        raise ValueError("Check marker-relative corners are in metres")
    mount = _mount(flange_from_marker)
    center = p.mean(axis=0)
    points = (p-center)*1000.
    edges = np.roll(points, -1, axis=0)-points
    lengths = np.linalg.norm(edges, axis=1)
    diagonals = np.linalg.norm(points[:2]-points[2:], axis=1)
    _, plane_scales, vt = np.linalg.svd(points, full_matrices=False)
    metrics = dict(edges_mm=lengths.tolist(), diagonals_mm=diagonals.tolist(),
                   edge_error_max_mm=float(np.max(np.abs(lengths-side))),
                   diagonal_error_max_mm=float(np.max(np.abs(diagonals-side*math.sqrt(2)))),
                   plane_max_mm=float(np.max(np.abs(points @ vt[-1]))))
    reasons = []
    report = dict(quality_status="rejected", side_mm=side, limits=dict(LIMITS),
                  metrics=metrics, reasons=reasons, units="m", quaternion_order="xyzw",
                  marker_from_cube=None, flange_from_cube=None,
                  face_center_marker_m=center.tolist(), inward_normal_marker=None,
                  center_candidates_marker_m=None, physical_grasp_verified=False,
                  normal_sign_basis="clockwise from outside; reversing the order reverses the normal",
                  orientation_basis="measured cube face only; gripper axes unverified")

    # A convex perimeter must have four strictly same-signed turns after
    # projection to the least-squares plane, regardless of that plane's sign.
    turns = np.cross(edges, np.roll(edges, -1, axis=0)) @ vt[-1]
    if (plane_scales[1] < side*1e-6 or np.min(lengths) < side*1e-6 or
            not (np.all(turns > 0.) or np.all(turns < 0.))):
        reasons.append("Crossed, concave or degenerate perimeter; recheck P1 through P4")
        return report
    directions = edges/lengths[:, None]
    dots = np.sum(-np.roll(directions, 1, axis=0)*directions, axis=1)
    angles = np.degrees(np.arccos(np.clip(dots, -1., 1.)))
    metrics.update(corner_angles_deg=angles.tolist(),
                   angle_error_max_deg=float(np.max(np.abs(angles-90.))))

    # Solve the 3x2 orthogonal Procrustes problem without changing side length.
    template = np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])*side/2.
    u, _, vt = np.linalg.svd(points.T @ template, full_matrices=False)
    axes = u @ vt
    normal = np.cross(axes[:, 0], axes[:, 1])
    distances = np.linalg.norm(points-template @ axes.T, axis=1)
    metrics.update(fit_rms_mm=float(np.sqrt(np.mean(distances**2))),
                   fit_max_mm=float(distances.max()), fit_per_corner_mm=distances.tolist())
    for name, limit in LIMITS.items():
        if metrics[name] > limit:
            reasons.append(f"{name}={metrics[name]:.4f} exceeds {limit:g}")
    if reasons:
        return report

    shift = normal*(side/2000.)
    rotation = Rotation.from_matrix(np.column_stack((axes, normal))).as_quat()
    measured = RigidTransform(center+shift, rotation)
    report.update(quality_status="accepted", inward_normal_marker=normal.tolist(),
                  center_candidates_marker_m={"inward": (center+shift).tolist(),
                                              "opposite": (center-shift).tolist()},
                  marker_from_cube=_pose(measured),
                  flange_from_cube=_pose(mount.compose(measured)) if mount else None)
    return report
