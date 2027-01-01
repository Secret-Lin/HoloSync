"""Nominal separation evidence for one extra cube in a surveyed Stack12 scene.

Only for Stack9 transfers after Home. This says nothing about the identity of
an observation, an unseen obstacle, a person, or permission to move.
"""
import math

import numpy as np

from .rizon_home import PICK_BASE_RADIUS_MM
from .spatial import RigidTransform
from .stack9_station_profile import context
from .station_init import DEFAULT_STATION, read_json
from .twin_arm import arm_capsules, arm_fk, reach_geometry


def _link_limits():
    """All joint configurations, including redundancy not captured in a plan."""
    zero = np.zeros(7)
    frames = arm_fk(zero)
    # A fixed point on axis 1, then one point on each successive joint axis.
    # Distances between neighbours, and from an axis to its own link's capsule
    # endpoints, are invariant under rotation. Sum them to bound the chord.
    points = np.vstack([reach_geometry()[0]] +
                       [frames[f"link{i}"][:3, 3] for i in range(2, 8)])
    lengths = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    limits = {}
    for i, (name, a, b, radius) in enumerate(arm_capsules(zero)):
        if name != ("rizon_base_link" if i == 0 else f"rizon_link{i}") or not radius > 0:
            raise ValueError("Unverified arm capsule")
        j = max(i - 1, 0)  # The base is fixed relative to the shoulder.
        end = max(math.dist(p, points[j]) for p in (a, b))
        limits[name] = 1000 * float(lengths[j] + end + radius)
    if len(limits) != 8 or not all(math.isfinite(v) for v in limits.values()):
        raise ValueError("Incomplete arm geometry")
    return points[0], limits


def _tool_limits(binding, layout):
    from .home_recovery_geometry import prepare_entry_model
    from .stack9_home_arm import _expanded_tool
    from .stack9_nominal import BIAS

    # Bound both wrist arrays and their supports, all rigid boxes and the
    # entire flexible stroke. No assumption about jaw position or rotation.
    model = _expanded_tool(prepare_entry_model(), binding)
    boxes = 1000 * float(np.linalg.norm(abs(model.centers) + model.halves, axis=1).max())
    fingers = 1000 * (model.root_radius_m + model.finger_reach_m)
    # The loaded twin boxes include every cube yaw, from commanded to
    # predicted centre. Add the full displacement in any direction.
    side = layout["cube_side_m"] * 1000
    payload = (abs(layout["grasp_above_support_mm"] - side / 2) +
               math.hypot(side, side / 2) + math.hypot(*BIAS))
    if not model.surveyed or not all(math.isfinite(v) and v > 0 for v in (boxes, fingers, payload)):
        raise ValueError("Incomplete tool geometry")
    return max(boxes, fingers, payload), payload, 1000 * model.margin_m


def remote_cube_proof(layout, base, xyz_mm):
    """Return numerical bounds for a separated nominal cube in OTS mm, else None.

    Every pick/place TCP endpoint is inside PICK_BASE_RADIUS_MM. Convexity
    covers the straight segments between them. The tool sphere covers all
    orientations. Link bounds use the shoulder instead of the TCP or base.
    """
    try:
        raw = np.asarray(xyz_mm)
        if (raw.shape != (3,) or raw.dtype.kind not in "ufi" or not np.isfinite(raw).all()
                or any(isinstance(v, (bool, np.bool_)) for v in xyz_mm)
                or not isinstance(layout, dict) or type(base) is not RigidTransform):
            return None
        # context validates the signed-off survey, active registration and tool.
        (active, _, _), binding = context(layout, read_json(DEFAULT_STATION)["robot"]["gripper_geometry"])
        if base != active or binding["scope"] != "stack12_surveyed_panels":
            return None
        point = base.point(raw.astype(float) / 1000)
        shoulder, links = _link_limits()
        tool, payload, margin = _tool_limits(binding, layout)
        distance = 1000 * math.hypot(*point)
        shoulder_distance = 1000 * math.dist(point, shoulder)
        cube = 1000 * math.sqrt(3) * layout["cube_side_m"] / 2
        # In addition to the larger of the twin's arm/tool margins, leave a
        # further 100 mm exclusion band. This includes the 10 + 10 mm model
        # allowances in twin_body_check._start. No motion thresholds change.
        reserve = max(10., margin) + 100.
        arm_gap = shoulder_distance - max(links.values()) - cube - reserve
        tool_gap = distance - PICK_BASE_RADIUS_MM - tool - cube - reserve
        if not all(math.isfinite(gap) and gap > 1.e-6 for gap in (arm_gap, tool_gap)):
            return None
        return dict(distance_base_mm=distance, distance_shoulder_mm=shoulder_distance,
                    arm_radius_mm=max(links.values()), link_radii_mm=links,
                    tcp_radius_mm=PICK_BASE_RADIUS_MM, tool_radius_mm=tool,
                    payload_radius_mm=payload, cube_radius_mm=cube, reserve_mm=reserve,
                    arm_gap_mm=arm_gap, tool_gap_mm=tool_gap, minimum_gap_mm=min(arm_gap, tool_gap))
    except (ArithmeticError, AttributeError, KeyError, IndexError, OSError, TypeError, ValueError):
        # Missing or stale geometry cannot retire a conflict.
        return None
