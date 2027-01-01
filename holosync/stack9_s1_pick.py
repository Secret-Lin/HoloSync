"""One supervised transfer of the red cube observed beside S1 on station01."""
from collections import Counter

import numpy as np

from .rgb_stack9 import COLORS
from .stack9_pick_plan import FingerClearance


# RGB-fusion median of T5, artifacts/rgb_stack9/scatter_preflight_20261209_01/report.json.
# The reference selects a color and region. Only the current cohort supplies the pick XYZ.
SOURCE_OTS_MM = (191.6674053658395, 15.014516500359074, 155.19305182529732)
SITE_OTS_M = (.205, .00119248, .135)
WORLD_REVISION = "station01-motive-20261202-probe01"


def plan_s1_red(layout, assessment, geometry):
    """Return at most one red-to-S1 bottom move for the designated camera trial."""
    n = np.asarray(layout["table_normal_xyz"])
    side = 1000 * layout["cube_side_m"]
    clearance = FingerClearance(geometry, side, n)
    result = dict(status="blocked", reasons=[], moves=[], spacing_mm=clearance.spacing_mm,
                  clearance_mode="half_opening_center_spacing_screen", site_prefix_layers={"S1": 0},
                  closest_source_pair=None, designated_source_ots_mm=list(SOURCE_OTS_MM))
    site = next((s for s in layout["sites"] if s["id"] == "S1"), None)
    if (layout.get("world_reference_id") != WORLD_REVISION or site is None
            or not np.allclose(site["surface_center_xyz"], SITE_OTS_M, atol=1e-9, rtol=0)):
        result["reasons"].append("This single-cube trial is bound to the recorded station01 S1 site")
        return result
    if assessment.get("status") not in ("in_progress", "all_layers_observed"):
        result["reasons"].append("A fresh, calibrated camera cohort is required")
        return result
    tracks = assessment["tracks"]
    ids = [t["object_id"] for t in tracks]
    colors = [t["color"] for t in tracks]
    if len(set(ids)) != 9 or Counter(colors) != {c: 3 for c in COLORS}:
        result["reasons"].append("Need nine distinct current camera tracks, three of each color")
        return result
    pos = np.asarray([t["xyz_mm"] for t in tracks], dtype=float)
    if pos.shape != (9, 3) or not np.isfinite(pos).all():
        result["reasons"].append("Invalid fused cube center in current scene")
        return result
    planar_tol = 1000 * layout["observation_tolerance_m"]["planar"]
    height_tol = 1000 * layout["observation_tolerance_m"]["height"]
    target = 1000 * np.asarray(site["surface_center_xyz"]) + n * side / 2
    at_table = np.abs((pos-target) @ n) <= height_tol
    red = np.asarray(colors) == "red"
    source_region = np.linalg.norm(np.cross(pos-SOURCE_OTS_MM, n), axis=1) <= planar_tol
    goal_dist = np.linalg.norm(np.cross(pos-target, n), axis=1)
    source_candidates = np.flatnonzero(source_region & red & at_table)
    in_goal = np.flatnonzero((goal_dist <= planar_tol) & at_table)
    if len(in_goal):
        if len(in_goal) == 1 and red[in_goal[0]] and not len(source_candidates):
            result.update(status="complete", site_prefix_layers={"S1": 1})
        else:
            result["reasons"].append("S1 bottom already occupied; no pick requested")
        return result
    if len(source_candidates) != 1:
        result["reasons"].append("Expected one floor-level red cube in the previously observed source window "
                                 f"around OTS XYZ mm {np.round(SOURCE_OTS_MM,1).tolist()}")
        return result
    i = int(source_candidates[0])
    pick_dist = np.linalg.norm(np.cross(pos-pos[i], n), axis=1)
    neighbors = [j for j in range(len(tracks)) if j != i]

    def nearest(distances):
        j = min(neighbors, key=lambda j: distances[j])
        return dict(object_id=ids[j], distance_mm=float(distances[j]))

    pick_neighbor, place_neighbor = nearest(pick_dist), nearest(goal_dist)
    for label, nearest_track in (("source", pick_neighbor), ("S1 placement", place_neighbor)):
        if nearest_track["distance_mm"] + 1.e-8 < clearance.spacing_mm:
            result["reasons"].append(f"{label} blocked by {nearest_track['object_id']}, "
                                     f"planar center distance {nearest_track['distance_mm']:.1f} mm")
    if result["reasons"]:
        return result
    result["moves"].append(dict(object_id=ids[i], color="red", site="S1", layer=1,
                                source_center_ots_m=(pos[i]/1000).tolist(), place_center_ots_m=(target/1000).tolist(),
                                nearest_pick_neighbor=pick_neighbor, nearest_place_neighbor=place_neighbor))
    result["status"] = "ready"
    return result
