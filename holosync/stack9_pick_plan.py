"""Plan RGB stacks from one fresh fused cohort. This module performs no robot IO."""
from collections import Counter
from functools import lru_cache

import numpy as np

from .rgb_stack9 import COLORS
from .stack9_column import ColumnRules
from .stack9_completion import valid_receipts
from .rizon_three_pick import FourFingerOpening


class FingerClearance:
    """Table-plane center spacing based on the four fingers' half-opening."""

    def __init__(self, geometry, side_mm, normal):
        if geometry.get("kind") != "four_finger":
            raise ValueError("Expected four-finger station geometry")
        opening = FourFingerOpening(geometry.get("opening_x_mm"), geometry.get("opening_y_mm"))
        opening.check(side_mm)
        # TCP is centered between the fingers. The operator chose the larger
        # half-opening as the nominal minimum *cube center* spacing.
        self.spacing_mm = max(opening.opening_x_mm, opening.opening_y_mm) / 2
        self.normal = normal

    def blocks(self, jaw_center, neighbor):
        delta = neighbor - jaw_center
        planar = delta - self.normal * (delta @ self.normal)
        distance = float(np.linalg.norm(planar))
        return distance + 1e-8 < self.spacing_mm


def plan_stack9(layout, assessment, gripper_geometry, *, eligible_first=None, next_only=False, include_supports=False,
                focus_site=None):
    """Plan every remaining pick/place, without inventing temporarily hidden cubes.

    Inputs use load_layout()/assess_snapshot() semantics. Positions in moves are
    geometric cube centers, not TCP waypoints. Execution must acquire new
    observations after each release. In next_only mode enumerate all legal
    first transfers, keeping every deferred object in the obstacle map.
    """
    normal = np.asarray(layout["table_normal_xyz"], float)
    side = 1000 * layout["cube_side_m"]
    clearance = FingerClearance(gripper_geometry, side, normal)
    result = dict(status="blocked", reasons=[], moves=[], spacing_mm=clearance.spacing_mm,
                  clearance_mode="half_opening_center_spacing_screen",
                  site_prefix_layers={}, closest_source_pair=None)
    if assessment.get("status") not in ("in_progress", "all_layers_observed"):
        result["reasons"].append("Fresh calibrated camera cohort unavailable")
        return result
    tracks = sorted(assessment["tracks"], key=lambda t: str(t["object_id"]))
    colors = [t["color"] for t in tracks]
    ids = [t["object_id"] for t in tracks]
    counts = Counter(colors)
    groups = len(layout["sites"])
    if groups not in (3,4) or len(set(ids)) != len(ids) or counts != Counter({color: groups for color in COLORS}):
        expected="nine" if groups == 3 else "twelve"
        result["reasons"].append(f"Need {expected} distinct current tracks ({groups} red, {groups} green, {groups} blue); saw {dict(counts)}")
        return result
    positions = np.asarray([t["xyz_mm"] for t in tracks], dtype=float)
    if positions.shape != (groups*len(COLORS), 3) or not np.isfinite(positions).all():
        raise ValueError("Each current track requires a finite XYZ center in mm")

    sites = [site["id"] for site in layout["sites"]]
    if focus_site is not None:
        if not next_only or focus_site not in sites:
            raise ValueError("A focused transfer needs one registered destination")
        result["focus_site"] = focus_site
    surfaces = 1000 * np.asarray([site["surface_center_xyz"] for site in layout["sites"]])
    rules = ColumnRules(layout)
    height_tol = 1000 * layout["observation_tolerance_m"]["height"]
    offsets = positions[:, None, :] - surfaces
    heights = offsets @ normal
    planar = np.linalg.norm(offsets - heights[:, :, None] * normal, axis=2)
    fixed = [[] for _ in sites]
    available = set(range(len(tracks)))
    completed = valid_receipts(layout,assessment)
    for s, site in enumerate(sites):
        if site in completed:
            # The three original obstacle positions remain in every clearance
            # and swept-path check. No source or target can use this column.
            fixed[s] = [ids.index(completed[site]["slot_ids"][c]) for c in COLORS]
            available.difference_update(fixed[s])
            result["site_prefix_layers"][site] = len(COLORS)
            result.setdefault("human_confirmed_sites",[]).append(site)
            continue
        if assessment.get("resume_observations"):
            from .stack9_resume_scene import deferred_pair
            pair = deferred_pair(layout, assessment, site, rules)
            if pair:
                fixed[s] = [ids.index(slot) for slot in pair]
                available.difference_update(fixed[s])
                result["site_prefix_layers"][site] = 2
                result.setdefault("deferred_supports", []).append(site)
                continue
        for layer, color in enumerate(COLORS):
            candidates = np.flatnonzero((planar[:, s] <= rules.radius(layer)) &
                                        (np.abs(heights[:, s] - (layer + .5) * side) <= height_tol))
            if len(candidates) != 1:
                break
            index = int(candidates[0])
            if colors[index] != color:
                break
            if not rules.inside_registered(site,positions[index],layer):
                break
            if not rules.chain(positions[fixed[s]+[index]]):
                break
            fixed[s].append(index)
            available.remove(index)
        result["site_prefix_layers"][site] = len(fixed[s])
    survey = None
    if layout.get("layout_kind") == "surveyed_panels":
        from .stack9_station_profile import survey_for, footprint_info
        survey = survey_for(layout)
    obstacle_only = set()
    for index in sorted(available):
        height = heights[index, 0]
        if survey is not None:
            row = footprint_info(layout,survey,positions[index]*.001)
            issue = row["issue"]
            if issue:
                # Retain the actual track and exclude only its use as a pick.
                # A person may resolve this after other feasible jobs finish.
                obstacle_only.add(index)
                result.setdefault("deferred_sources",[]).append(
                    dict(object_id=ids[index], color=colors[index], reason=issue,
                         source_mm=positions[index].tolist()))
            height = row["height_above_mm"]
        if abs(height - .5 * side) > height_tol:
            if focus_site is not None:
                # A broken remote layer classification cannot invalidate a
                # different tower. Keep the measured position for clearance,
                # never let it become a pick or an intentional support.
                obstacle_only.add(index)
                continue
            result["reasons"].append(f"{ids[index]} {colors[index]} at {height:.1f} mm above "
                                     "the table: expected a scattered cube or an observed supported goal layer")
    if obstacle_only:
        result["obstacle_only"] = [ids[i] for i in sorted(obstacle_only)]
    if result["reasons"]:
        return result
    if not available:
        result["status"] = "complete"
        return result

    pairs = [(float(np.linalg.norm(np.cross(positions[i] - positions[j], normal))), i, j)
             for i in available for j in available if i < j]
    if pairs:
        distance, i, j = min(pairs)
        result["closest_source_pair"] = dict(object_ids=[ids[i], ids[j]], distance_mm=distance)

    # Exclude the source and the destination's intentional lower support(s)
    # only. Every other observed cube and simulated placed cube is an obstacle.
    # Screening the entire vertical column is conservative for short neighbors.
    n = len(tracks)
    drop_surfaces = surfaces.copy()
    for s, column in enumerate(fixed):
        if column:
            # Aim above the measured top support, but use the surveyed table
            # plane for height so observation noise does not accumulate by layer.
            top = positions[column[-1]]
            drop_surfaces[s] = top - normal * ((top - surfaces[s]) @ normal)
    excluded_sites = {}
    for s,site in enumerate(sites):
        if site in result.get("deferred_supports", ()):
            excluded_sites[s] = f"{site} needs a fresh measured support before placing blue"
        if site in rules.reviewed and not fixed[s]:
            # A missing reviewed base is a disturbance, not a new landing site.
            excluded_sites[s] = f"{site} measured base no longer in its reviewed column"
    if survey is not None:
        for s,point in enumerate(drop_surfaces):
            issue = footprint_info(layout,survey,point*.001)["issue"]
            if issue and len(fixed[s]) < len(COLORS):
                excluded_sites[s] = f"{sites[s]} placement blocked by {issue}"
    centers = np.vstack((positions, drop_surfaces))
    delta = centers[None, :, :] - centers[:, None, :]
    distances = np.linalg.norm(delta - (delta @ normal)[:, :, None] * normal, axis=2)
    geometry_blocked = distances + 1e-8 < clearance.spacing_mm
    blocked = geometry_blocked
    start_depths = tuple(map(len, fixed))
    initial_remaining = tuple(sorted(available))
    first_rejections = dict.fromkeys(excluded_sites.values(), True)
    def support_fields(s, layer):
        if len(fixed[s]) == layer-1 and (layer == 3 or (layer == 2 and (include_supports or sites[s] in rules.reviewed))):
            return {"support_centers_ots_m": (positions[fixed[s]]/1000).tolist()}
        return {}

    @lru_cache(maxsize=None)
    def can_start(i, s):
        if eligible_first is None:
            return True
        layer = start_depths[s] + 1
        return eligible_first(dict(object_id=ids[i], color=colors[i], site=sites[s], layer=layer,
                                   source_center_ots_m=(positions[i]/1000).tolist(),
                                   place_center_ots_m=((drop_surfaces[s] + (layer-.5)*side*normal)/1000).tolist(),
                                   **support_fields(s, layer)))

    @lru_cache(maxsize=None)
    def search(remaining, depths):
        if not remaining:
            return ()
        candidates = []
        for i in remaining:
            if i in obstacle_only:
                continue
            sources = [j for j in remaining if j != i]
            for s, depth in enumerate(depths):
                if s in excluded_sites or (focus_site is not None and sites[s] != focus_site):
                    continue
                if depth == len(COLORS) or colors[i] != COLORS[depth]:
                    continue
                neighbors = list(sources)
                drop_neighbors = list(sources)
                for d, fixed_layers in enumerate(fixed):
                    occupied = list(fixed_layers)
                    if depths[d] > start_depths[d]:
                        occupied.append(n + d)
                    neighbors.extend(occupied)
                    if d != s:
                        drop_neighbors.extend(occupied)
                occupied_at_pick = next((j for j in neighbors if blocked[i][j]), None)
                occupied_at_drop = next((j for j in drop_neighbors if blocked[n + s][j]), None)
                if occupied_at_pick is not None or occupied_at_drop is not None:
                    if blocked is geometry_blocked and remaining == initial_remaining:
                        at_pick = occupied_at_pick is not None
                        index = occupied_at_pick if at_pick else occupied_at_drop
                        other = ids[index] if index < n else sites[index-n]
                        message = (f"{ids[i]} pick blocked by {other}" if at_pick else
                                   f"{sites[s]} placement blocked by {other}")
                        first_rejections[message] = True
                    continue
                if remaining != initial_remaining or can_start(i, s):
                    candidates.append((depth, distances[i, n + s], i, s))
        if next_only:
            # Free an occupied site before filling further towers. Alternatives
            # are mutually exclusive, never a queue of unverified transfers.
            def rank(item):
                depth, travel, i, s = item
                frees = any(blocked[i,n+j] for j in range(len(sites)) if j!=s)
                return (not frees,depth,travel,i,s)
            return tuple((i,s,depth+1) for depth,_,i,s in sorted(candidates,key=rank)) or None
        for _, _, i, s in sorted(candidates):
            next_depths = list(depths)
            next_depths[s] += 1
            tail = search(tuple(j for j in remaining if j != i), tuple(next_depths))
            if tail is not None:
                return ((i, s, next_depths[s]),) + tail
        return None

    result["remaining_count"] = len(initial_remaining)
    # An excluded pick cannot be consumed by a full-sequence search. Still
    # enumerate all usable alternatives in the live one-transfer planner.
    path = None if obstacle_only and not next_only else search(initial_remaining, start_depths)
    if path is None:
        result["reasons"].append("No eligible next transfer with current clearance and supports" if next_only else
                                 "No complete pick/place sequence with current finger spacing and support layout")
        result["reasons"].extend(first_rejections)
        for item in result.get("deferred_sources",()):
            point = np.asarray(item["source_mm"]).round(1).tolist()
            result["reasons"].append(f"PICK AREA | {item['object_id']} {item['color']} | "
                                     f"{item['reason']} | OTS mm {point}")
        return result
    # Among feasible plans, maximize the tightest pick/place center distance.
    # This can empty a future stack's neighborhood before building that stack.
    # Search only the finite distances in this cohort; no new acceptance margin.
    choices = np.unique(distances[np.triu_indices_from(distances, k=1)])
    low, high = 0, len(choices)
    while not next_only and low < high:
        middle = (low + high) // 2
        blocked = geometry_blocked | (distances + 1e-8 < choices[middle])
        search.cache_clear()
        candidate = search(initial_remaining, start_depths)
        if candidate is None:
            high = middle
        else:
            path = candidate
            low = middle + 1
    location = list(range(n))
    placed_at = {i: s for s, column in enumerate(fixed) for i in column}

    def nearest_neighbor(point, neighbors):
        pair = min(((float(distances[point, location[j]]), j) for j in neighbors), default=None)
        return None if pair is None else dict(object_id=ids[pair[1]], distance_mm=pair[0])

    for i, s, layer in path:
        target = drop_surfaces[s] + (layer - .5) * side * normal
        pick_neighbor = nearest_neighbor(i, (j for j in range(n) if j != i))
        place_neighbor = nearest_neighbor(n + s, (j for j in range(n) if j != i and placed_at.get(j) != s))
        result["moves"].append(dict(object_id=ids[i], color=colors[i], site=sites[s], layer=layer,
                                    source_center_ots_m=(positions[i] / 1000.).tolist(),
                                    place_center_ots_m=(target / 1000.).tolist(),
                                    nearest_pick_neighbor=pick_neighbor, nearest_place_neighbor=place_neighbor))
        result["moves"][-1].update(support_fields(s, layer))
        if not next_only:
            location[i] = n + s
            placed_at[i] = s
    if next_only:
        result["candidates"] = result["moves"]
        result["moves"] = result["moves"][:1]
        result["planning_scope"] = "one_verified_transfer"
        result["clearance_rejections"] = list(first_rejections)
    result["status"] = "ready"
    return result
