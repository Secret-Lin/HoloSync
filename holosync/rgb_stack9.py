"""Observe mixed RGB towers using fresh fused camera tracks in surveyed coordinates."""
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from .stack9_column import ColumnRules


COLORS = ("red", "green", "blue")
SHORT = {"red": "R", "green": "G", "blue": "B", "unobserved": "-", "ambiguous": "?"}


def site_count(layout):
    """One cube per colour per site. Partial legacy fixtures describe only local sites."""
    return max(3, len(layout.get("sites", ())))


def cube_count(layout):
    return site_count(layout) * len(COLORS)


def goal_scope(layout):
    return "four_site_goal_window" if site_count(layout) == 4 else "three_site_goal_window"


def work_surface_offset_m(layout):
    """Signed displacement from the survey along its upward normal, already in site XYZ."""
    offset = layout.get("work_surface_offset_m", 0.)
    expected = -.001 if layout.get("layout_kind") == "dual_qr" else 0.
    if type(offset) not in (float, int) or offset != expected:
        raise ValueError("Work surface offset does not match the selected layout")
    return offset


def load_layout(path):
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    work_surface_offset_m(data)
    if (data["frame"] != "ots_world" or data["position_units"] != "m"
            or tuple(data["layers_bottom_to_top"]) != COLORS or not data["calibration_id"]
            or not math.isfinite(data["cube_side_m"]) or data["cube_side_m"] <= 0):
        raise ValueError("Expected a calibrated red/green/blue stack layout in OTS metres")
    normal = np.array(data["table_normal_xyz"], dtype=float)
    if normal.shape != (3,) or not math.isclose(np.linalg.norm(normal), 1., abs_tol=1e-6) or normal[1] < .99:
        raise ValueError("Expected a unit table normal pointing up in the OTS frame")
    sites = data["sites"]
    if len(sites) not in (3, 4) or len({site["id"] for site in sites}) != len(sites):
        raise ValueError("Expected three or four distinct stack sites")
    centers = [np.array(site["surface_center_xyz"], dtype=float) for site in sites]
    if any(c.shape != (3,) or not np.isfinite(c).all() for c in centers):
        raise ValueError("Invalid stack site position")
    if any(np.linalg.norm(np.cross(a - b, normal)) < 2 * data["cube_side_m"]
           for i, a in enumerate(centers) for b in centers[i + 1:]):
        raise ValueError("Overlapping stack site footprints")
    for axis in ("planar", "height"):
        if not 0 < data["observation_tolerance_m"][axis] < data["cube_side_m"] / 2:
            raise ValueError("Stack observation tolerances must be positive and below half the cube edge")
    # Normalize archived layouts too, so a missing optional default does not
    # masquerade as a change in physical camera or site registration.
    data.setdefault("max_stack_offset_m",data["cube_side_m"]/2)
    ColumnRules(data)
    return data


def observed_stacks(tracks, normal, side_mm):
    """Group this cohort's centers in the table plane and order them along the normal."""
    if not tracks:
        return []
    xyz = np.array([t["xyz_mm"] for t in tracks])
    heights = xyz @ normal
    planar = xyz - heights[:, None] * normal
    distance = np.linalg.norm(planar[:, None] - planar[None, :], axis=2)
    radius = .60 * side_mm
    adjacent = distance <= radius
    remaining = set(range(len(tracks)))
    towers = []
    while remaining:
        frontier = [remaining.pop()]
        members = []
        while frontier:
            i = frontier.pop()
            members.append(i)
            linked = remaining.intersection(np.flatnonzero(adjacent[i]))
            remaining.difference_update(linked)
            frontier.extend(linked)
        members.sort(key=lambda i: (heights[i], tracks[i]["object_id"]))
        gaps = np.diff(heights[members])
        diameter = float(distance[np.ix_(members, members)].max())
        # Keep duplicates, floating layers and chains of adjacent stacks visible as
        # measured. Only count a stack when adjacent centers are about one side apart.
        contiguous = bool(diameter <= radius and np.all(np.abs(gaps - side_mm) < .5 * side_mm))
        towers.append(dict(levels=[tracks[i]["color"] for i in members],
                           track_ids=[tracks[i]["object_id"] for i in members],
                           center_xyz_mm=xyz[members].mean(axis=0).tolist(),
                           center_gaps_mm=gaps.tolist(), planar_diameter_mm=diameter,
                           contiguous=contiguous))
    return sorted(towers, key=lambda s: (s["center_xyz_mm"][0], s["center_xyz_mm"][2]))


def matches_stack_task(stacks, layout):
    """Compare the observed columns against the task after geometric grouping."""
    return len(stacks) == len(layout["sites"]) and all(
        s["contiguous"] and s["levels"] == layout["layers_bottom_to_top"] for s in stacks)


def assess_snapshot(layout, snapshot):
    """Assess only this exposure cohort. An unobserved lower layer supplies no support evidence."""
    sites = layout["sites"]
    rules = ColumnRules(layout)
    normal = rules.normal
    surfaces = [(site["id"],1000*np.asarray(site["surface_center_xyz"])) for site in sites]
    timestamp = snapshot.get("observed_at_s")
    context = snapshot.get("world_context") or {}
    status = "in_progress"
    if (context.get("frame_id") != layout["frame"] or context.get("units") != "m"
            or not context.get("transform_available") or context.get("calibration_id") != layout["calibration_id"]):
        status = "frame_mismatch"
    elif snapshot.get("scene_fresh") is not True or timestamp is None or not math.isfinite(timestamp):
        status = "no_fresh_scene"

    counts = Counter(dict.fromkeys(COLORS, 0))
    fresh_tracks = []
    slots = {site["id"]: [[], [], []] for site in sites}
    if status == "in_progress":
        for track in snapshot["tracks"]:
            if not math.isclose(track["last_seen"], timestamp, abs_tol=1e-6, rel_tol=0):
                continue
            color = track["color"]
            if color not in COLORS:
                continue
            position = np.array(track["world_position"])
            if position.shape != (3,) or not np.isfinite(position).all():
                raise ValueError("Invalid fused world position")
            counts[color] += 1
            point = 1000*position
            fresh_tracks.append(dict(object_id=track["object_id"], color=color, xyz_mm=point.tolist()))
            for site_id,surface in surfaces:
                delta = point-surface
                level = round(float(delta@normal)/rules.side-.5)
                if level in range(3) and rules.candidate(delta,level,site_id):
                    slots[site_id][level].append((color,point))
                    break

    reports = []
    for site_id, layers in slots.items():
        levels = [items[0][0] if len(items) == 1 else "ambiguous" if items else "unobserved"
                  for items in layers]
        matched = levels == list(COLORS) and rules.chain([items[0][1] for items in layers])
        reports.append(dict(id=site_id, levels=levels, matched=matched))
    distinct = len({t["object_id"] for t in fresh_tracks}) == cube_count(layout)
    complete = distinct and all(counts[c] == len(sites) for c in COLORS) and all(s["matched"] for s in reports)
    stacks = observed_stacks(fresh_tracks, normal, rules.side)
    return dict(counts=dict(counts), tracks=fresh_tracks, sites=reports, complete=complete,
                observed_stacks=stacks, order_complete=distinct and matches_stack_task(stacks, layout),
                status="all_layers_observed" if complete else status)


def format_status(report):
    counts = " ".join(f"{SHORT[c]}={n}" for c, n in report["counts"].items())
    towers = []
    for site in report["sites"]:
        levels = "/".join(SHORT[c] for c in site["levels"])
        if site["levels"] == list(COLORS) and not site["matched"]:
            levels += "!"
        towers.append(f"{site['id']} {levels}")
    order = "  ".join(">".join(SHORT[c] for c in s["levels"]) + ("" if s["contiguous"] else "?")
                      for s in report["observed_stacks"]) or "-"
    return f"{counts} | observed {order} | goal sites [{report['status']}] " + "  ".join(towers)
