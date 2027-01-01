"""Detect changes between two stopped Stack9 observations. No motion authority.

An inventory slot accounts for an occupied position. Camera handles can
change every exposure and do not establish which physical cube moved.
"""
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
import math

import numpy as np

from .rgb_stack9 import COLORS
from .stack9_column import ColumnRules
from .stack9_completion import valid_receipts
from .stack9_incremental import Inconclusive, reconcile


@dataclass(frozen=True)
class Disturbance:
    inventory: dict
    events: list
    affected_sites: tuple


def _columns(layout, inventory, rules):
    """Use the planner's ordered prefix, including unchanged human receipts."""
    complete = valid_receipts(layout, inventory)
    columns = {}
    for spec in layout["sites"]:
        site = spec["id"]
        if site in complete:
            columns[site] = [complete[site]["slot_ids"][color] for color in COLORS]
            continue
        if inventory.get("resume_observations"):
            from .stack9_resume_scene import deferred_pair
            pair = deferred_pair(layout, inventory, site, rules)
            if pair:
                columns[site] = pair
                continue
        surface = np.asarray(spec["surface_center_xyz"]) * 1000
        slots, positions = [], []
        for level, color in enumerate(COLORS):
            matches = [t for t in inventory["tracks"]
                       if rules.candidate(np.asarray(t["xyz_mm"]) - surface, level, site)]
            if len(matches) != 1 or matches[0]["color"] != color:
                break
            positions.append(matches[0]["xyz_mm"])
            if not rules.chain(positions):
                break
            slots.append(matches[0]["object_id"])
        columns[site] = slots
    return columns


def _table(layout, rules, point):
    if layout.get("layout_kind") == "surveyed_panels":
        from .stack9_station_profile import survey_for
        sample = survey_for(layout).project(point)
        if sample["edge_distance_mm"] < 0:
            return False
        height = sample["height_above_mm"]
    else:
        origin = np.asarray(layout["sites"][0]["surface_center_xyz"]) * 1000
        height = (np.asarray(point) - origin) @ rules.normal
    return abs(height - rules.side / 2) <= rules.height


def _witnesses(rows, change, merged):
    """Check the moved colour only. An anchored hidden lower layer can stay hidden."""
    color, slot = change["color"], change["slot"]
    tol = merged["tolerance_mm"]
    for t, count in zip(merged["tracks"], merged["observations_per_position"], strict=True):
        if t["color"] != color:
            continue
        if t["object_id"] == slot:
            if count != len(rows) or not t["visible"] or t["evidence"] != "measured":
                raise Inconclusive(f"Missing measured {color} destination")
        elif count < 4 and t["object_id"] not in merged["covered_slots"]:
            raise Inconclusive(f"Ambiguous {color} relocation. Recheck the other {color} positions.")
    points = []
    for row in rows:
        seen = [t for t in row["tracks"] if t["color"] == color]
        new = [t for t in seen if math.dist(t["xyz_mm"], change["after_mm"]) <= tol]
        if (len(new) != 1 or any(t.get("visible") is False or t.get("evidence") == "held_obstacle"
                                 for t in seen)
                or any(math.dist(t["xyz_mm"], change["before_mm"]) <= tol for t in seen)):
            raise Inconclusive(f"Cannot verify old and new {color} positions")
        points.append(new[0]["xyz_mm"])
    return points


def _loose_blues(layout, previous, rows, merged):
    """A stopped, named three-blue exchange. Old and new sets are unordered."""
    rules = ColumnRules(layout)
    before = _columns(layout,previous,rules)
    current = _columns(layout,merged,rules)
    if (current != before or {k:len(v) for k,v in before.items()} !=
            {"S1":2,"S2":2,"S3":2,"S4":3}):
        raise Inconclusive("Keep S4 complete and the other three red-green stacks unchanged")
    top = before["S4"][2]
    old = {t["object_id"]: t["xyz_mm"] for t in previous["tracks"]
           if t["color"]=="blue" and t["object_id"]!=top}
    new = {t["object_id"]: t["xyz_mm"] for t in merged["tracks"]
           if t["color"]=="blue" and t["object_id"]!=top}
    changes = merged["relocations"]
    if (len(old)!=3 or len(new)!=3 or old.keys() & new.keys() or len(changes)!=3
            or any(m.get("kind")!="source_set_member" or m["color"]!="blue" for m in changes)
            or {m["slot"] for m in changes}!=new.keys()
            or not all(_table(layout,rules,p) for p in old.values())):
        raise Inconclusive("Expected an independent set of three loose blue locations")
    tol = merged["tolerance_mm"]
    tip, = (t["xyz_mm"] for t in previous["tracks"] if t["object_id"]==top)
    for row in rows:
        blue = [t for t in row["tracks"] if t["color"]=="blue"]
        if len(blue)!=4 or any(t.get("visible") is False or t.get("evidence")=="held_obstacle"
                               for t in blue):
            raise Inconclusive("Require the S4 blue top and all three loose blues in seven frames")
        if any(math.dist(t["xyz_mm"],p)<=tol for p in old.values() for t in row["tracks"]):
            raise Inconclusive("An old loose blue location is occupied")
        # Each frame must explain all four positions once. Old loose sites
        # must be empty. Do not classify slight tracking jitter as relocation.
        found = set()
        for observation in blue:
            point = observation["xyz_mm"]
            matches = [k for k,p in new.items() if math.dist(point,p)<=tol]
            if math.dist(point,tip)<=tol:
                matches.append(top)
            if (len(matches)!=1 or matches[0] in found
                    or any(math.dist(point,p)<=2*tol for p in old.values())):
                raise Inconclusive("Ambiguous old or new blue position")
            if matches[0]!=top and not _table(layout,rules,point):
                raise Inconclusive("All three new blue locations must be on the work surface")
            found.add(matches[0])
    event = dict(kind="source_set_moved",color="blue",count=3,
                 before_set_mm=sorted(list(p) for p in old.values()),
                 after_set_mm=sorted(list(p) for p in new.values()),site=None,layer=None,
                 first_exposure_s=rows[0]["observed_at_s"],observed_at_s=rows[-1]["observed_at_s"],
                 exposure_count=len(rows),motion_authorized=False,entry_authorized=False)
    return Disturbance(merged,[event],())


def analyze(layout, previous, rows, *, after, now, max_age_s=.75, merged=None, expected_move=None,
            loose_set_color=None):
    """Compare after a stopped handoff or verified placement, never during a transfer.

    'merged' may reuse the caller's reconcile() for exactly this window.
    An accepted human placement into a correct new layer is normal progress.
    Only independent evidence of a vacated *old* layer reopens a site.
    """
    rows = list(rows)
    stamps = [r["observed_at_s"] for r in rows]
    if (len(rows) != 7 or not after < stamps[0] <= stamps[-1] <= now <= stamps[0] + max_age_s
            or not all(a < b for a, b in zip(stamps, stamps[1:]))
            or any(r.get("status") in ("frame_mismatch", "no_fresh_scene") for r in rows)):
        raise Inconclusive("Need seven fresh stopped observations")
    if loose_set_color is not None:
        if loose_set_color!="blue" or expected_move is not None:
            raise Inconclusive("Loose-set exchange requires a separate blue-only review")
        checked = reconcile(layout,previous,rows,after=after,now=now,max_age_s=max_age_s,
                            loose_set_color=loose_set_color)
        if merged is not None and merged!=checked:
            raise Inconclusive("Loose-set inventory does not match the stopped review")
        return _loose_blues(layout,previous,rows,checked)
    if merged is None:
        merged = reconcile(layout, previous, rows, after=after, now=now, max_age_s=max_age_s)
    if (merged.get("scope") != "incremental_obstacle_map"
            or merged["first_exposure_s"] != stamps[0] or merged["observed_at_s"] != stamps[-1]):
        raise Inconclusive("Stale disturbance window")
    changes = merged["relocations"]
    if not changes:
        return Disturbance(merged, [], ())
    counts = Counter(change["color"] for change in changes)
    for color, count in counts.items():
        if count > 1:
            # reconcile() can account for these positions as a set. It cannot
            # establish a one-to-one correspondence for the operator's arrows.
            raise Inconclusive(f"Multiple {color} locations changed. Check that colour.")
    rules = ColumnRules(layout)
    before = _columns(layout, previous, rules)
    current = _columns(layout, merged, rules)
    changed = {item["slot"] for item in changes}
    events, affected = [], set()
    for change in changes:
        slot, color = change["slot"], change["color"]
        site = next((s for s, slots in before.items() if slot in slots), None)
        destination = next((s for s, slots in current.items() if slot in slots), None)
        if destination is not None and (site is None or destination == site):
            continue
        points = _witnesses(rows, change, merged)
        # Suppress jitter near a location boundary. A questionable *removal*
        # must be checked, even if the newest point lies just outside a site.
        if min(math.dist(p, change["before_mm"]) for p in points) <= 2 * merged["tolerance_mm"]:
            if site is None:
                continue
            raise Inconclusive(f"Uncertain shift at {site}. Check the {color} layer.")
        if not destination and not all(_table(layout, rules, p) for p in points):
            raise Inconclusive(f"Cannot verify the new {color} position on the work surface")
        layer = from_depth = to_depth = None
        if site is not None:
            layer = before[site].index(slot) + 1
            from_depth, to_depth = len(before[site]), len(current[site])
            if (to_depth >= layer or current[site] != before[site][:to_depth]
                    or any(s not in changed for s in before[site][to_depth:])):
                raise Inconclusive(f"Unresolved stack change at {site}. Verify the remaining layers.")
            affected.add(site)
        elif expected_move and color == expected_move["color"] and math.dist(
                change["before_mm"], np.asarray(expected_move["source_center_ots_m"]) * 1000
                ) <= merged["tolerance_mm"]:
            raise Inconclusive("Expected placement still needs verification")
        events.append(dict(deepcopy(change), kind="stack_disturbed" if site else "source_moved",
                           site=site, layer=layer, from_depth=from_depth, to_depth=to_depth,
                           destination_site=destination, first_exposure_s=stamps[0],
                           observed_at_s=stamps[-1], exposure_count=len(rows),
                           motion_authorized=False, entry_authorized=False))
    if affected:
        merged = deepcopy(merged)
        for site in affected:
            for name in ("completed_stacks", "human_reviews"):
                merged.get(name, {}).pop(site, None)
            if not current[site]:
                # Removal was proved by the relocation witnesses above. Mere
                # occlusion never retires a measured column reference.
                merged.get("layer_reviews", {}).pop(site, None)
    return Disturbance(merged, events, tuple(sorted(affected)))
