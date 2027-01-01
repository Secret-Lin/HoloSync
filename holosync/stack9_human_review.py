"""Evidence for a named, stopped Stack9 visual review. No actuation or grants.

The operator can attest to one lower layer's identity. A saved position is
only a consistency constraint; it cannot become a new sensor observation.
"""
from collections import Counter
import math

import numpy as np

from .rgb_stack9 import COLORS, site_count
from .stack9_column import ColumnRules
from .stack9_pick_plan import FingerClearance


def review_conflict(layout, inventory, rows):
    """Positive contradictions invalidate a reviewed layer. Absence alone does not."""
    if not inventory.get("human_reviews"):
        return None
    from .stack9_completion import reviewed_columns
    checked = reviewed_columns(layout,inventory,rows)
    rules = ColumnRules(layout)
    tol = min(rules.planar, rules.height)
    for site, receipt in inventory["human_reviews"].items():
        if site in checked:
            continue
        item, = receipt["items"]
        origin = next(s["surface_center_xyz"] for s in layout["sites"] if s["id"] == site)
        color, level = item["missing_color"], item["missing_layer"]-1
        surface = _mm(origin,1000.)
        for row in rows:
            matches = [t for t in row["tracks"] if rules.candidate(_mm(t["xyz_mm"])-surface,level,site)]
            if (len(matches)>1 or (matches and (matches[0]["color"] != color or
                    math.dist(item["historical_xyz_mm"],matches[0]["xyz_mm"]) > tol))
                    or (not matches and sum(t["color"]==color for t in row["tracks"]) >= site_count(layout))):
                return f"Observation contradicts reviewed {site} L{level+1} {color}"
    return None


def _mm(point, scale=1.):
    p = np.asarray(point, dtype=float) * scale
    if p.shape != (3,) or not np.isfinite(p).all():
        raise ValueError("Invalid cube coordinates")
    return p


def _column(row, surface, target, rules, clearance, *, live, site=None, extra=()):
    """Associate each *actual* observation in the protected column once."""
    if row.get("status") in ("frame_mismatch", "no_fresh_scene"):
        return None
    column, handles = {}, set()
    for track in row["tracks"]:
        if live and (track.get("visible") is False or track.get("evidence") == "held_obstacle"):
            return None
        handle = track["object_id"]
        if not handle or handle in handles:
            return None
        handles.add(handle)
        point = _mm(track["xyz_mm"])
        delta = point - surface
        level = round(float(delta @ rules.normal) / rules.side - .5)
        if 0 <= level < len(COLORS) and rules.candidate(delta, level, site):
            if level in column or track["color"] != COLORS[level]:
                return None
            column[level] = track
        elif clearance.blocks(target, point) or any(clearance.blocks(p,point) for p in extra):
            return None
    return column


def _accounted_elsewhere(samples, known, color, tol):
    """A displaced support must not be mistaken for an occlusion elsewhere."""
    slots = [t["xyz_mm"] for t in known if t["color"] == color]
    for sample in samples:
        seen = set()
        for t in sample["tracks"]:
            if t["color"] != color:
                continue
            matches = [i for i,xyz in enumerate(slots) if math.dist(xyz, t["xyz_mm"]) <= tol]
            if len(matches) != 1 or matches[0] in seen:
                return False
            seen.add(matches[0])
    return True


def assess_support(layout, geometry, inventory, site, rows, *, now, after=None, max_age_s=.75):
    """A question for one red/green stack, never an inferred sensor measurement.

    Only a previously measured red and a continuously observed green are
    eligible. A positive at another location cannot be discarded as occlusion.
    """
    try:
        return _support_item(layout,geometry,inventory,site,list(rows),now,after,max_age_s)
    except (KeyError, ValueError, TypeError, OverflowError, AttributeError):
        return None


def _support_item(layout, geometry, inventory, site, rows, now, after, max_age_s):
    stamps = [r["observed_at_s"] for r in rows]
    if (len(rows)!=7 or not all(map(math.isfinite,[now,max_age_s,*stamps]))
            or not stamps[-1] <= now <= stamps[0] + max_age_s
            or any(x>=y for x,y in zip(stamps,stamps[1:]))
            or (after is not None and not after < stamps[0])):
        return None
    if any(r.get(key,layout[k]) != layout[k] for r in [inventory,*rows]
           for key,k in (("frame_id","frame"),("calibration_id","calibration_id"))):
        return None
    if tuple(layout["layers_bottom_to_top"]) != COLORS or inventory.get("held_conflicts"):
        return None
    site_info, = [s for s in layout["sites"] if s["id"]==site]
    rules = ColumnRules(layout)
    tol = min(rules.planar,rules.height)
    surface = _mm(site_info["surface_center_xyz"],1000)
    clearance = FingerClearance(geometry,rules.side,rules.normal)
    known = inventory["tracks"]
    count = site_count(layout)
    if Counter(t["color"] for t in known) != Counter({c:count for c in COLORS}):
        return None
    old = _column(inventory,surface,surface,rules,clearance,live=False,site=site)
    if old is None or set(old)!={0,1}:
        return None
    proof = old[0].get("verified_red")
    if not proof:
        return None
    red = _mm(proof["xyz_mm"])
    green = _mm(old[1]["xyz_mm"])
    measured_at = proof["observed_at_s"]
    if (not math.isfinite(measured_at) or not measured_at < stamps[0]
            or not rules.candidate(red-surface,0,site) or not rules.aligned(red,green)
            or math.dist(old[0]["xyz_mm"],red)>tol):
        return None
    if not _accounted_elsewhere(rows,known,"red",tol):
        return None
    seen, hits = [], 0
    for row in rows:
        if any(c not in COLORS or n>count for c,n in Counter(t["color"] for t in row["tracks"]).items()):
            return None
        column = _column(row,surface,green,rules,clearance,live=True,site=site)
        if not column or 1 not in column or 2 in column:
            return None
        top = _mm(column[1]["xyz_mm"])
        if (math.dist(top,green)>tol or any(math.dist(top,p)>tol for p in seen)
                or not rules.aligned(red,top)):
            return None
        if 0 in column:
            actual = _mm(column[0]["xyz_mm"])
            if math.dist(actual,red)>tol or not rules.aligned(actual,top):
                return None
            hits += 1
        seen.append(top)
    if hits==7:
        return None  # ordinary measured pair
    return dict(site=site,missing_layer=1,missing_color="red",historical_xyz_mm=red.tolist(),
                historical_observed_at_s=measured_at,green_xyz_mm=np.median(seen,axis=0).tolist(),
                first_exposure_s=stamps[0],observed_at_s=stamps[-1],
                observed_counts=dict(red=hits,green=7,blue=0),motion_authorized=False)


def support_receipt(request, item, cutoff, tolerance):
    """Tie the operator response to both sides of the prompt's exposure fence."""
    if not item or request.get("scope")!="support" or len(request.get("items",()))!=1:
        return None
    prior, = request["items"]
    if (not prior["observed_at_s"] < cutoff < item["first_exposure_s"]
            or any(item[k]!=prior[k] for k in ("site","missing_layer","missing_color",
                                               "historical_xyz_mm","historical_observed_at_s"))
            or math.dist(item["green_xyz_mm"],prior["green_xyz_mm"])>tolerance):
        return None
    return dict(source="operator_and_camera",scope="support",prompt=prior,items=[item],
                done_at_s=cutoff,motion_authorized=False,entry_authorized=False)


def assess_hidden_layer(layout, geometry, inventory, move, rows, *, now, after=None,
                        max_age_s=.75, site=None):
    """Return a review candidate, never a replacement measurement or motion grant.

    Use a pending blue placement or, with move=None, a previously completed
    site. The same site/layer/colour must qualify again on fresh exposures
    after DONE. A fully measured column uses the ordinary camera verifier.
    """
    try:
        return _assess(layout, geometry, inventory, move, list(rows), now, after, max_age_s, site)
    except (KeyError, ValueError, TypeError, OverflowError, AttributeError):
        # Invalid evidence cannot be repaired by human testimony.
        return None


def _assess(layout, geometry, inventory, move, rows, now, after, max_age_s, site):
    stamps = [r["observed_at_s"] for r in rows]
    if (len(rows) != 7 or not all(map(math.isfinite, [now, max_age_s, *stamps]))
            or not 0 < max_age_s or not 0 <= now-stamps[0] <= max_age_s
            or stamps[-1] > now or any(x >= y for x,y in zip(stamps, stamps[1:]))
            or (after is not None and not (math.isfinite(after) and stamps[0] > after))):
        return None
    if any(r.get(key, layout[value]) != layout[value] for r in [inventory, *rows]
           for key, value in (("frame_id", "frame"), ("calibration_id", "calibration_id"))):
        return None
    if move is not None:
        if (move["layer"] != 3 or move["color"] != "blue"
                or (site is not None and site != move["site"])):
            return None
        site = move["site"]
    sites = [s for s in layout["sites"] if s["id"] == site]
    if len(sites) != 1 or tuple(layout["layers_bottom_to_top"]) != COLORS:
        return None
    surface = _mm(sites[0]["surface_center_xyz"], 1000.)
    rules = ColumnRules(layout)
    tol = min(rules.planar, rules.height)
    clearance = FingerClearance(geometry, rules.side, rules.normal)
    known = inventory["tracks"]
    per_color = site_count(layout)
    if Counter(t["color"] for t in known) != Counter({c:per_color for c in COLORS}):
        return None
    from .stack9_nominal import placement_reference, extra_clearance_mm
    extra = extra_clearance_mm(move)
    target = surface if move is None else _mm(placement_reference(move), 1000.)
    source = None
    old = _column(inventory, surface, target, rules, clearance, live=False, site=site, extra=extra)
    if old is None or set(old) != ({0,1,2} if move is None else {0,1}):
        return None
    reference = [_mm(old[k]["xyz_mm"]) for k in range(len(old))]
    if move is not None:
        source = _mm(move["source_center_ots_m"], 1000.)
        if sum(t["color"] == "blue" and math.dist(source,t["xyz_mm"]) <= tol for t in known) != 1:
            return None
        if not rules.candidate(target-surface, 2, site):
            return None
        supports = move.get("support_centers_ots_m")
        if supports is not None and (len(supports) != 2 or any(
                math.dist(ref,_mm(x,1000.)) > tol for ref,x in zip(reference,supports))):
            return None
        reference.append(target)
    if not rules.chain(reference):
        return None

    observed = [[] for _ in COLORS]
    for row in rows:
        counts = Counter(t["color"] for t in row["tracks"])
        if any(c not in COLORS or n > per_color for c,n in counts.items()):
            return None
        column = _column(row, surface, target, rules, clearance, live=True, site=site, extra=extra)
        if column is None or 2 not in column or len(column) < 2:
            return None
        if source is not None and any(rules.within(_mm(t["xyz_mm"]) - source) for t in row["tracks"]):
            return None
        # Compare in-place; never append an inferred support to the row.
        points = list(reference)
        for k,t in column.items():
            point = _mm(t["xyz_mm"])
            if (math.dist(point,reference[k]) > tol
                    or any(math.dist(point,x) > tol for x in observed[k])):
                return None
            observed[k].append(point)
            points[k] = point
        if not rules.chain(points):
            return None

    missing = [i for i, hits in enumerate(observed) if len(hits) < len(rows)]
    if len(missing) != 1:
        return None
    k, = missing
    color = COLORS[k]
    if not _accounted_elsewhere(rows, known, color, tol):
        return None
    measured_at = old[k].get("measured_at_s", inventory["observed_at_s"])
    if not (math.isfinite(measured_at) and measured_at < stamps[0]):
        return None
    return dict(site=site, missing_layer=k+1, missing_color=color,
                historical_xyz_mm=reference[k].tolist(), historical_observed_at_s=measured_at,
                measured_top=dict(object_id=column[2]["object_id"], color="blue",
                                  xyz_mm=observed[2][-1].tolist()),
                first_exposure_s=stamps[0], observed_at_s=stamps[-1],
                observed_counts={c:len(hits) for c,hits in zip(COLORS,observed)},
                motion_authorized=False)
