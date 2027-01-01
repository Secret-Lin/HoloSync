"""Stopped releases. A measured layer receipt never authorizes a move."""
from collections import Counter
from copy import deepcopy
import math
from types import SimpleNamespace

from .rgb_stack9 import COLORS, site_count
from .stack9_column import ColumnRules
from .stack9_human_review import _accounted_elsewhere, _column, _mm
from .stack9_pick_plan import FingerClearance
from .stack9_reviewed_layout import registered_layout, reviewed_layout


def _covered_green(layout, inventory, move, prior, red, rules, surface, target, rows, tol):
    """Bind the already verified red to this release, not to a new raw red pose."""
    from .stack9_covered_base import witnessed_pair
    site = move["site"]
    # Re-validate the original registration and the support as it was
    # measured before departure. A predicted landing is never a base.
    view = reviewed_layout(layout, inventory["layer_reviews"])
    base = _mm(prior["xyz_mm"])
    stamp = prior["observed_at_s"]
    support, = move["support_centers_ots_m"]
    support = _mm(support, 1000.)
    if (view != layout or prior.get("source") not in ("camera", "operator_and_camera")
            or prior.get("entry_authorized") is not False or prior["centers_mm"] != [base.tolist()]
            or not 0 <= stamp == prior["verified_at_s"] < rows[0]["observed_at_s"]
            or any(not rules.candidate(p-surface, 0, site) or math.dist(p, base) > tol
                   or not rules.aligned(p, target) for p in (base, support, _mm(red["xyz_mm"])))
            or not witnessed_pair(rules, site, surface, base, target, rows, tol, need_red=False)):
        return None
    # If the red is fully occluded, a new red outside this column cannot
    # be explained by the operator's answer about this site.
    remote = [t for t in inventory["tracks"] if t is not red]
    for row in rows:
        if not any(t["color"] == "red" and rules.lateral(_mm(t["xyz_mm"])-surface) <= rules.side
                   for t in row["tracks"]) and not _accounted_elsewhere([row], remote, "red", tol):
            return None
    return dict(historical_support_mm=base.tolist(), historical_support_observed_at_s=stamp,
                support_slot=red["object_id"])


def _observe(scene, geometry, inventory, move, after, now):
    rows = list(scene.recent)
    stamps = [row["observed_at_s"] for row in rows]
    if (len(rows) != 7 or not all(map(math.isfinite, [now, scene.max_age_s, *stamps]))
            or not stamps[-1] <= now <= stamps[0]+scene.max_age_s
            or any(x >= y for x,y in zip(stamps, stamps[1:]))
            or (after is not None and not stamps[0] > after)):
        return None
    layout = scene.layout
    site, layer, color = move["site"], move["layer"], move["color"]
    if (type(layer) is not int or not 1 <= layer <= len(COLORS) or color != COLORS[layer-1]
            or tuple(layout["layers_bottom_to_top"]) != COLORS
            or site in inventory.get("completed_stacks", {})
            or Counter(t["color"] for t in inventory["tracks"]) != Counter(dict.fromkeys(COLORS,site_count(layout)))
            or any(row.get(k, layout[v]) != layout[v] for row in [inventory, *rows]
                   for k,v in (("frame_id","frame"),("calibration_id","calibration_id")))):
        return None
    rules = ColumnRules(layout)
    tol = scene.tolerance_mm
    clearance = FingerClearance(geometry, rules.side, rules.normal)
    surface, = [_mm(s["surface_center_xyz"],1000.) for s in layout["sites"] if s["id"] == site]
    original, = [_mm(s["surface_center_xyz"],1000.) for s in registered_layout(layout)["sites"]
                 if s["id"] == site]
    from .stack9_nominal import placement_reference, extra_clearance_mm, validate_nominal_move
    extra = extra_clearance_mm(move)
    source = _mm(move["source_center_ots_m"],1000.)
    target = _mm(placement_reference(move),1000.)
    if (not rules.candidate(target-surface,layer-1) or not rules.inside_registered(site,target,layer-1)
            or sum(t["color"] == color and math.dist(source,t["xyz_mm"]) <= tol
                   for t in inventory["tracks"]) != 1):
        return None
    nominal_red = "nominal_stack" in move and layer==1
    before = inventory
    if nominal_red:
        predicted = 1000*validate_nominal_move(layout,move)
        # Only the one accounted pick is allowed to leave the original map.
        # It can itself be in the release corridor on a short transfer.
        locked = [t for t in inventory["tracks"] if rules.lateral(_mm(t["xyz_mm"])-source)<=rules.side/2]
        if (len(locked)!=1 or locked[0]["color"]!="red" or locked[0].get("visible") is False
                or locked[0].get("evidence")=="held_obstacle"):
            return None
        before = dict(inventory,tracks=[t for t in inventory["tracks"] if t is not locked[0]])
    old = _column(before, surface, target, rules, clearance, live=False, extra=extra)
    if old is None or set(old) != set(range(layer-1)):
        return None
    support = [_mm(old[i]["xyz_mm"]) for i in range(layer-1)]
    if not rules.chain([*support,target]):
        return None
    prior = inventory.get("layer_reviews",{}).get(site)
    if prior and layer > 1:
        # A later human answer cannot walk the bottom of a tower across the table.
        support[0] = _mm(prior["centers_mm"][0])
    covered = {}
    if layer == 2 and prior and prior.get("layer") == 1:
        # Ask the same named question whether the red is visible, biased
        # under the new green, or occluded on either side of DONE.
        if "nominal_stack" in move:
            validate_nominal_move(layout, move)
        covered = _covered_green(layout, inventory, move, prior, old[0], rules,
                                 surface, target, rows, tol)
        if not covered:
            return None
    required = {1} if covered else set(range(layer))
    history = []
    overlaps = 0
    for row in rows:
        if row.get("status") in ("frame_mismatch","no_fresh_scene"):
            return None
        column, handles = {}, set()
        for track in row["tracks"]:
            handle = track["object_id"]
            point = _mm(track["xyz_mm"])
            if (not handle or handle in handles or track.get("visible") is False
                    or track.get("evidence") == "held_obstacle"):
                return None
            handles.add(handle)
            if rules.lateral(point-source) <= rules.side/2:
                # Named review only. The old centre was outside the allowed
                # footprint, but the predicted release lies within half a side
                # of it. Require exactly one live red satisfying BOTH gates.
                if (not nominal_red or track["color"]!="red"
                        or rules.lateral(source-target)<=rules.limit
                        or rules.lateral(_mm(locked[0]["xyz_mm"])-target)<=rules.limit
                        or rules.lateral(source-predicted)>rules.side/2
                        or not rules.within(point-predicted) or rules.lateral(point-target)>rules.limit):
                    return None
                overlaps += 1
            if not clearance.blocks(target,point) and not any(clearance.blocks(x,point) for x in extra):
                continue
            if covered and track["color"] == "red" and rules.lateral(point-surface) <= rules.side:
                # witnessed_pair has already checked uniqueness, colour,
                # height and distance to the same historical anchor.
                continue
            delta = point - original
            index = round(float(delta @ rules.normal)/rules.side-.5)
            # Preserve the absolute bound on every column and also test
            # nominal red releases against their separate payload prediction.
            if (not 0 <= index < layer or index in column or track["color"] != COLORS[index]
                    or rules.lateral(delta) > rules.limit
                    or abs(delta @ rules.normal - (index+.5)*rules.side) > rules.height
                    or (nominal_red and not rules.within(point-predicted))
                    or (layer > 1 and not rules.candidate(point-surface,index))
                    or (index < len(support) and math.dist(point,support[index]) > tol)):
                return None
            column[index] = track
        if set(column) != required:
            return None
        measured = column[layer-1]
        points = (support if covered else []) + [_mm(column[i]["xyz_mm"]) for i in sorted(column)]
        if (not rules.chain(points) or not rules.chain([*support,points[-1]])
                or any(math.dist(a,b)>tol for earlier in history for a,b in zip(points,earlier))):
            return None
        history.append(points)
    if overlaps not in (0,len(rows)):
        return None
    centers = [p.tolist() for p in history[-1]]
    if layer > 1 and prior:
        centers[0] = support[0].tolist()
    item = dict(site=site, color=color, layer=layer, centers_mm=centers,
                site_planar_mm=rules.lateral(history[-1][-1]-original), xyz_mm=centers[-1],
                first_exposure_s=stamps[0],observed_at_s=stamps[-1],**covered)
    proof = dict(predicted_mm=predicted.tolist(), profile=move["nominal_stack"]["profile"]) if nominal_red else {}
    if overlaps:
        proof.update(source_overlap=True,exclusive_target_frames=overlaps)
    return (dict(scope="measured_layer",items=[item],epoch=scene.review_epoch,
                 continuity_epoch=scene.continuity_epoch,source_mm=source.tolist(),
                 target_mm=target.tolist(),source_clear_frames=len(rows)-overlaps,**proof), measured)


def nominal_red_receipt(layout, geometry, inventory, move, check, *, after):
    """Recheck the same seven Home observations against the pre-pick inventory.

    No later camera samples, human responses or predicted positions are used
    as measurements. A source overlapping the measured red needs named DONE.
    """
    try:
        e = check["evidence"]
        if (check["valid"] is not True or "nominal_stack" not in move or move["layer"]!=1
                or not math.isfinite(after) or e["stable_cohorts"]!=7 or e["required_cohorts"]!=7
                or (e["scope"],e["site"],e["layer"],e["source_id"],e["source_color"]) !=
                   ("placement",move["site"],1,move["object_id"],"red")):
            return None
        scene = SimpleNamespace(layout=layout,recent=e["window_observations"],
                                tolerance_mm=1000*min(layout["observation_tolerance_m"].values()),
                                max_age_s=e["max_age_ms"]*.001,review_epoch=None,continuity_epoch=None)
        result = _observe(scene,geometry,inventory,move,after,e["checked_at_s"])
        if result is None:
            return None
        question, measured = result
        item, = question["items"]
        if (question["source_clear_frames"]!=7 or e["last_exposure_s"]!=item["observed_at_s"]
                or e["measured_roles"] != [measured]):
            return None
        receipt = dict(item,scope="measured_layer",source="camera",source_clear_frames=7,
                       profile=question["profile"],predicted_mm=question["predicted_mm"],
                       target_mm=question["target_mm"],source_mm=question["source_mm"],
                       after_transfer_s=after,verified_at_s=item["observed_at_s"],
                       motion_authorized=False,entry_authorized=False)
        reviewed_layout(layout,{**inventory.get("layer_reviews",{}),move["site"]:receipt})
        return receipt
    except (KeyError, ValueError, IndexError, TypeError, AttributeError, ArithmeticError):
        return None


def layer_question(scene, geometry, inventory, move, *, after, now):
    try:
        result = _observe(scene,geometry,inventory,move,after,now)
        return result[0] if result else None
    except (KeyError, ValueError, IndexError, TypeError, AttributeError, ArithmeticError):
        return None


def answer_layer(scene, geometry, inventory, move, question, *, cutoff, now):
    """Bind both sides of the operator input to the same physical task and stream."""
    try:
        fresh, measured = _observe(scene,geometry,inventory,move,cutoff,now)
        before, = question["items"]
        item, = fresh["items"]
        if (not before["observed_at_s"] < cutoff or
                any(fresh[k] != question[k] for k in fresh if k != "items") or
                any(item.get(k) != before.get(k) for k in ("site","layer","color","support_slot",
                        "historical_support_mm","historical_support_observed_at_s")) or
                len(before["centers_mm"]) != item["layer"] or
                any(math.dist(_mm(a),_mm(b)) > scene.tolerance_mm
                    for a,b in zip(item["centers_mm"],before["centers_mm"]))):
            return None
        receipt = dict(item,scope=fresh["scope"],source="operator_and_camera",
                       source_mm=fresh["source_mm"],target_mm=fresh["target_mm"],
                       source_clear_frames=fresh["source_clear_frames"],done_at_s=cutoff,
                       verified_at_s=item["observed_at_s"],motion_authorized=False,entry_authorized=False)
        for key in ("predicted_mm","profile","source_overlap","exclusive_target_frames"):
            if key in fresh:
                receipt[key] = fresh[key]
        receipts = dict(inventory.get("layer_reviews",{}))
        receipts[item["site"]] = receipt
        view = reviewed_layout(scene.layout, receipts)
        return deepcopy(measured), receipt, view
    except (KeyError, ValueError, IndexError, TypeError, AttributeError, ArithmeticError):
        return None
