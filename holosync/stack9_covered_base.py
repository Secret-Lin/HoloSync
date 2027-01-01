"""Stopped, named review of a red base with a continuously witnessed green.

The camera receipt is a task anchor, never a fresh observation. The same
physical assignment is checked again for each window. All raw red readings
still belong to the obstacle model.
"""
from copy import deepcopy
import math

import numpy as np

from .stack9_column import ColumnRules
from .stack9_incremental import Inconclusive


def _inside(rules, point, anchor):
    return (math.dist(point, anchor) <= rules.side/2
            and abs(np.subtract(point, anchor) @ rules.normal) <= rules.height)


def _red_receipt(inventory, site):
    """A green review keeps the original red receipt, never the green XYZ as the base."""
    receipt = inventory.get("layer_reviews", {}).get(site)
    if receipt and receipt.get("layer")==2:
        original = receipt.get("red_receipt") or {}
        if (not original or receipt.get("site") != site or receipt.get("color")!="green"
                or receipt.get("historical_support_mm") != original.get("xyz_mm")
                or receipt.get("historical_support_observed_at_s") != original.get("observed_at_s")):
            return None
        return original
    return receipt


def _pair(layout, inventory, site, rules):
    receipt = _red_receipt(inventory, site)
    if (not receipt or site not in rules.reviewed or receipt.get("site") != site
            or receipt.get("layer") != 1 or receipt.get("color") != "red"
            or receipt.get("source") != "camera"):
        return None
    origin = next(np.asarray(s["surface_center_xyz"])*1000 for s in layout["sites"] if s["id"] == site)
    base = receipt["xyz_mm"]
    if not rules.candidate(np.subtract(base, origin), 0, site):
        return None
    local = [t for t in inventory["tracks"] if rules.lateral(np.subtract(t["xyz_mm"], origin)) <= rules.side]
    red = [t for t in local if t["color"] == "red" and _inside(rules, t["xyz_mm"], base)]
    green = [t for t in local if t["color"] == "green"
             and rules.candidate(np.subtract(t["xyz_mm"], origin), 1, site)
             and rules.aligned(base, t["xyz_mm"])]
    if len(red) != 1 or len(green) != 1 or len(local) != 2:
        return None
    return receipt, origin, red[0], green[0]


def witnessed_pair(rules, site, origin, base, upper, rows, tol, *, need_red):
    """Check one stack against its receipt, never substituting a red measurement.

    The same seven-frame test applies to a pending green release and to a
    later named check. Every real red remains in the raw obstacle map.
    """
    stamps = [row["observed_at_s"] for row in rows]
    if (len(stamps) != 7 or not all(map(math.isfinite,stamps))
            or any(a >= b for a,b in zip(stamps,stamps[1:]))):
        return False
    for row in rows:
        local = [t for t in row["tracks"] if rules.lateral(np.subtract(t["xyz_mm"],origin)) <= rules.side]
        red = [t for t in local if t["color"] == "red" and _inside(rules,t["xyz_mm"],base)]
        green = [t for t in local if t["color"] == "green" and math.dist(upper,t["xyz_mm"]) <= tol
                 and rules.aligned(base,t["xyz_mm"])
                 and rules.candidate(np.subtract(t["xyz_mm"],origin),1,site)]
        if (len(green) != 1 or len(red) > 1 or (need_red and not red) or len(local) != len(red)+1
                or any(t.get("visible") is False or t.get("evidence")=="held_obstacle" for t in local)):
            return False
    return True


def offer(layout, inventory, site, rows):
    """Ask about a unique pre-existing pair, not a new placement or an entire scene."""
    rules = ColumnRules(layout)
    pair = _pair(layout, inventory, site, rules)
    if not pair or site in inventory.get("base_reviews", {}):
        return None
    receipt, origin, red, green = pair
    base, upper = receipt["xyz_mm"], green["xyz_mm"]
    if not witnessed_pair(rules, site, origin, base, upper, rows,
                    1000*min(layout["observation_tolerance_m"].values()), need_red=False):
        return None
    item = dict(site=site, color="red", layer=1, xyz_mm=list(base), upper_mm=list(upper),
                slot=red["object_id"], green_slot=green["object_id"],
                historical_observed_at_s=receipt["observed_at_s"], observed_at_s=rows[-1]["observed_at_s"])
    return dict(scope="covered_base", site=site, items=[item],
                motion_authorized=False, entry_authorized=False)


def conflict_offer(layout, inventory, holds, rows, *, target=None):
    """No general-purpose waiver. Bind the stopped conflict to exactly one remote base."""
    if not inventory or not holds or any(h.get("region")!="unbound" or h.get("color")!="red" for h in holds):
        return None
    rules = ColumnRules(layout)
    requests = []
    for site in rules.reviewed:
        if site == target:
            continue
        receipt = _red_receipt(inventory,site)
        if receipt and all(_inside(rules,h["xyz_mm"],receipt["xyz_mm"]) for h in holds):
            question = offer(layout,inventory,site,rows)
            if question:
                requests.append(question)
    return requests[0] if len(requests)==1 else None


def _approved(request, report, cutoff):
    from .stack9_shared import require_named_report, ColorSortError
    try:
        require_named_report(request,report,cutoff)
    except ColorSortError:
        return False
    return (request["scope"]=="covered_base" and report["question"]["sites"]==[request["site"]]
            and request["items"][0]["observed_at_s"] < cutoff
            and all(request.get(k) is False for k in ("motion_authorized","entry_authorized")))


def apply_answer(layout, inventory, request, report, cutoff):
    """Record a shared-backend answer. It never supplies a source or support pose."""
    if not _approved(request,report,cutoff):
        raise Inconclusive("Missing or stale named red/green confirmation")
    site = request["site"]
    pair = _pair(layout,inventory,site,ColumnRules(layout))
    if not pair or site in inventory.get("base_reviews",{}):
        raise Inconclusive("Reviewed pair changed since the question")
    receipt, _, red, green = pair
    item, = request["items"]
    if (item["site"] != site or item["slot"] != red["object_id"] or item["green_slot"] != green["object_id"]
            or item["upper_mm"] != green["xyz_mm"] or item["xyz_mm"] != receipt["xyz_mm"]
            or item["historical_observed_at_s"] != receipt["observed_at_s"]):
        raise Inconclusive("Named answer does not match the measured stack")
    result = deepcopy(inventory)
    proof = dict(slot=item["slot"],xyz_mm=list(item["xyz_mm"]),upper_mm=list(item["upper_mm"]),
                 observed_at_s=receipt["observed_at_s"],report=deepcopy(report))
    result.setdefault("base_reviews",{})[site] = proof
    # Original positives remain in the camera log and outstanding holds.
    # Never label a historical position as a current camera measurement.
    index = inventory["tracks"].index(red)
    result["tracks"][index] = dict(object_id=item["slot"],color="red",visible=False,evidence="held_obstacle",
                                   measured_at_s=receipt["observed_at_s"],xyz_mm=list(item["xyz_mm"]),
                                   verified_red=dict(xyz_mm=list(item["xyz_mm"]),observed_at_s=receipt["observed_at_s"]))
    result["observations_per_position"][index] = 0
    result.get("resume_observations",{}).pop(site,None)
    return result


def reviewed_anchors(layout, inventory, rows, rules):
    """Validate the report, original camera receipt and new red/green evidence together."""
    anchors = {}
    for site,proof in inventory.get("base_reviews",{}).items():
        report = proof["report"]
        request = report["question"]["covered_base"]
        item, = request["items"]
        pair = _pair(layout, inventory, site, rules)
        if (not pair or request["site"] != site or not _approved(request, report, report["done_at_s"])
                or len(rows)!=7 or rows[0]["observed_at_s"] <= report["done_at_s"]):
            raise Inconclusive(f"{site} named base needs a new stopped review")
        receipt, origin, red, green = pair
        base = proof["xyz_mm"]
        tol = 1000*min(layout["observation_tolerance_m"].values())
        if (not (item["slot"] == proof["slot"] == red["object_id"]
                 and base == receipt["xyz_mm"] == item["xyz_mm"] == red["xyz_mm"]
                 and proof["observed_at_s"] == receipt["observed_at_s"] == item["historical_observed_at_s"]
                 and proof["upper_mm"] == item["upper_mm"] and green["object_id"] == item["green_slot"])
                or not witnessed_pair(rules,site,origin,base,proof["upper_mm"],rows,tol,need_red=True)):
            raise Inconclusive(f"{site} red/green changed or incomplete after review")
        anchors[site] = np.asarray(base)
    return anchors
