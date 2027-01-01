"""Reconcile an interrupted task at a stopped Home. Never issue motion grants."""
from copy import deepcopy
from collections import Counter
import math

import numpy as np

from .rgb_stack9 import COLORS
from .stack9_column import ColumnRules
from .stack9_completion import answer_stacks, stack_question
from .stack9_human_review import assess_support, support_receipt
from .stack9_incremental import (Inconclusive, ReviewState, reconcile, remember_unbound,
                                 retain_review_progress)


def restart_state(checkpoint, home_sample):
    """Retain prior position evidence, never reuse an old support or joint sample."""
    inventory = deepcopy(checkpoint["inventory"])
    if (not home_sample or inventory.get("completed_stacks") or inventory.get("human_reviews")
            or checkpoint["motion_authorized"] is not False or checkpoint["entry_authorized"] is not False):
        raise ValueError("Restart needs a new stopped Home and a sanitized map")
    proof = checkpoint["evidence"]
    for t,n in zip(inventory["tracks"], proof["prior_hits"], strict=True):
        if n == 7 and t["color"]=="red":
            t["verified_red"] = dict(xyz_mm=list(t["xyz_mm"]),observed_at_s=t["measured_at_s"])
        elif t["color"]=="red" and t["object_id"] in proof.get("verified_red",{}):
            evidence = proof["verified_red"][t["object_id"]]
            if (math.isfinite(evidence["observed_at_s"]) and evidence["observed_at_s"]<=t["measured_at_s"]
                    and math.dist(evidence["xyz_mm"],t["xyz_mm"])<=inventory["tolerance_mm"]):
                t["verified_red"] = deepcopy(evidence)
    return ReviewState(inventory,pending=deepcopy(checkpoint.get("pending")),
                       pending_turn=checkpoint.get("pending_turn") is True,
                       holds=deepcopy(checkpoint["holds"]),home_joint_sample=deepcopy(home_sample))


def _describe(scene, geometry, row, after, now):
    """Require a current top and loose pieces. Only covered lower slots may be absent."""
    layout = scene.layout
    rules = ColumnRules(layout)
    items, full, supports, bound = [], [], [], set()
    completed = None
    counts = dict(zip((t["object_id"] for t in row["tracks"]),row["observations_per_position"],strict=True))
    for spec in layout["sites"]:
        site = spec["id"]
        origin = 1000*np.asarray(spec["surface_center_xyz"])
        column = {}
        for t in row["tracks"]:
            d = np.asarray(t["xyz_mm"])-origin
            if rules.lateral(d)>rules.limit:
                continue
            color = t["color"]
            if color in column or t["object_id"] in bound:
                raise Inconclusive("Duplicate slot at "+site)
            column[color] = t
            bound.add(t["object_id"])
        if not column:
            continue
        levels = COLORS[:len(column)]
        if set(column)!=set(levels) or counts[column[levels[-1]]["object_id"]]!=7:
            raise Inconclusive("Check order and visible top at "+site)
        hits = {c:counts[column[c]["object_id"]] for c in levels}
        centers = {c:column[c]["xyz_mm"] for c in levels}
        missing = [c for c in levels if hits[c]<7]
        if len(levels)==3:
            q = stack_question(scene,row,after=after,now=now,site=site)
            if not q:
                raise Inconclusive("Unverified complete column at "+site)
            full.append(q["items"][0])
            completed = dict(q,items=full)
        else:
            if (not all(rules.candidate(np.asarray(centers[c])-origin,i,site) for i,c in enumerate(levels))
                    or not rules.chain(list(centers.values()))):
                raise Inconclusive("Support alignment at "+site)
            if missing:
                item = assess_support(layout,geometry,row,site,scene.recent,after=after,
                                      now=now,max_age_s=scene.max_age_s)
                if not item:
                    raise Inconclusive("Need measured support history at "+site)
                supports.append(item)
        items.append(dict(site=site,levels=list(levels),missing=missing,observed_counts=hits,
                          centers_mm=centers,observed_at_s=row["observed_at_s"]))
    for t in row["tracks"]:
        if t["object_id"] not in bound and counts[t["object_id"]]!=7:
            raise Inconclusive("Loose pieces must be seen in all seven frames")
    if not items:
        raise Inconclusive("No placed layers to recover. Start with a fresh inventory.")
    return dict(scope="resume_inventory",items=items,epoch=scene.review_epoch,
                continuity_epoch=scene.continuity_epoch,first_exposure_s=row["first_exposure_s"],
                observed_at_s=row["observed_at_s"],slots={t["object_id"]:dict(color=t["color"],
                xyz_mm=t["xyz_mm"]) for t in row["tracks"]},supports=supports,
                completed=completed,
                motion_authorized=False,entry_authorized=False)


def _verify(scene, row, before, current, cutoff, now):
    tol = scene.tolerance_mm
    if (before["scope"]!="resume_inventory" or before["motion_authorized"] is not False
            or before["entry_authorized"] is not False or before["epoch"]!=current["epoch"]
            or before["continuity_epoch"]!=current["continuity_epoch"]
            or not before["observed_at_s"] < cutoff < current["first_exposure_s"]):
        raise ValueError("Restart question expired. No motion.")
    if ([(i["site"],i["levels"]) for i in before["items"]]!=
            [(i["site"],i["levels"]) for i in current["items"]] or row["relocations"]
            or before["slots"].keys()!=current["slots"].keys()):
        raise ValueError("The scene changed after the recovery prompt. No motion.")
    for ident,slot in before["slots"].items():
        actual = current["slots"][ident]
        if actual["color"]!=slot["color"] or math.dist(actual["xyz_mm"],slot["xyz_mm"])>tol:
            raise Inconclusive("Position disagrees with the recovery prompt")
    if before["completed"]:
        receipts = answer_stacks(scene,row,before["completed"],cutoff=cutoff,now=now)
        if not receipts:
            raise Inconclusive("Could not confirm the named completed stacks")
        row["completed_stacks"] = receipts
    checked = []
    for prior in before["supports"]:
        item = next((x for x in current["supports"] if x["site"]==prior["site"]),None)
        if not item:
            continue  # a fully visible pair still needs the ordinary local inspection
        receipt = support_receipt(dict(scope="support",items=[prior]),item,cutoff,tol)
        if not receipt:
            raise Inconclusive("Red/green support changed at "+prior["site"])
        receipt["epoch"] = scene.review_epoch
        checked.append(receipt)
    return checked


def _refresh_relocations(state, row, changes):
    """Anchor moved slots to the independent window shown to the operator.

    Leave all other slots and all hidden measurements untouched. This does
    not establish a support, clear any obstacle or validate a restart.
    """
    moved = {m["slot"]:change["last_exposure_s"] for change in changes for m in change["relocations"]}
    if not moved or row["relocations"]:
        return
    fresh = {t["object_id"]:t for t,n in zip(row["tracks"],row["observations_per_position"],strict=True)
             if t["object_id"] in moved and n==7 and t.get("visible") is True
             and t.get("evidence")=="measured" and t.get("measured_at_s")==row["observed_at_s"]
             and moved[t["object_id"]]<row["first_exposure_s"]}
    if not fresh:
        return
    old = state.inventory["tracks"]
    tracks = [fresh.get(t["object_id"],t) for t in old]
    tol = row["tolerance_mm"]
    if (any(a["color"]!=b["color"] or math.dist(a["xyz_mm"],b["xyz_mm"])>tol
            for a,b in zip(old,tracks))
            or any(math.dist(a["xyz_mm"],b["xyz_mm"])<=2*tol
                   for i,a in enumerate(tracks) for b in tracks[:i])):
        raise Inconclusive("Independent relocation measurements conflict with retained positions")
    state.inventory = dict(state.inventory,tracks=deepcopy(tracks))


class RecoveryTimeout(Inconclusive):
    """Repeated fresh windows were insufficient. Never a successful restore."""
    def __init__(self, issues, last, issue, duration):
        self.details = dict(rejected_windows=sum(issues.values()), reasons=dict(issues),
                            last_exposure_s=last,last_issue=issue,timeout_s=round(duration,3))
        dominant = issues.most_common(1)[0][0] if issues else issue
        super().__init__(f"Recovery not verified in {duration:.1f}s | {sum(issues.values())} "
                         f"windows rejected | {dominant}")


def collect(feed, state, layout, geometry, after, deadline, clock, stop, *, request=None):
    """Before and after DONE use disjoint fresh windows with the original position limits."""
    if state.pending is not None:
        raise ValueError("Review the released cube and empty source before reconciling the inventory")
    feed.begin_inventory(after)
    if state.inventory["observed_at_s"] >= after or any(
            t["measured_at_s"]>=after for t in state.inventory["tracks"]):
        raise ValueError("Checkpoint clock is incompatible with this Home. Use a new inventory.")
    last = None
    issue = "No fresh observations"
    issues = Counter()
    duration = deadline-after
    changes = []
    while clock()<deadline:
        stop()
        try:
            scene,_ = feed.review_window(deadline-clock(),after,stop,geometry,None,last_seen=last)
        except Inconclusive as exc:
            if clock()>=deadline and issues:
                raise RecoveryTimeout(issues,last,issue,duration) from exc
            raise Inconclusive(f"Recovery not verified: {issue} ({exc})") from exc
        stop()
        now = clock()
        if scene.layout!=layout:
            raise Inconclusive("Recovery layout changed")
        if scene.last_timestamp is None or (last is not None and scene.last_timestamp<=last):
            raise Inconclusive("Recovery exposure timestamp did not advance")
        if request and (scene.review_epoch!=request["epoch"] or scene.continuity_epoch!=request["continuity_epoch"]):
            raise ValueError("Camera continuity lost during restart. Discarding DONE.")
        if any(r.get("frame_id")!=layout["frame"] or r.get("calibration_id")!=layout["calibration_id"]
               or any(t.get("visible") is False or t.get("evidence")=="held_obstacle" for t in r["tracks"])
               for r in scene.recent):
            raise ValueError("Invalid live camera reference during recovery")
        if now>deadline:
            break
        last = scene.last_timestamp
        try:
            row = reconcile(layout,state.inventory,scene.recent,after=after,now=now,max_age_s=scene.max_age_s)
        except Inconclusive as exc:
            remember_unbound(state,scene.recent,scene.tolerance_mm)
            issue = str(exc)
            issues[issue] += 1
            continue
        if row["relocations"] and request:
            raise ValueError("A piece moved after the recovery prompt. No motion.")
        progress = retain_review_progress(state,row)
        if progress:
            changes.append(progress)
        if row["relocations"]:
            # Newly measured relocations may only establish a prior for a later
            # independent window. No inferred location is ever used as a new hit.
            after = last
            issue = "Rechecking relocated pieces"
            issues[issue] += 1
            continue
        if state.holds:
            issue = "Unresolved obstacle from the previous or current session"
            issues[issue] += 1
            continue
        row["held_conflicts"] = []
        try:
            current = _describe(scene,geometry,row,after,now)
            receipts = _verify(scene,row,request,current,after,now) if request else []
            if not request:
                _refresh_relocations(state,row,changes)
        except Inconclusive as exc:
            issue = str(exc)
            issues[issue] += 1
            continue
        current["updates"] = changes
        if request:
            state.inventory = deepcopy(row)
        return scene,row,current,receipts
    if issues:
        raise RecoveryTimeout(issues,last,issue,duration)
    raise Inconclusive("Recovery not verified: "+issue)
