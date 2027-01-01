"""Stopped manual handoff. No plan, forged camera pose or motion permission."""
from copy import deepcopy
import math

from .stack9_column import ColumnRules
from .stack9_completion import _local, _window, confirmed_goal
from .stack9_human_review import _mm, _accounted_elsewhere
from .stack9_incremental import Inconclusive, conflict_resolved, reconcile, record_placed


def last_blue_task(scene, state, *, now):
    """Name a single unambiguous human task. Never infer a transfer from an ID."""
    try:
        if state.pending or state.conflict or not state.inventory:
            return None
        rows = _window(scene, state.inventory, None, now)
        if not rows:
            return None
        rules = ColumnRules(scene.layout)
        tol = scene.tolerance_mm
        sites = {s["id"]: _mm(s["surface_center_xyz"], 1000.) for s in scene.layout["sites"]}
        known = state.inventory["tracks"]
        if not _accounted_elsewhere(rows, known, "blue", tol):
            return None
        # All other sites have a measured top. The sole remaining blue must
        # be loose, stable and distinct from every goal in all seven frames.
        first = {}
        for row in [state.inventory, *rows]:
            slots = {}
            for t in row["tracks"]:
                if t["color"] != "blue":
                    continue
                p = _mm(t["xyz_mm"])
                above = [s for s,o in sites.items() if rules.lateral(p-o) <= rules.side]
                if above:
                    slot, = above
                    if not rules.candidate(p-sites[slot], 2, slot):
                        return None
                else:
                    slot = "loose"
                    if abs((p-next(iter(sites.values()))) @ rules.normal - rules.side/2) > rules.height:
                        return None
                if slot in slots or math.dist(p,first.setdefault(slot,p)) > tol:
                    return None
                slots[slot] = p
            if len(slots) != len(sites) or "loose" not in slots or set(slots) != set(first):
                return None
        name, = sites.keys()-slots.keys()
        origin, source = sites[name], slots["loose"]
        # Remote doubts stay in the ledger. A disputed source or destination
        # can only receive general inspection instructions.
        if name in state.inventory.get("completed_stacks", {}):
            return None
        # retain_review_progress resolves individual holds between snapshots.
        # The inventory's embedded list is from the earlier planning window.
        for h in state.holds:
            if (h.get("site")==name or any(rules.lateral(_mm(h["xyz_mm"])-x) <= rules.side
                                          for x in (origin,source))):
                return None
        anchors = {}
        for row in [state.inventory, *rows]:
            stack = {}
            for t in row["tracks"]:
                p, c = _mm(t["xyz_mm"]), t["color"]
                if rules.lateral(p-source) <= rules.side and c != "blue":
                    return None
                d = p-origin
                if rules.lateral(d) > rules.limit:
                    continue
                level = ("red","green").index(c)
                if (c in stack or rules.lateral(d) > rules.radius(level)
                        or not rules.inside_registered(name,p,level)
                        or not level*rules.side < d @ rules.normal < (level+1)*rules.side
                        or math.dist(p,anchors.setdefault(c,p)) > tol):
                    return None
                stack[c] = p
            if ("green" not in stack or (row is state.inventory and "red" not in stack)
                    or rules.lateral(stack["green"]-stack.get("red",anchors["red"])) > rules.planar):
                return None
        # Display the intended layer above the observed green. Never pass
        # this projection to robot planning or store it as a measurement.
        green = stack["green"]
        target = green + (2.5*rules.side - (green-origin) @ rules.normal)*rules.normal
        return dict(site=name, color="blue", layer=3, source_mm=source.tolist(),
                    target_mm=target.tolist(), first_exposure_s=rows[0]["observed_at_s"],
                    observed_at_s=rows[-1]["observed_at_s"], epoch=scene.review_epoch,
                    continuity_epoch=scene.continuity_epoch, motion_authorized=False,
                    entry_authorized=False)
    except (KeyError, ValueError, TypeError, AttributeError, ArithmeticError, StopIteration):
        return None


def manual_result(task, state, cutoff):
    return dict(task=deepcopy(task), done_at_s=cutoff, status="MANUAL_REPORTED",
                complete=False, placement_verified=False, held_conflicts=deepcopy(state.holds),
                motion_authorized=False, entry_authorized=False)


def check_last_blue(scene, state, task, *, cutoff, now):
    """Report the local result independently of global clearance. Terminal only."""
    result = manual_result(task,state,cutoff)
    try:
        rows = _window(scene,state.inventory,cutoff,now)
        if (not rows or state.pending or not task["observed_at_s"] < cutoff
                or scene.review_epoch != task["epoch"]
                or scene.continuity_epoch != task["continuity_epoch"]):
            return result
        site, rules = task["site"], ColumnRules(scene.layout)
        origin, = [_mm(s["surface_center_xyz"],1000.) for s in scene.layout["sites"] if s["id"]==site]
        source = _mm(task["source_mm"])
        for row in rows:
            if any(rules.lateral(_mm(t["xyz_mm"])-source) <= rules.side/2 for t in row["tracks"]):
                return result
            top, = [t for t in row["tracks"] if t["color"]=="blue"
                    and rules.candidate(_mm(t["xyz_mm"])-origin,2,site)]
            if math.dist(top["xyz_mm"],task["target_mm"]) > scene.tolerance_mm:
                return result
        candidate = deepcopy(state.inventory)
        moved = dict(site=site, color="blue", layer=3, source_center_ots_m=(source/1000).tolist())
        record_placed(candidate,moved,top,scene.last_timestamp,scene.tolerance_mm)
        item = _local(scene.layout,candidate,rows,site)
        if not item or not _accounted_elsewhere(rows,candidate["tracks"],"blue",scene.tolerance_mm):
            return result
        result.update(status="MANUAL_CONFIRMED", placement_verified=True, measured=item,
                      source_clear_frames=len(rows))
        # Do not reuse the local answer as an all-sites verdict, and do not
        # alter the live obstacle map or any station checkpoint.
        verified = reconcile(scene.layout,candidate,rows,after=cutoff,now=now,max_age_s=scene.max_age_s)
        unresolved = [h for h in state.holds if not conflict_resolved(h,verified)]
        result["held_conflicts"] = unresolved
        if not unresolved:
            goal = (scene.final_stacks(newer_than=cutoff,now=now)
                    or confirmed_goal(scene,verified,after=cutoff,now=now))
            if goal:
                result.update(complete=True,status="COMPLETE",goal=goal)
    except Inconclusive as exc:
        result["scene_issue"] = str(exc)
    except (KeyError, ValueError, TypeError, AttributeError, ArithmeticError):
        result["scene_issue"] = "Insufficient or conflicting measurements"
    return result
