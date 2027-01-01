"""Named review of a stopped robot's pending top-blue placement. No motion grants."""
from copy import deepcopy
import math

from .stack9_column import ColumnRules
from .stack9_completion import answer_stacks, stack_question
from .stack9_human_review import _column, _mm, _accounted_elsewhere
from .stack9_incremental import record_placed
from .stack9_pick_plan import FingerClearance


def is_blue_release(move):
    return bool(move and move.get("layer") == 3 and move.get("color") == "blue")


def _candidate(scene, geometry, inventory, move, after, now):
    """Evaluate a tentative slot update without changing any workcell state."""
    if not is_blue_release(move) or len(scene.recent) != 7:
        return None
    site = move["site"]
    if site in inventory.get("completed_stacks", {}):
        return None
    layout = scene.layout
    rules = ColumnRules(layout)
    tol = scene.tolerance_mm
    clearance = FingerClearance(geometry, rules.side, rules.normal)
    origin, = [_mm(s["surface_center_xyz"], 1000.) for s in layout["sites"] if s["id"] == site]
    source = _mm(move["source_center_ots_m"], 1000.)
    from .stack9_nominal import placement_reference, extra_clearance_mm
    extra = extra_clearance_mm(move)
    target = _mm(placement_reference(move), 1000.)
    old = _column(inventory, origin, target, rules, clearance, live=False, site=site, extra=extra)
    if not old or set(old) != {0, 1} or not rules.candidate(target-origin, 2, site):
        return None
    support = [_mm(old[i]["xyz_mm"]) for i in (0, 1)]
    if (not rules.chain([*support, target]) or len(move["support_centers_ots_m"]) != 2
            or any(math.dist(p, _mm(q, 1000.)) > tol
                   for p, q in zip(support, move["support_centers_ots_m"]))):
        return None
    stamps = [old[i].get("measured_at_s", inventory["observed_at_s"]) for i in (0, 1)]
    if any(not math.isfinite(t) or t >= scene.recent[0]["observed_at_s"] for t in stamps):
        return None

    # Require the *measured* blue to stay over the planned support. No
    # predicted coordinate can close a pending release, even with DONE.
    tops = []
    for row in scene.recent:
        blue = []
        for track in row["tracks"]:
            p = _mm(track["xyz_mm"])
            if rules.lateral(p-source) <= rules.side/2:
                return None
            if rules.lateral(p-origin) > rules.limit:
                if clearance.blocks(target, p) or any(clearance.blocks(x,p) for x in extra):
                    return None
            elif track["color"] == "blue":
                if (not rules.candidate(p-origin, 2, site) or math.dist(p, target) > tol
                        or any(math.dist(p, q) > tol for q in tops)
                        or not rules.chain([*support, p])):
                    return None
                blue.append(track)
                tops.append(p)
        measured, = blue
    candidate = deepcopy(inventory)
    record_placed(candidate, move, measured, scene.last_timestamp, tol)
    question = stack_question(scene, candidate, site=site, after=after, now=now)
    if not question:
        return None
    item, = question["items"]
    # A displaced hidden support or another blue must not impersonate this
    # stack. Ordinary re-planning still accounts for all remote observations.
    for color, hits in item["observed_counts"].items():
        if (color == "blue" or hits < 7) and not _accounted_elsewhere(
                scene.recent, candidate["tracks"], color, tol):
            return None
    question.update(scope="release_stack", source_mm=source.tolist(), target_mm=target.tolist(),
                    support_stamps=stamps, source_clear_frames=7)
    return question, candidate, measured


def release_question(scene, geometry, inventory, move, *, after, now):
    try:
        preview = _candidate(scene, geometry, inventory, move, after, now)
        return preview[0] if preview else None
    except (KeyError, ValueError, TypeError, AttributeError, ArithmeticError):
        return None


def answer_release(scene, geometry, inventory, move, request, *, cutoff, now):
    """Rebuild from seven new frames, bound to the same stopped task and prompt."""
    try:
        preview = _candidate(scene, geometry, inventory, move, cutoff, now)
        if not preview:
            return None
        current, candidate, measured = preview
        if (len(request["items"]) != 1 or request["items"][0]["site"] != move["site"]
                or any(request[k] != current[k] for k in (
                    "scope", "source_mm", "target_mm", "support_stamps", "source_clear_frames"))):
            return None
        # Reuse the exact completion checks only after validating the release.
        answers = answer_stacks(scene, candidate, dict(request, scope="completed_stack"),
                                cutoff=cutoff, now=now)
        if not answers:
            return None
        receipt = answers[move["site"]]
        receipt.update(scope="release_stack", source_mm=current["source_mm"],
                       target_mm=current["target_mm"], source_clear_frames=7,
                       support_stamps=current["support_stamps"])
        return measured, receipt
    except (KeyError, ValueError, IndexError, TypeError, AttributeError, ArithmeticError):
        return None
