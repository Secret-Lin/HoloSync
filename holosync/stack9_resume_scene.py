"""Bind a verified red/green column to a fresh Home scan without moving obstacles."""
from copy import deepcopy
import math

import numpy as np

from .stack9_column import ColumnRules


def _unique(tracks, xyz, tol):
    hits = [t for t in tracks if math.dist(t["xyz_mm"], xyz) <= tol]
    return hits[0] if len(hits) == 1 else None


def _paired(rules, site, surface, base, upper, tracks, tol):
    red, green = (_unique(tracks, point, tol) for point in (base, upper))
    if not red or not green or red["color"] != "red" or green["color"] != "green":
        return None
    if any(not t.get("visible", True) or t.get("evidence") == "held_obstacle" for t in (red, green)):
        return None
    low, high = red["xyz_mm"], green["xyz_mm"]
    if not (rules.candidate(np.subtract(base, surface), 0, site)
            and rules.candidate(np.subtract(high, surface), 1, site)
            and rules.aligned(low, high) and rules.aligned(base, high)):
        return None
    # No extra observation in the same column, including an unexpected top.
    if any(t is not red and t is not green and
           rules.lateral(np.subtract(t["xyz_mm"], surface)) <= rules.limit for t in tracks):
        return None
    return red, green


def covered_progress(view, saved, row, windows, levels, tol):
    """Recognize an already placed pair for progress only. Never a pick or a support."""
    if not windows or len(windows) != 7:
        return {}
    stamps = [w["observed_at_s"] for w in windows]
    if (stamps[0] != row["first_exposure_s"] or stamps[-1] != row["observed_at_s"]
            or not all(a < b for a, b in zip(stamps, stamps[1:]))):
        return {}
    from .stack9_collaboration import _columns_now
    prior = saved["prior"]
    old_cols = saved.get("confirmed_columns")
    if old_cols is None:
        old_cols, old_depths = _columns_now(view, prior)
    else:
        old_depths = {key:len(slots) for key,slots in old_cols.items()}
    if old_depths != saved["levels"]:
        return {}
    old = {t["object_id"]: t for t in prior["tracks"]}
    rules = ColumnRules(view)
    result = {}
    for spec in view["sites"]:
        site = spec["id"]
        if old_depths[site] != 2 or levels[site] != 0 or site not in rules.reviewed:
            continue
        review = saved["reviews"][site]
        if (review["source"] != "camera" or review["layer"] != 1
                or not any(e["site"] == site and e["color"] == "green" and e["source"] == "camera"
                           for e in saved["releases"])):
            continue
        surface = np.asarray(spec["surface_center_xyz"])*1000
        base = review["xyz_mm"]
        lower, upper = (old[k]["xyz_mm"] for k in old_cols[site])
        if math.dist(base, lower) > tol or not rules.aligned(base, upper):
            continue
        def pair(tracks):
            return _paired(rules, site, surface, base, upper, tracks, tol)
        measured = pair(row["tracks"])
        if not measured or not all(pair(w["tracks"]) for w in windows):
            continue
        red, green = measured
        # The narrow case of a covered red read just outside the registered
        # footprint. Do not waive any source, destination or collision check.
        if rules.inside_registered(site, red["xyz_mm"], 0):
            continue
        # Use the same physical pair test as a later stopped review. This
        # branch still requires the tighter 12-position startup match above.
        from .stack9_covered_base import offer
        if not offer(view, row, site, windows):
            continue
        result[site] = dict(red=red["object_id"], green=green["object_id"],
                            red_mm=list(red["xyz_mm"]), green_mm=list(green["xyz_mm"]),
                            base_mm=list(base), upper_mm=list(upper), stamps=stamps,
                            motion_authorized=False, entry_authorized=False)
    return result


def attach_measured_red(row, windows, tol):
    """A subsequent manual review needs a fresh, seven-hit measured base."""
    if (len(windows) != 7 or windows[0]["observed_at_s"] != row["first_exposure_s"]
            or windows[-1]["observed_at_s"] != row["observed_at_s"]
            or not all(a["observed_at_s"] < b["observed_at_s"] for a,b in zip(windows, windows[1:]))):
        raise ValueError("Resume exposure window changed")
    tracks = []
    for t, hits in zip(row["tracks"], row["observations_per_position"], strict=True):
        track = dict(t)
        track.pop("verified_red", None)
        if t["color"] == "red" and hits == 7 and t["measured_at_s"] == row["observed_at_s"]:
            measurements = [_unique(w["tracks"], t["xyz_mm"], tol) for w in windows]
            if (all(m and m["color"] == "red" and m.get("visible", True)
                    and m.get("evidence") != "held_obstacle" for m in measurements)
                    and measurements[-1]["xyz_mm"] == t["xyz_mm"]):
                track["verified_red"] = dict(xyz_mm=list(t["xyz_mm"]), observed_at_s=t["measured_at_s"])
        tracks.append(track)
    return dict(row, tracks=tracks)


def deferred_pair(layout, inventory, site, rules):
    """Invalidate the task-only classification whenever either measured slot changes."""
    proof = inventory.get("resume_observations", {}).get(site)
    if not proof or site not in rules.reviewed:
        return None
    receipt = inventory.get("layer_reviews", {}).get(site, {})
    if (receipt.get("source") != "camera" or receipt.get("xyz_mm") != proof["base_mm"]
            or proof["motion_authorized"] is not False or proof["entry_authorized"] is not False
            or len(proof["stamps"]) != 7):
        return None
    surface = next(np.asarray(s["surface_center_xyz"])*1000 for s in layout["sites"] if s["id"] == site)
    pair = _paired(rules, site, surface, proof["base_mm"], proof["upper_mm"],
                   inventory["tracks"], 1000*min(layout["observation_tolerance_m"].values()))
    if pair and all(t["object_id"] == proof[c] and t["xyz_mm"] == proof[c+"_mm"]
                    for t, c in zip(pair, ("red", "green"))):
        return [t["object_id"] for t in pair]
    return None


def save_placement_progress(folder, step, number, inventory, releases, levels, stamp):
    """Journal at stopped Home. The loader independently replays the underlying receipts."""
    from .station_init import write_json
    data = dict(schema="stack9.progress.v1", part=number, inventory=deepcopy(inventory),
                releases=deepcopy(releases), levels=dict(levels), observed_at_s=stamp,
                entry_authorized=False, motion_authorized=False)
    write_json(step/"progress.json", data)
    write_json(folder/"progress.json", data, replace=True)


def wait_recheck(feed, seconds, layout, saved, *, check_stop=None):
    """Wait for a valid current window within the existing deadline, without reusing a rejected scan."""
    from .stack9_base_recheck import recheck_bases
    accepted = None
    last_error = None
    last_stamp = None
    attempts = 0

    def evaluate(row):
        nonlocal accepted, last_error, last_stamp, attempts
        if row["observed_at_s"] == last_stamp:
            return False
        last_stamp = row["observed_at_s"]
        attempts += 1
        # CameraFeed.wait invokes the predicate under the camera condition.
        # The evidence and the inventory therefore end at the same exposure.
        try:
            accepted = recheck_bases(layout, saved, row, windows=list(feed.scene.recent))
        except ValueError as exc:
            last_error = str(exc)
            return False
        return True

    row = feed.wait(seconds, check_stop=check_stop, inventory=True, predicate=evaluate)
    if row is None:
        reason = last_error or "no complete fresh observation"
        raise ValueError(f"Base recheck failed at Home ({attempts} windows): {reason}")
    if accepted is None or row["observed_at_s"] != last_stamp:
        # A goal result can bypass the predicate. It never grants a restart.
        accepted = recheck_bases(layout, saved, row)
    return accepted
