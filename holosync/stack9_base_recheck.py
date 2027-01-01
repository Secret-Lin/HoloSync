"""Recover measured red column references after a stopped, empty approach.

This is a fresh batch with a full camera inventory. Import neither a stopped
takeover nor robot state, actions, authorizations or visible tracks.
"""
from copy import deepcopy
import math
from pathlib import Path

from .stack9_checkpoint import (_ERRORS, _binding, _candidate, _events, _file,
                                _read, _require)
from .stack9_collaboration import _columns_now
from .stack9_nominal import BIAS, PROFILE, RED_QR_MM, SITES, SURVEY
from .stack9_reviewed_layout import reviewed_layout
from .stack9_scene import match_observed_positions


def load_base_recheck(path, layout, registration, *, rig_path):
    """Only a first, camera-verified run before the first human turn qualifies."""
    try:
        root = Path(path).resolve(strict=True)
        pre, _ = _binding(root, layout, registration, rig_path)
        _require(pre["source"] == "live_rgb_multiview" and pre["preflight_passed"]
                 and not (root/"takeover.jsonl").exists()
                 and _read(root, "nominal_policy.json") == dict(
                     profile=PROFILE, registration=SURVEY, red_qr_mm=list(map(list, RED_QR_MM)),
                     bias_qr_mm=list(BIAS), first_blue="S4", motion_authorized=False),
                 "expected a first nominal run before operator intervention")
        history = _read(root, "collaboration-result.json")
        releases = _events(root, "collaboration.jsonl")
        n = len(releases) + 1
        _require(5 <= n <= 7 and history["verified_placements"] == releases
                 and not history["operator_turns"] and not history["task_complete"]
                 and not history["recovery"], "expected all red bases and at most two greens")
        motion = _read(root, "motion-result.json")
        site = motion["requested_site"]
        _require(site in SITES and _read(root, "command_result.json") == dict(motion, goal_confirmed=False)
                 and len(motion["verified_placements"]) == n-1, "inconsistent command results")
        work = f"station_{n:02d}/work"
        step = _read(root, work+"/motion-result.json")
        link = _events(root, "rdk-link.jsonl")
        _require([r["event"] for r in link[-4:]] == ["begin","end","receipt","closed"]
                 and all(r["segment"] == step["rdk_segment"] and r["kind"] == "station-task"
                         for r in link[-4:])
                 and link[-3]["status"] == "STOP_CONFIRMED" and link[-2]["verified"] is False
                 and link[-1]["process_exit_code"] == 2, "missing final stopped controller session")
        _require(all(r["status"] == "STOP_CONFIRMED" and r["complete"] is False
                     and r["transfer_number"] == n and r["requested_site"] == site and r["layer"] == 2
                     and r["stop_reason"] == "PK ERROR speed_limit" for r in (motion, step))
                 and step["acknowledged"] == ["START","POWER","OPEN","STACK_UP"],
                 "not a confirmed stop on the empty approach")
        requests = [line.split()[1] for line in _file(root, work+"/motion-console.log")
                    .read_text(encoding="utf8").splitlines() if line.startswith("REQUEST ")]
        _require(requests == ["JOIN_WORK","POWER","OPEN","STACK_UP","STACK_ACROSS"],
                 "unexpected request or descent after approach")
        shared = _read(root, "shared-state.json")["stack9"]
        task = _read(root, f"move_{n:02d}_{site}_green/home_task.json")
        old = task["inventory"]
        evidence = _candidate(layout, old, [])
        reviews = old["layer_reviews"]
        _require(task["origin"] == "station_home" and task["number"] == n
                 and task["site"] == site and task["layer"] == 2 and task["move"]["color"] == "green"
                 and shared["status"] == "STOPPED" and not shared["held_conflicts"]
                 and shared["calibration_id"] == layout["calibration_id"]
                 and not evidence["holds"] and reviews == shared["layer_reviews"]
                 and set(reviews) == set(SITES)
                 and all(r["source"] == "camera" and r["layer"] == 1 for r in reviews.values()),
                 "missing measured bases or unresolved observations")
        view = reviewed_layout(layout, reviews)
        columns, levels = _columns_now(view, old)
        _require(levels == shared["site_prefix_layers"] and levels[site] == 1
                 and sum(levels.values()) == n-1, "different last accounted columns")
        seen = set()
        for i, (p, event) in enumerate(zip(motion["verified_placements"], releases, strict=True), 1):
            key, color = event["site"], event["color"]
            layer = 1 if i <= 4 else 2
            _require(key in SITES and color == ("red" if layer == 1 else "green")
                     and (key,color) not in seen and len(columns[key]) >= layer
                     and event["event"] == "placement_verified" and event["source"] == "camera"
                     and event["motion_authorized"] is False and event["entry_authorized"] is False
                     and (p["part"], p["site"], p["color"], p["layer"]) == (i,key,color,layer),
                     "unconfirmed placement in previous batch")
            result = _read(root, f"move_{i:02d}_{key}_{color}/command_result.json")
            _require(result["complete"] is True and result["status"] == "returned_station_home"
                     and result["requested_site"] == key and result["layer"] == layer,
                     "previous placement did not return Home")
            seen.add((key,color))
        return dict(source=str(root), prior=evidence["inventory"], reviews=reviews,
                    levels=levels, releases=releases)
    except _ERRORS as exc:
        raise ValueError(f"Invalid empty-approach record: {exc}") from exc


def recheck_bases(layout, saved, row, *, windows=None):
    """Use only live coordinates. A different scene cannot inherit these references."""
    tol = 1000 * min(layout["observation_tolerance_m"].values())
    _require(row and row.get("scope") == "stationary_inventory_window"
             and row["counts"] == dict(red=4, green=4, blue=4)
             and len(row["tracks"]) == len(row["observations_per_position"]) == 12
             and all(4 <= count <= 7 for count in row["observations_per_position"])
             and not row.get("held_conflicts") and not row.get("resume_observations")
             and len({t["object_id"] for t in row["tracks"]}) == 12
             and all(t.get("visible", True) and t.get("evidence") != "held_obstacle"
                     for t in row["tracks"])
             and match_observed_positions(saved["prior"], row, tol) == set(range(12)),
             "need 12 fresh, unchanged cube positions. No placement authorized")
    view = reviewed_layout(layout, saved["reviews"])
    columns, levels = _columns_now(view, row)
    row = dict(row, layer_reviews=deepcopy(saved["reviews"]))
    if levels != saved["levels"] and windows:
        from .stack9_resume_scene import covered_progress
        deferred = covered_progress(view, saved, row, windows, levels, tol)
        if deferred:
            row["resume_observations"] = deferred
            columns, levels = _columns_now(view, row)
    tracks = {t["object_id"]: t for t in row["tracks"]}
    _require(levels == saved["levels"] and all(
        math.dist(tracks[columns[s][0]]["xyz_mm"], saved["reviews"][s]["xyz_mm"]) <= tol
        for s in SITES), "fresh bases or supported layers differ from the previous run")
    if windows is not None:
        from .stack9_resume_scene import attach_measured_red
        row = attach_measured_red(row, windows, tol)
    return view, row
