"""Restore the completed, manually reviewed four-base experiment for one green.

The final placement-only review did not produce a planning preflight. Rebuild
the map from the named camera windows instead. Carry outstanding obstacles,
never old visibility, permissions or controller samples, into the new session.
"""
from collections import deque
import json
import math
from pathlib import Path
from types import SimpleNamespace

from .stack9_checkpoint import (_binding, _candidate, _digest, _ERRORS, _events,
                                _file, _read, _require, load_checkpoint)
from .stack9_incremental import conflict_resolved, record_placed, reconcile
from .stack9_layer_review import answer_layer, layer_question
from .stack9_red_offsets import measurement, summarize
from .stack9_reviewed_layout import registered_layout
from .station_init import DEFAULT_STATION, read_json


_SITES = {"S1", "S2", "S3", "S4"}


def _history(root):
    log = _events(root, "rdk-link.jsonl")
    events = _events(root, "takeover.jsonl")
    group = ["HUMAN_TAKEOVER", "DONE", "HUMAN_CONFIRMED"]
    _require([e["state"] for e in events] ==
             (group + ["WAIT_RESUME", "RESUME_REQUEST", "RESUME_VERIFIED"]) * 3
             + group + ["RED_TRIAL_END"]
             and all(e["entry_authorized"] is False and not e.get("motion_authorized")
                     and not e.get("conflict") for e in events)
             and events[-1]["remaining_budget"] == 0 and events[-1]["placement_verified"] is True,
             "expected four named red reviews and a stopped trial end")
    end = log[-1]
    _require(len(log) == 21 and end["event"] == "closed" and end["bye"] is True
             and end["process_exit_code"] == 0 and end["segment"] == 5
             and events[-1]["monotonic_s"] <= end["monotonic_s"]
             and all(e["local_pid"] == end["local_pid"] for e in log),
             "red session must have a clean link shutdown")
    for i, kind in enumerate(["station-start","station-open"] + ["station-task"] * 3):
        part = log[4*i:4*i+4]
        _require([e["event"] for e in part] == ["opening","begin","end","receipt"]
                 and all(e["kind"] == kind and e["segment"] == i+1 for e in part)
                 and part[2]["exit_code"] == 0 and part[2]["status"] == "STOP_CONFIRMED"
                 and part[3]["verified"] is True, "missing verified red stop")
        if i:
            _require(part[3]["monotonic_s"] <= events[6*(i-1)]["monotonic_s"]
                     and (i == 1 or events[6*(i-1)-1]["monotonic_s"] <= part[0]["monotonic_s"]),
                     "red handoff outside stopped interval")
    return log, events


def _windows(root, layout, stamps):
    """Read the original stream once. A timestamp must identify exactly one row."""
    rows, windows = deque(maxlen=7), {}
    with _file(root,"tracks.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            rows.append(row)
            stamp = row["observed_at_s"]
            if stamp in stamps:
                _require(stamp not in windows and len(rows) == 7 and all(
                    r["frame_id"] == layout["frame"] and r["calibration_id"] == layout["calibration_id"]
                    for r in rows), "invalid historical review window")
                windows[stamp] = list(rows)
    _require(stamps == windows.keys(), "missing red review exposures")
    return windows


def _transfer(root, index, move, view, reviews, registration, opening, verified):
    prefix = f"resume_{index:02d}"
    site = move["site"]
    pre = _read(root,prefix+"/preflight.json")
    motion = _read(root,prefix+"/motion-result.json")
    cmd = _read(root,prefix+"/command_result.json")
    work = _read(root,prefix+"/station_01/work/motion-result.json")
    task = _read(root,prefix+f"/move_01_{site}_red/home_task.json")
    pick = task["check"]["evidence"]
    home = view["observation_home_base_m"]
    _require(verified["folder"] == prefix and pre["source"] == "live_takeover"
             and pre["registration"] == registration and pre["stack_layout"] == view
             and pre["preflight_passed"] is True and pre["digital_twin"]["blocked"] is False
             and pre["plan"]["site_prefix_layers"] == {s:int(s in reviews) for s in _SITES}
             and pre["plan"]["moves"] == [move] and task["move"] == move
             and task["inventory"] == pre["inventory_evidence"] and not task["inventory"]["held_conflicts"]
             and task["inventory"]["layer_reviews"] == reviews
             and task["origin"] == "station_home" and task["scene_policy"] == "home_to_home"
             and task["check"]["valid"] is True and task["motion_authorized"] is False
             and pick["stable_cohorts"] == pick["required_cohorts"] == 7 and pick["scope"] == "pick"
             and pick["site"] == task["site"] == site and pick["layer"] == task["layer"] == 1
             and pick["source_id"] == task["source_id"] == move["object_id"] and pick["source_color"] == "red"
             and pick["last_exposure_s"] == task["exposure_s"] <= task["committed_at_s"] <= opening["monotonic_s"],
             "mismatched historical red departure")
    _require(work["rdk_segment"] == opening["segment"] and work["requested_site"] == site
             and work["layer"] == 1 and work["phase"] == "COMPLETE" and work["complete"] is True
             and work["station_phase"] == "return" and work["station_home_sample"]
             and work["station_home_sample"] == motion["station_home_sample"]
             and work["return_command_m_xyzw"] == home["position"] + home["rotation"]
             and work["acknowledged"] == motion["acknowledged"]
             and [op for op in work["acknowledged"] if op in ("OPEN","CLOSE")] == ["OPEN","CLOSE","OPEN"]
             and all(cmd[k] == value for k,value in motion.items()) and cmd["goal_confirmed"] is False
             and motion["route"] == "station-home" and motion["phase"] == "HANDOFF_STOP"
             and motion["complete"] is False and motion["clean_handoff_stop"] is True
             and all(m["status"] == "STOP_CONFIRMED" and m["exit_code"] == 0
                     and m["start_confirmed"] is True and m["transfer_number"] == 1
                     and not any(m.get(k) for k in ("controller_status_before_stop","following_fault",
                                                    "lateral_fault","orientation_fault"))
                     for m in (work,motion)), "missing clean red return to Home")


def _release(root, move, layout, sample, tolerance):
    """Check the bias evidence against each original, pre-intervention exposure."""
    proof = _read(root,f"move_01_{move['site']}_red/camera_result.json")["camera_check"]["evidence"]
    rows = proof["window_observations"]
    _require(proof["scope"] == "placement" and proof["site"] == move["site"]
             and proof["layer"] == 1 and proof["source_id"] == move["object_id"]
             and len(rows) == 7 and all(a["observed_at_s"] < b["observed_at_s"] for a,b in zip(rows,rows[1:])),
             "missing pre-review red evidence")
    tracks = []
    for row in rows:
        track, = [t for t in row["tracks"] if t["color"] == "red"
                  and math.dist(t["xyz_mm"],sample["observed_ots_mm"]) <= tolerance]
        tracks.append(track)
    source = "original_release" if move["site"] == "S1" else "before_human_review"
    expected = measurement(layout,move,tracks,stamp=rows[-1]["observed_at_s"],source=source)
    _require(expected == sample,"red offset does not match release observations")


def load_green_checkpoint(path, layout, registration, *, rig_path=None):
    """Return a stopped candidate only, requiring live recovery before and after DONE."""
    try:
        return _load(Path(path).resolve(strict=True), layout, registration, rig_path)
    except _ERRORS as exc:
        raise ValueError(f"Missing or invalid red experiment: {exc}") from exc


def _load(root, layout, registration, rig_path):
    pre, manifest = _binding(root,layout,registration,rig_path)
    trial = _read(root,"red_repeatability.json")
    _require(layout["layout_kind"] == "surveyed_panels" and layout == registered_layout(layout)
             and pre["source"] == "live_checkpoint_review" and pre["motion_authorized"] is False
             and pre["checkpoint_source"] == trial["checkpoint"] and trial["status"] == "RED_TRIAL_COMPLETE"
             and trial["motion_authorized"] is False and trial["goal_confirmed"] is False
             and set(trial["committed"]) == _SITES-{"S1"}
             and set(trial["records"]) == set(trial["samples_used"]) == _SITES
             and trial["before_review"] == trial["samples_used"]
             and trial["statistics"] == summarize(trial["samples_used"]),
             "expected a completed four-red measured trial")
    log, events = _history(root)
    source = root.parent/Path(trial["checkpoint"]).name
    _require(str(source) == trial["checkpoint"] and source.resolve(strict=True).parent == root.parent
             and source != root, "S1 source must be a sibling session")
    old = load_checkpoint(source,layout,registration,rig_path=rig_path)
    _require(old == _read(root,"restart-source.json") and old["pending"]["site"] == "S1",
             "S1 checkpoint changed")
    inventory = old["inventory"]
    tolerance = inventory["tolerance_mm"]
    geometry = read_json(DEFAULT_STATION)["robot"]["gripper_geometry"]
    age = manifest["config"]["fusion"]["scene_max_age_s"]
    placements = [_read(root,f"review_{i:02d}/placement.json") for i in range(1,5)]
    stamps = {p["observed_at_s"] for p in placements}
    stamps.update(e["review_request"]["items"][0]["observed_at_s"] for e in events[:-1:6])
    windows = _windows(root,layout,stamps)
    view = layout
    reviews = {}
    for i,p in enumerate(placements):
        ask,done,ack = events[i*6:i*6+3]
        move = p["move"]
        site = move["site"]
        question = ask["review_request"]
        stamp = p["observed_at_s"]
        cutoff = done["cutoff"]
        _require(site in _SITES and site not in reviews and move["layer"] == 1 and move["color"] == "red"
                 and move == (trial["committed"][site] if i else old["pending"])
                 and ask["stop_location"] == "station Home" and done["review_request"] == question
                 and question["scope"] == ack["scope"] == "measured_layer"
                 and ack["site"] == site and ack["layer"] == 1 and ack["color"] == "red"
                 and ack["review_folder"] == f"review_{i+1:02d}"
                 and ask["monotonic_s"] <= cutoff <= done["monotonic_s"] < stamp <= ack["monotonic_s"],
                 "inconsistent red placement review")
        if i:
            _transfer(root,i,move,view,reviews,registration,log[4*i+4],events[6*i-1])
        sample = trial["samples_used"][site]
        _release(_file(root,f"resume_{i:02d}") if i else source,move,layout,sample,tolerance)

        def scene(time):
            return SimpleNamespace(layout=view,recent=windows[time],tolerance_mm=tolerance,max_age_s=age,
                                   review_epoch=question["epoch"],continuity_epoch=question["continuity_epoch"])

        before = scene(question["items"][0]["observed_at_s"])
        after = scene(stamp)
        _require(layer_question(before,geometry,inventory,move,after=None,now=ask["monotonic_s"]) == question,
                 "red question not backed by camera data")
        answer = answer_layer(after,geometry,inventory,move,question,cutoff=cutoff,now=stamp)
        _require(answer is not None, "red DONE lacks measured evidence")
        measured,review,view = answer
        record = trial["records"][site]
        _require(review == p["human_review"] and all(measured[k] == p["measured"][k]
                 for k in ("color","xyz_mm","object_id")) and record["use_for_statistics"] is True
                 and record["site"] == site and record["observed_at_s"] == stamp
                 and record["motion_authorized"] is False and measured["xyz_mm"] == record["observed_ots_mm"]
                 and trial["original_targets_ots_mm"][site] == sample["target_ots_mm"]
                 and math.dist(measured["xyz_mm"],sample["observed_ots_mm"]) <= tolerance,
                 "red confirmation differs from its measured release")
        reviews[site] = review
        record_placed(inventory,move,measured,stamp,tolerance)
        inventory["layer_reviews"] = reviews
        inventory = reconcile(view,inventory,after.recent,after=cutoff,now=stamp,max_age_s=age)
        _require(not inventory["relocations"] and all(n == 7 for n in inventory["observations_per_position"]),
                 "red trial has an unexplained relocation or missing slot")
        if not i:
            _require(all(h["region"] == "unbound" and conflict_resolved(h,inventory) for h in old["holds"]),
                     "S1 checkpoint has an unresolved obstacle")

    board = _read(root,"shared-state.json")["stack9"]
    _require(board["status"] == "STOPPED" and board["motion_authorized"] is False
             and board["entry_authorized"] is False and board["step"] is None
             and board["calibration_id"] == layout["calibration_id"] and board["layer_reviews"] == reviews
             and board["site_prefix_layers"] == dict.fromkeys(_SITES,1)
             and board["observed_at_s"] == inventory["observed_at_s"], "red shared board is not closed")
    result = _candidate(layout,inventory,board["held_conflicts"])
    result["inventory"]["layer_reviews"] = reviews
    result["source"] = str(root)
    result["evidence"].update(session=root.name,rig_sha256=manifest["rig_sha256"],rdk_sha256=_digest(log),
                              handoff_sha256=_digest(events),red_trial_sha256=_digest(trial),
                              red_offsets_qr_mm={k:v["delta_qr_mm"] for k,v in trial["samples_used"].items()})
    return result
