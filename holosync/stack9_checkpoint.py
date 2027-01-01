"""Stopped Stack9 sessions supply *candidate obstacles* only. No hardware I/O.

The operator must select a local run explicitly. A snapshot is usable only
after the recorded handoff ended without another task and the link closed.
Never import a motion grant, a visible object, a clock boundary or a human
answer. The old timestamps below belong exclusively to the archived run.
"""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path

from .rgb_stack9 import COLORS
from .station_init import read_json, write_json


_SCHEMA = "stack9.stopped.v1"
_ERRORS = (OSError, TypeError, KeyError, IndexError, AttributeError, OverflowError)


def _require(value, message):
    if not value:
        raise ValueError("Stack9 checkpoint: " + message)


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                             separators=(",", ":")).encode()).hexdigest()


def _file(root, name):
    path = root / name
    _require(path.resolve(strict=True).is_relative_to(root), "file outside selected session")
    return path


def _read(root, name):
    return read_json(_file(root, name))


def _events(root, name):
    with _file(root, name).open(encoding="utf8") as stream:
        rows = [json.loads(line) for line in stream]
    stamps = [row["monotonic_s"] for row in rows]
    _require(rows and all(math.isfinite(t) for t in stamps) and stamps == sorted(stamps),
             f"invalid event order in {name}")
    return rows


def _takeover_clock(record):
    """Compare operator events only to an RDK timestamp on the same clock."""
    return record.get("takeover_clock_s",record["monotonic_s"])


def _stopped(root, closed, *, blocked_review=False, discarded_clearance=False,
             last_blue_report=False, not_started_review=False):
    records = _events(root, "rdk-link.jsonl")
    if any("takeover_clock_s" in r for r in records):
        stamps=[r["takeover_clock_s"] for r in records]
        _require(all(math.isfinite(t) for t in stamps) and stamps==sorted(stamps),
                 "inconsistent RDK operator clock")
    events = _events(root, "takeover.jsonl")
    reported = closed and events[-1]["state"] == "MANUAL_REPORTED"
    if not_started_review:
        # The caller must additionally validate the stopped plan, operator
        # receipt and NOT_STARTED failure. No ordinary checkpoint uses this.
        _require(closed and not (blocked_review or discarded_clearance or last_blue_report)
                 and [e["state"] for e in events[-6:]] == [
                     "HUMAN_TAKEOVER","DONE","HUMAN_CONFIRMED","WAIT_RESUME",
                     "RESUME_REQUEST","RESUME_VERIFIED"]
                 and events[-6]["stop_location"] == "station Home"
                 and events[-5]["review_request"]["action"] == "clear_blue"
                 and all(e["entry_authorized"] is False and not e.get("motion_authorized")
                         and not e.get("conflict") for e in events),
                 "expected a verified clearance before a cancelled departure")
    if closed:
        end = records.pop()
        _require(end["event"] == "closed" and end["process_exit_code"] == 0 and end["bye"] is True
                 and end["segment"] == records[-1]["segment"]
                 and end["local_pid"] == records[-1]["local_pid"], "missing clean RDK shutdown")
        if not_started_review:
            _require(len(records)==12 and _takeover_clock(records[-1]) <= events[-6]["monotonic_s"]
                     and events[-1]["monotonic_s"] <= _takeover_clock(end)
                     and not (root / "checkpoint.json").exists(),
                     "unexpected command or incomplete stop after clearance")
        elif reported:
            _require(not (root / "checkpoint.json").exists()
                     and events[-1]["monotonic_s"] <= _takeover_clock(end),
                     "superseded or unclosed reported placement")
        elif blocked_review:
            # Only the collaboration loader may examine this stopped tail.
            # DONE confirms a specific question, never a transfer.
            _require(len(events)>=3 and [e["state"] for e in events[-3:]]==
                     ["HUMAN_TAKEOVER","DONE","COLLABORATION_BLOCKED"]
                     and (events[-3]["guidance"]["category"],events[-2]["review_request"]["action"]) in (
                         ("collision_recheck","clear_blue"),
                         ("collaboration_recheck","place_green"),
                         ("collaboration_recheck","move_blues"),
                         ("collaboration_recheck","remove_blue"),
                         ("collaboration_recheck","last_blue"))
                     and events[-3]["monotonic_s"]<=events[-2]["cutoff"]<=events[-2]["monotonic_s"]
                     and events[-1]["monotonic_s"]<=_takeover_clock(end)
                     and all(e["entry_authorized"] is False and not e.get("motion_authorized")
                             for e in events[-3:]), "not a closed collaboration review")
            events = events[:-2]
        else:
            _require(events.pop()["state"] == "CANCELLED", "session has not ended at a stopped review")
    _require(len(records) >= 8 and len(records) % 4 == 0, "unfinished RDK segment")
    for i in range(0, len(records), 4):
        part = records[i:i+4]
        kind = part[0]["kind"]
        if i < 8:
            _require(kind == ("station-start" if i == 0 else "station-open"), "missing Home or opening")
        else:
            _require(kind in ("station-task", "station-resume"), "unknown task mode")
        _require([e["event"] for e in part] == ["opening", "begin", "end", "receipt"]
                 and all(e["segment"] == i//4+1 and e["kind"] == kind
                         and e["local_pid"] == records[0]["local_pid"] for e in part)
                 and part[2]["status"] == "STOP_CONFIRMED" and part[2]["exit_code"] == 0
                 and part[3]["verified"] is True, "incomplete or unverified stop")
    if not_started_review:
        return records,events
    if last_blue_report:
        # Only imported by the collaboration loader, which binds the two
        # completed transfers to Home, placement, camera and Quest records.
        _require(reported and len(records)==16
                 and all(e["kind"]=="station-task" for e in records[8:])
                 and [e["state"] for e in events]==[
                     "HUMAN_TAKEOVER","DONE","HUMAN_CONFIRMED","WAIT_RESUME",
                     "RESUME_REQUEST","RESUME_VERIFIED","HUMAN_TAKEOVER","DONE",
                     "HUMAN_TAKEOVER","DONE","MANUAL_REPORTED"]
                 and _takeover_clock(records[7])<=events[0]["monotonic_s"]
                 and events[5]["monotonic_s"]<=_takeover_clock(records[8])
                 and _takeover_clock(records[-1])<=events[6]["monotonic_s"]
                 and all(e["entry_authorized"] is False and not e.get("motion_authorized")
                         and not e.get("conflict") for e in events)
                 and all(e["stop_location"]=="station Home" and not e["hold"]
                         and not e["placement_feedback"]
                         for e in events if e["state"]=="HUMAN_TAKEOVER"),
                 "expected two verified Home returns and an uninterrupted manual stop")
        return records,events
    if discarded_clearance:
        # Only the collaboration loader can reconstruct this special case.
        # It separately verifies the Quest receipts on the RDK perf clock,
        # including all discarded grants and the final controller shutdown.
        _require(reported and len(records)==8
                 and all(e["entry_authorized"] is False and not e.get("motion_authorized")
                         and not e.get("conflict") for e in events),
                 "discarded clearance must have no transfer or remaining grant")
        return records,events
    if reported:
        _require(len(events) >= 3 and [e["state"] for e in events[:-1]]
                 == ["HUMAN_TAKEOVER", "DONE"] * (len(events)//2)
                 and _takeover_clock(records[-1]) <= events[0]["monotonic_s"]
                 and all(e["entry_authorized"] is False and not e.get("motion_authorized")
                         and not e.get("conflict") for e in events),
                 "reported placement requires a stopped, uninterrupted review")
        return records, events
    last = events[-1]
    _require(last["state"] == "HUMAN_TAKEOVER" and last["stop_location"] == "station Home"
             and last["entry_authorized"] is False and not last.get("motion_authorized")
             and not last.get("placement_feedback") and not last.get("conflict")
             and (last.get("review_request") or {}).get("scope") != "placement",
             "no unambiguous stopped Home handoff")
    return records, events


def _binding(root, layout, registration, rig_path=None):
    pre = _read(root, "preflight.json")
    manifest = _read(root, "images/manifest.json")
    _require(pre["task"] == "stack9_trial" and pre["mode"] == manifest["mode"] == "run"
             and pre["source"] in ("live_rgb_multiview", "live_checkpoint_review")
             and pre["stack_layout"] == manifest["layout"] == layout
             and registration and pre["registration"] == registration
             and registration["world"] == layout["world_reference_id"]
             and not pre.get("pending_placement"), "different layout, station, tool, registration or run type")
    _require(manifest["rig_path"] == manifest["config"]["observer_rig_path"]
             and pre.get("rgb_rig", manifest["rig_path"]) == manifest["rig_path"],
             "inconsistent archived camera references")
    # Only read an explicitly supplied current rig, or the station's own rig.
    rig = Path(rig_path) if rig_path else Path(manifest["rig_path"])
    if not rig_path:
        _require(rig.resolve().is_relative_to(Path(__file__).resolve().parents[1]),
                 "specify the current station rig")
    _require(sha256(rig.read_bytes()).hexdigest() == manifest["rig_sha256"],
             "camera rig differs from checkpoint")
    return pre, manifest


def _point(row):
    p = row["xyz_mm"]
    _require(row["color"] in COLORS and len(p) == 3 and all(math.isfinite(x) for x in p),
             "invalid historical position")
    return list(p)


def _candidate(layout, original, holds):
    """Allowlist data fields. A prior position remains an obstacle even when invisible."""
    n = len(layout["sites"])
    tracks = original["tracks"]
    counts = original["observations_per_position"]
    stamp = original["observed_at_s"]
    tol = 1000*min(layout["observation_tolerance_m"].values())
    _require(len(tracks) == 3*n == len(counts) and math.isfinite(stamp)
             and Counter(t["color"] for t in tracks) == Counter({c:n for c in COLORS})
             and len({t["object_id"] for t in tracks}) == len(tracks)
             and all(type(k) is int and 0 <= k <= 7 for k in counts), "incomplete prior inventory")
    slots, verified = [], {}
    for t in tracks:
        key, p, measured = t["object_id"], _point(t), t["measured_at_s"]
        _require(isinstance(key, str) and key and math.isfinite(measured)
                 and all(math.dist(p, s["xyz_mm"]) > 2*tol for s in slots), "ambiguous prior inventory")
        proof = t.get("verified_red")
        if t["color"] == "red" and proof and "xyz_mm" in proof and "observed_at_s" in proof:
            red = _point(dict(color="red", xyz_mm=proof["xyz_mm"]))
            if math.isfinite(proof["observed_at_s"]) and math.dist(red, p) <= tol:
                verified[key] = dict(xyz_mm=red, observed_at_s=proof["observed_at_s"])
        slots.append(dict(object_id=key, color=t["color"], xyz_mm=p, measured_at_s=measured,
                          visible=False, evidence="held_obstacle"))
    held = []
    for item in [*original.get("held_conflicts", ()), *holds]:
        _require(item["region"] and math.isfinite(item["observed_at_s"]), "invalid prior conflict")
        conflict = dict(region=item["region"], color=item["color"], xyz_mm=_point(item),
                        observed_at_s=item["observed_at_s"])
        if "site" in item:
            conflict["site"] = item["site"]
        if conflict not in held:
            held.append(conflict)
    inventory = dict(scope="archived_obstacle_map", status="in_progress", observed_at_s=stamp,
                     counts={c:0 for c in COLORS}, tracks=slots, held_slots=[s["object_id"] for s in slots],
                     observations_per_position=[0]*len(slots), tolerance_mm=tol)
    return dict(inventory=inventory, holds=held, motion_authorized=False, entry_authorized=False,
                evidence=dict(prior_hits=list(counts), verified_red=verified))


def _binding_receipt(root, pre, manifest, records, events):
    return dict(session=root.name, rig_sha256=manifest["rig_sha256"], preflight_sha256=_digest(pre),
                manifest_sha256=_digest(manifest), rdk_sha256=_digest(records),
                handoff_sha256=_digest(events), segment=records[-1]["segment"],
                attempt=events[-3 if events[-1]["state"] == "MANUAL_REPORTED" else -1]["attempt"])


def write_checkpoint(root, layout, registration, state):
    """Call after require_stopped and logging HUMAN_TAKEOVER. Do not save a pending release."""
    try:
        root = Path(root).resolve(strict=True)
        _require(state.pending is None and state.conflict is None, "pending placement or conflict")
        pre, manifest = _binding(root, layout, registration)
        records, events = _stopped(root, closed=False)
        candidate = _candidate(layout, state.inventory, state.holds)
        candidate["evidence"].update(_binding_receipt(root, pre, manifest, records, events))
        path = root / "checkpoint.json"
        write_json(path, dict(schema=_SCHEMA, candidate=candidate, sha256=_digest(candidate)), replace=True)
        return path
    except _ERRORS as exc:
        raise ValueError(f"Cannot save Stack9 checkpoint: {exc}") from exc


def invalidate_checkpoint(root):
    """Keep a tombstone so a superseded checkpoint cannot fall back to the legacy reader."""
    path = Path(root) / "checkpoint.json"
    if path.exists():
        try:
            write_json(path, dict(schema=_SCHEMA, invalidated=True), replace=True)
        except _ERRORS as exc:
            raise ValueError(f"Cannot invalidate Stack9 checkpoint: {exc}") from exc


def _legacy(root, layout, pre, records, events):
    """Import an old clean Home cancellation before the first RESUME only.

    Require independent command, camera and takeover records. A later failed
    review may add unresolved positives, never clear a preceding hold.
    """
    _require(pre["source"] == "live_rgb_multiview" and pre["preflight_passed"] is True
             and pre["camera_stable"] is True and pre["inventory_evidence"]["scope"] == "stationary_inventory_window"
             and [e["state"] for e in events] == ["HUMAN_TAKEOVER", "DONE"]*(len(events)//2)+["HUMAN_TAKEOVER"]
             and not any(e["kind"] == "station-resume" for e in records),
             "legacy replay, incomplete startup, or unsupported continuation")
    cmd = _read(root, "command_result.json")
    motion = _read(root, "motion-result.json")
    _require(all(cmd[k] == v for k,v in motion.items()) and cmd["goal_confirmed"] is False
             and motion["rdk_segment"] == records[-1]["segment"] and motion["complete"] is False
             and motion["status"] == "STOP_CONFIRMED" and motion["clean_handoff_stop"] is True
             and motion["exit_code"] == 0 and motion["phase"] == "HANDOFF_STOP"
             and not any(motion.get(k) for k in ("controller_status_before_stop", "following_fault",
                                               "lateral_fault", "orientation_fault")),
             "unverified legacy stop")
    parts = len(records)//4 - 2
    _require(parts == len(motion["verified_placements"])+1, "unresolved transfer count")
    commands = []
    for i in range(1, parts+1):
        step = _read(root, f"station_{i:02d}/work/motion-result.json")
        matches = list(root.glob(f"move_{i:02d}_*"))
        _require(len(matches) == 1 and step["rdk_segment"] == i+2 and step["status"] == "STOP_CONFIRMED"
                 and step["exit_code"] == 0, "unverified work segment")
        move, = matches
        commands.extend(step["acknowledged"])
        plan = _read(root, move.name+"/planned.json")
        result = _read(root, move.name+"/command_result.json")
        _require(plan["registration"] == pre["registration"]
                 and plan["move"]["site"] == step["requested_site"] == result["requested_site"]
                 and plan["move"]["layer"] == step["layer"] == result["layer"],
                 "different planned and recorded work")
        if i == parts:
            _require(step["clean_handoff_stop"] is True and step["complete"] is result["complete"] is False
                     and step["acknowledged"] in ([], ["START"]) and result["status"] == "STOP_CONFIRMED",
                     "interrupted transfer might have handled a cube")
        else:
            placement = motion["verified_placements"][i-1]
            seen = _read(root, move.name+"/camera_result.json")
            check = seen["camera_check"]
            io = [x for x in step["acknowledged"] if x in ("OPEN","CLOSE")]
            _require(step["complete"] is result["complete"] is True and seen["placement_seen"] is True
                     and io == ["OPEN","CLOSE","OPEN"] and result["status"] == "returned_station_home"
                     and check["valid"] is True and placement["part"] == i
                     and all(placement[k] == check["evidence"][k] for k in ("site","layer"))
                     and all(placement[k] == plan["move"][k] for k in ("site","color","layer","object_id")),
                     "missing camera confirmation for a completed transfer")
    _require(commands == motion["acknowledged"], "inconsistent legacy transfer record")
    latest = None
    holds = []
    for index, event in enumerate(events[1::2], start=1):
        folder = f"review_{index:02d}"
        report = _read(root, folder+"/preflight.json")
        _require(report["after_monotonic_s"] == event["cutoff"] and not report.get("pending_placement")
                 and events[2*index]["attempt"] == index+1
                 and events[2*index]["stop_location"] == "station Home",
                 "unresolved placement or mismatched review")
        if "inventory_evidence" in report:
            _require(report["source"] == "live_takeover" and report["registration"] == pre["registration"]
                     and report["stack_layout"] == layout and report["inventory_evidence"]["tracks"] == report["tracks"]
                     and report["observed_at_s"] == report["inventory_evidence"]["observed_at_s"]
                     and event["cutoff"] < report["inventory_evidence"]["first_exposure_s"] < report["observed_at_s"]
                     and report["observed_at_s"] <= events[2*index]["monotonic_s"],
                     "mismatched stopped map")
            latest, name = report["inventory_evidence"], folder
            holds.extend(latest.get("held_conflicts", ()))
        else:
            _require(report["preflight_passed"] is False and report["pending_placement"] is None,
                     "ambiguous failed review")
            holds.extend(report["held_conflicts"])
    _require(latest is not None, "no independently reviewed legacy map")
    _require([(t["object_id"], t["color"]) for t in latest["tracks"]] ==
             [(t["object_id"], t["color"]) for t in pre["inventory_evidence"]["tracks"]],
             "review slots differ from the initialized map")
    candidate = _candidate(layout, latest, holds)
    candidate["evidence"]["legacy_review"] = name
    _check_measurements(root, layout, latest, candidate["holds"])
    return candidate


def _check_release_history(root, layout, pre, motion, inventory, holds, final_commands):
    """Rebuild the map at departure. Earlier moves change slots, not the initial exposure window."""
    from .stack9_incremental import record_placed

    original = pre["inventory_evidence"]
    _require(original["scope"] == "stationary_inventory_window"
             and original["tracks"] == pre["tracks"], "missing original camera inventory")
    prior = deepcopy(original)
    measured = []
    operations = []
    for i, placement in enumerate(motion["verified_placements"], start=1):
        work = _read(root, f"station_{i:02d}/work/motion-result.json")
        paths = list(root.glob(f"move_{i:02d}_*"))
        _require(len(paths) == 1, "ambiguous prior transfer")
        prefix = paths[0].name + "/"
        task = _read(root, prefix+"home_task.json")
        move = task["move"]
        camera = _read(root, prefix+"camera_result.json")
        proof = camera["camera_check"]["evidence"]
        _require(work["complete"] is True and work["status"] == "STOP_CONFIRMED"
                 and work["rdk_segment"] == i+2 and placement["part"] == task["number"] == i
                 and task["inventory"] == prior and camera["placement_seen"] is True
                 and camera["camera_check"]["valid"] is True and proof["scope"] == "placement"
                 and proof["site"] == move["site"] and proof["layer"] == move["layer"]
                 and all(move[k] == placement[k] for k in ("site","layer","object_id","color"))
                 and [op for op in work["acknowledged"] if op in ("OPEN","CLOSE")] == ["OPEN","CLOSE","OPEN"],
                 "unconfirmed earlier transfer")
        operations.extend(work["acknowledged"])
        target = proof["measured_roles"][-1]
        stamp = camera["scene"]["observed_at_s"]
        measured.append(dict(target, observed_at_s=stamp))
        record_placed(prior, move, target, stamp, 1000*min(layout["observation_tolerance_m"].values()))
    _require(prior == inventory and motion["acknowledged"] == operations + final_commands,
             "pending map or operation history differs from verified transfers")
    _check_measurements(root, layout, original, holds + measured)


def _pending_release(root, layout, pre, records, events):
    """Recover only the *question* after a released cube and stopped return to Home.

    The original map still accounts for the cube at its source. Only fresh
    stopped observations in the new session may move that slot to the site.
    """
    manual = _read(root, "manual-result.json")
    motion = _read(root, "motion-result.json")
    cmd = _read(root, "command_result.json")
    number = len(records)//4 - 2
    _require(pre["source"] == "live_rgb_multiview" and pre["preflight_passed"] is True
             and pre["camera_stable"] is True and all(e["kind"] == "station-task" for e in records[8:])
             and motion["route"] == "station-home" and motion["start_confirmed"] is True
             and number == motion["transfer_number"] == len(motion["verified_placements"]) + 1
             and all(cmd[k] == v for k,v in motion.items()) and cmd["goal_confirmed"] is False
             and motion["phase"] == "HANDOFF_STOP" and motion["clean_handoff_stop"] is True
             and motion["complete"] is False and motion["status"] == "STOP_CONFIRMED"
             and motion["exit_code"] == 0 and manual["status"] == "MANUAL_REPORTED"
             and manual["done_at_s"] == events[-2]["cutoff"] and events[-2]["manual_fallback"] is True
             and all(manual[k] is False for k in ("complete", "motion_authorized",
                                                  "entry_authorized", "placement_verified")),
             "cannot reconcile reported placement with stopped run")
    home = layout["observation_home_base_m"]
    step = _read(root, f"station_{number:02d}/work/motion-result.json")
    _require(step["rdk_segment"] == records[-1]["segment"] and step["transfer_number"] == number
             and step["status"] == "STOP_CONFIRMED" and step["exit_code"] == 0 and step["complete"] is True
             and step["station_phase"] == "return" and step["station_home_sample"]
             and step["station_home_sample"] == motion["station_home_sample"]
             and step["return_command_m_xyzw"] == home["position"] + home["rotation"]
             and not any(step.get(k) or motion.get(k) for k in ("controller_status_before_stop",
                         "following_fault", "lateral_fault", "orientation_fault"))
             and [op for op in step["acknowledged"] if op in ("OPEN","CLOSE")] == ["OPEN","CLOSE","OPEN"],
             "missing release or clean return to station Home")
    folders = list(root.glob(f"move_{number:02d}_*"))
    _require(len(folders) == 1, "ambiguous reported transfer")
    prefix = folders[0].name + "/"
    task = _read(root, prefix+"home_task.json")
    plan = _read(root, prefix+"planned.json")
    result = _read(root, prefix+"command_result.json")
    camera = _read(root, prefix+"camera_result.json")
    pick = task["check"]["evidence"]
    proof = camera["camera_check"]["evidence"]
    move = task["move"]
    site, layer, color = move["site"], move["layer"], move["color"]
    _require(task["number"] == number and task["origin"] == "station_home"
             and task["scene_policy"] == "home_to_home" and task["motion_authorized"] is False
             and task["check"]["valid"] is True and pick["scope"] == "pick"
             and pick["stable_cohorts"] == pick["required_cohorts"] == 7
             and pick["last_exposure_s"] == task["exposure_s"] <= task["committed_at_s"] <= records[-4]["monotonic_s"]
             and plan["registration"] == pre["registration"] and plan["move"] == move
             and plan["path"] == task["path"] and result["complete"] is True
             and result["status"] == "returned_station_home" and camera["placement_seen"] is False
             and camera["camera_check"]["valid"] is False and proof["scope"] == "placement"
             and records[-4]["monotonic_s"] < camera["after_transfer_monotonic_s"]
                 < proof["last_exposure_s"] <= events[0]["monotonic_s"]
             and all(pick[k] == proof[k] for k in ("source_id","source_color","site","layer"))
             and proof["source_id"] == task["source_id"] == move["object_id"]
             and site in {s["id"] for s in layout["sites"]}
             and site == task["site"] == step["requested_site"] == result["requested_site"] == proof["site"]
             and layer == task["layer"] == step["layer"] == result["layer"] == proof["layer"]
             and type(layer) is int and layer in (1,2,3) and color == COLORS[layer-1] == proof["source_color"],
             "pending release does not match the committed task")
    held = list(manual["held_conflicts"])
    for index, done in enumerate(events[1:-1:2], start=1):
        takeover = events[2*index-2]
        report = _read(root, f"review_{index:02d}/preflight.json")
        feedback = takeover.get("placement_feedback")
        _require(takeover["attempt"] == index and takeover["stop_location"] == "station Home"
                 and (not feedback or all(feedback[k] == move[k] for k in ("site","layer","color")))
                 and takeover["monotonic_s"] <= done["cutoff"] <= done["monotonic_s"]
                 and report["after_monotonic_s"] == done["cutoff"]
                 and report["preflight_passed"] is False and report["pending_placement"] == move,
                 "inconsistent review of unresolved release")
        held.extend(report["held_conflicts"])
    inventory = task["inventory"]
    candidate = _candidate(layout, inventory, held)
    source = [1000*x for x in move["source_center_ots_m"]]
    _require(len(source) == 3 and len(move["place_center_ots_m"]) == 3
             and all(math.isfinite(x) for x in source + move["place_center_ots_m"])
             and sum(t["color"] == color and math.dist(t["xyz_mm"], source)
                     <= candidate["inventory"]["tolerance_mm"] for t in inventory["tracks"]) == 1,
             "pending source is not uniquely accounted for")
    _check_release_history(root, layout, pre, motion, inventory, candidate["holds"], step["acknowledged"])
    candidate["pending"] = {k:move[k] for k in ("site","layer","color","object_id",
                                               "source_center_ots_m","place_center_ots_m")}
    return candidate


def _check_measurements(root, layout, inventory, holds):
    """Match old positions and retained positives to their logged physical exposures."""
    from .stack9_scene import match_observed_positions

    wanted = {}
    hits = Counter()
    window = []
    tolerance = 1000*min(layout["observation_tolerance_m"].values())
    for t in inventory["tracks"]:
        wanted.setdefault(t["measured_at_s"], []).append((t, t["measured_handle"]))
    for h in holds:
        wanted.setdefault(h["observed_at_s"], []).append((h, None))
    with _file(root, "tracks.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            stamp = row["observed_at_s"]
            within = inventory["first_exposure_s"] <= stamp <= inventory["observed_at_s"]
            if not within and stamp not in wanted:
                continue
            _require(row["frame_id"] == layout["frame"] and row["calibration_id"] == layout["calibration_id"],
                     "legacy camera frame changed")
            if within:
                matched = match_observed_positions(inventory, row, tolerance)
                _require(matched is not None, "unmatched prior observation")
                hits.update(matched)
                window.append(stamp)
            for item, handle in wanted.pop(stamp, ()):
                _require(any(t["color"] == item["color"] and t["xyz_mm"] == item["xyz_mm"]
                             and (handle is None or t["object_id"] == handle) for t in row["tracks"]),
                         "position absent from the original camera record")
            if not wanted and stamp >= inventory["observed_at_s"]:
                break
    _require(not wanted and len(window) == 7 and window == sorted(set(window))
             and window[0] == inventory["first_exposure_s"] and window[-1] == inventory["observed_at_s"]
             and inventory["observations_per_position"] == [hits[i] for i in range(len(inventory["tracks"]))],
             "missing or inconsistent prior camera exposures")


def load_checkpoint(path, layout, registration, *, rig_path=None):
    """Always reconstruct a non-authorizing, session-local obstacle hypothesis."""
    try:
        root = Path(path).resolve(strict=True)
        pre, manifest = _binding(root, layout, registration, rig_path)
        records, events = _stopped(root, closed=True)
        receipt = _binding_receipt(root, pre, manifest, records, events)
        if events[-1]["state"] == "MANUAL_REPORTED":
            result = _pending_release(root, layout, pre, records, events)
            result["evidence"].update(receipt)
        elif (root / "checkpoint.json").exists():
            saved = _read(root, "checkpoint.json")
            _require(saved["schema"] == _SCHEMA and not saved.get("invalidated"), "superseded review")
            data = saved["candidate"]
            _require(saved["sha256"] == _digest(data)
                     and all(data["evidence"][k] == v for k,v in receipt.items()),
                     "snapshot or logs changed since the stopped handoff")
            result = _candidate(layout, data["inventory"], data["holds"])
            result["evidence"].update(receipt, prior_hits=data["evidence"]["prior_hits"],
                                      verified_red=data["evidence"]["verified_red"])
        else:
            _require("holosync/stack9_checkpoint.py" not in manifest["source_sha256"],
                     "missing snapshot in a checkpoint-capable run")
            result = _legacy(root, layout, pre, records, events)
            result["evidence"].update(receipt)
        result["source"] = str(root)
        return result
    except _ERRORS as exc:
        raise ValueError(f"Missing or invalid Stack9 checkpoint: {exc}") from exc
