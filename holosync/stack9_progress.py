"""Rebuild an interrupted camera-only prefix before the first human turn.

Progress files are cross-checks, never grants. Require the stopped controller
receipts, replay the placement windows, and export only an archived candidate
for the next independent live Home check.
"""
import json
from pathlib import Path

from .stack9_base_recheck import load_base_recheck, recheck_bases
from .stack9_checkpoint import (_ERRORS, _binding, _candidate, _events, _file, _read,
                                _require, _takeover_clock)
from .stack9_collaboration import _columns_now
from .stack9_home_task import optical_evidence
from .stack9_incremental import record_placed
from .stack9_layer_review import nominal_red_receipt
from .stack9_nominal import BIAS, PROFILE, RED_QR_MM, SITES, SURVEY, validate_nominal_move
from .stack9_reviewed_layout import reviewed_layout
from .stack9_scene import StationaryScene
from .station_init import DEFAULT_STATION, read_json


def _segments(root, placements):
    """Only successful stationary returns plus at most one failed empty approach."""
    records = _events(root, "rdk-link.jsonl")
    closed = records.pop()
    extra = len(records) - 4 * (placements + 2)
    _require(extra in (0, 4) and closed["event"] == "closed"
             and closed["segment"] == records[-1]["segment"]
             and closed["kind"] == "station-task"
             and all(r["local_pid"] == closed["local_pid"] for r in records),
             "unclosed or extra control sessions")
    interrupted = extra == 4
    work = {p.parent.parent.name for p in root.glob("station_*/work/motion-result.json")}
    logs = {p.parent.parent.name for p in root.glob("station_*/work/motion-console.log")}
    _require(work == logs == {f"station_{n:02d}" for n in range(1, placements+1+int(interrupted))},
             "inconsistent number of station transfers")
    _require(closed["process_exit_code"] == (2 if interrupted else 0)
             and closed["bye"] is (not interrupted), "unexpected shutdown receipt")
    for i in range(0, len(records), 4):
        group = records[i:i+4]
        kind = {0:"station-start", 4:"station-open"}.get(i, "station-task")
        failed = interrupted and i == len(records)-4
        _require([r["event"] for r in group] == ["opening", "begin", "end", "receipt"]
                 and all(r["segment"] == i//4+1 and r["kind"] == kind for r in group)
                 and group[2]["status"] == "STOP_CONFIRMED"
                 and group[2]["exit_code"] == (2 if failed else 0)
                 and group[3]["verified"] is (not failed), "invalid stop chain")
    return records, interrupted


def _capture_rows(root):
    """Reproduce the compact exposure delivered to StationaryScene by the IPC reader."""
    captures = {}
    with _file(root,"tracks.jsonl").open(encoding="utf8") as stream:
        for row in map(json.loads,stream):
            tracks = []
            for t in row["tracks"]:
                item = dict(object_id=t["object_id"], color=t["color"], xyz_mm=t["xyz_mm"],
                            **optical_evidence(t))
                if "quality_decision" in item and "fusion_health" in t:
                    item["fusion_health"] = t["fusion_health"]
                tracks.append(item)
            stamp = row["observed_at_s"]
            _require(not captures or stamp > next(reversed(captures)), "unordered capture times")
            captures[stamp] = dict(row, tracks=tracks)
    return captures


def _initial_scene(layout, manifest, captures, stamp):
    scene = StationaryScene(layout, max_age_s=manifest["config"]["fusion"]["scene_max_age_s"])
    _require(stamp in captures, "missing inventory exposure")
    for t in [t for t in captures if t <= stamp][-scene.recent.maxlen:]:
        scene.add(captures[t])
    raw = scene.stationary_inventory(now=stamp)
    _require(raw is not None, "missing stationary inventory evidence")
    return raw, list(scene.recent)


def _empty_tail(root, part, motion, inventory, levels):
    work = f"station_{part:02d}/work"
    step = _read(root, work+"/motion-result.json")
    site = step["requested_site"]
    _require(site in SITES and levels[site] == 1 and step["layer"] == 2
             and step["transfer_number"] == part and step["rdk_segment"] == part+2
             and step["rdk_segment_kind"] == "station-task" and step["complete"] is False
             and step["status"] == "STOP_CONFIRMED" and step["exit_code"] == 2
             and step["stop_reason"] in ("PK ERROR route_start_mismatch", "PK ERROR speed_limit",
                                          "PK ERROR heartbeat_timeout")
             and not any(step.get(k) for k in ("controller_status_before_stop", "stop_diagnostic",
                                               "following_fault","lateral_fault","orientation_fault"))
             and all(motion.get(k) == v for k,v in step.items() if k != "acknowledged"),
             "not a confirmed stop before the next pick")
    task = _read(root, f"move_{part:02d}_{site}_green/home_task.json")
    _require(task["number"] == part and task["origin"] == "station_home"
             and task["inventory"] == inventory and task["site"] == task["move"]["site"] == site
             and task["layer"] == 2 and task["move"]["color"] == "green",
             "pending step does not match the last confirmed inventory")
    requests = [s.split()[1] for s in _file(root, work+"/motion-console.log").read_text(
        encoding="utf8").splitlines() if s.startswith("REQUEST ")]
    _require((not requests and not step["acknowledged"] and not step["start_confirmed"]) or
             (requests in (["JOIN_WORK","POWER","OPEN","STACK_UP"],
                           ["JOIN_WORK","POWER","OPEN","STACK_UP","STACK_ACROSS"])
              and step["acknowledged"] == ["START","POWER","OPEN","STACK_UP"]),
             "descent, gripper closure or uncertain approach")
    return step["acknowledged"]


def _confirm_placement(root, directory, task, record, receipt, geometry, layout, inventory,
                       manifest, captures):
    """Replay only the original seven post-Home exposures. No camera access."""
    camera = _read(root, directory+"/camera_result.json")
    after = camera["after_transfer_monotonic_s"]
    proof = camera["camera_check"]["evidence"]
    move = task["move"]
    site, layer, color = move["site"], move["layer"], move["color"]
    stamp = record["observed_at_s"]
    windows = proof["window_observations"]
    cohort = [t for t in captures if t <= stamp][-7:]
    _require(camera["placement_seen"] is True and camera["camera_check"]["valid"] is True
             and proof["scope"] == "placement" and record["source"] == "camera"
             and record["event"] == "placement_verified"
             and record["entry_authorized"] is False and record["motion_authorized"] is False
             and (proof["site"],proof["layer"],proof["source_color"],proof["source_id"]) ==
                 (site,layer,color,move["object_id"])
             and len(windows) == proof["required_cohorts"] == proof["stable_cohorts"] == 7
             and [r["observed_at_s"] for r in windows] == cohort
             and _takeover_clock(receipt) <= after < windows[0]["observed_at_s"]
             and windows[-1]["observed_at_s"] == proof["last_exposure_s"] == stamp
             and stamp == camera["scene"]["observed_at_s"] <= proof["checked_at_s"] <= record["monotonic_s"],
             "placement lacks fresh post-Home evidence")
    view = reviewed_layout(layout, inventory.get("layer_reviews", {}))
    validate_nominal_move(view, move)
    scene = StationaryScene(view, max_age_s=manifest["config"]["fusion"]["scene_max_age_s"])
    for frame in windows:
        scene.add(captures[frame["observed_at_s"]])
    observation, check = scene.local_inspection(geometry, move, placed=True,
                                               now=proof["checked_at_s"], newer_than=after)
    _require(check["valid"] and observation["observed_at_s"] == stamp, "placement replay failed")
    measured = check["evidence"]["measured_roles"][-1]
    _require(all(measured[k] == proof["measured_roles"][-1][k] for k in ("object_id","color","xyz_mm")),
             "changed camera measurement")
    if layer == 1:
        red = nominal_red_receipt(view, geometry, inventory, move, check, after=after)
        _require(red and red == camera["measured_layer"], "unverified red placement")
        inventory.setdefault("layer_reviews", {})[site] = red
    record_placed(inventory, move, measured, stamp, 1000*min(layout["observation_tolerance_m"].values()))


def _load(root, layout, registration, rig_path, visited):
    from tools.rizon_station_route import poses
    from tools.stack9_station_task import verified_task_home

    _require(root not in visited and len(visited) < 5, "cyclic or invalid progress history")
    visited.add(root)
    pre, manifest = _binding(root, layout, registration, rig_path)
    parent = pre.get("base_recheck_source")
    has_progress = (root/"progress.json").exists()
    per_move = list(root.glob("move_*/progress.json"))
    if not parent and not has_progress and not per_move:
        original = load_base_recheck(root, layout, registration, rig_path=rig_path)
        if len(visited) == 1:
            return original
        # A prior run inherited by a later checkpoint also needs its placement exposures.
    _require(pre["source"] == "live_rgb_multiview" and pre["preflight_passed"] is True
             and pre["camera_stable"] is True and not (root/"takeover.jsonl").exists()
             and _read(root,"nominal_policy.json") == dict(
                 profile=PROFILE, registration=SURVEY, red_qr_mm=list(map(list,RED_QR_MM)),
                 bias_qr_mm=list(BIAS), first_blue="S4", motion_authorized=False),
             "expected an uninterrupted nominal camera run")
    history = _read(root, "collaboration-result.json")
    events = _events(root, "collaboration.jsonl")
    archived = pre["inventory_evidence"]
    captures = _capture_rows(root)
    inventory, windows = _initial_scene(layout,manifest,captures,archived["observed_at_s"])
    levels = dict.fromkeys(SITES, 0)
    releases = []
    if parent:
        path = Path(parent)
        _require(path.parent == root.parent and path.name.startswith("pick_")
                 and path.resolve(strict=True).parent == root.parent, "invalid parent session")
        saved = _load(path.resolve(),layout,registration,rig_path,visited)
        proof = events.pop(0)
        _require(proof["event"] == "bases_rechecked" and proof["source"] == parent
                 and proof["levels"] == pre["rechecked_layers"] == saved["levels"]
                 and proof["observed_at_s"] == inventory["observed_at_s"]
                 and proof["entry_authorized"] is False and proof["motion_authorized"] is False,
                 "missing inherited placement evidence")
        anchored = "resume_observations" in archived or any(t.get("verified_red") for t in archived["tracks"])
        options = dict(windows=windows) if anchored else {}
        _, inventory = recheck_bases(layout,saved,inventory,**options)
        levels.update(saved["levels"])
        releases.extend(saved["releases"])
    _require(archived == inventory, "inventory differs from original camera window")
    _require(history["verified_placements"] == releases + events and not history["operator_turns"]
             and not history["recovery"] and not history["task_complete"]
             and pre["plan"]["site_prefix_layers"] == levels
             and events and 4 <= len(releases) + len(events) <= 7, "invalid camera placement history")
    motion = _read(root, "motion-result.json")
    verified = motion["verified_placements"]
    _require(len(verified) == len(events)
             and _read(root,"command_result.json") == dict(motion,goal_confirmed=False),
             "inconsistent station results")
    records, interrupted = _segments(root,len(events))
    _require(_takeover_clock(records[7]) < inventory["first_exposure_s"]
             and inventory["observed_at_s"] <= _takeover_clock(records[8]),
             "inventory not captured at stopped Home")
    geometry = read_json(DEFAULT_STATION)["robot"]["gripper_geometry"]
    actions = []
    files = []
    for i, (release, item) in enumerate(zip(events,verified,strict=True),1):
        site, color = release["site"], release["color"]
        layer = 1 if len(releases)<4 else 2
        _require(site in SITES and levels[site]+1 == layer
                 and color == ("red" if layer==1 else "green"), "duplicate or out-of-order placement")
        directory = f"move_{i:02d}_{site}_{color}"
        task = _read(root, directory+"/home_task.json")
        step = _read(root,f"station_{i:02d}/work/motion-result.json")
        move = task["move"]
        _require(task["origin"] == "station_home" and task["number"] == i
                 and task["site"] == site and task["layer"] == layer
                 and task["inventory"] == inventory and task["check"]["valid"] is True
                 and (move["site"],move["color"],move["layer"]) == (site,color,layer)
                 and item == dict(part=i,site=site,layer=layer,color=color,object_id=move["object_id"])
                 and step["requested_site"] == site and step["layer"] == layer
                 and step["transfer_number"] == i and step["rdk_segment"] == i+2
                 and step["rdk_segment_kind"] == "station-task" and verified_task_home(step,poses(stack9=True))
                 and _read(root,directory+"/command_result.json") == dict(
                     complete=True,status="returned_station_home",requested_site=site,layer=layer),
                 "missing placement or return to Home")
        _confirm_placement(root,directory,task,release,records[4*i+7],geometry,layout,inventory,
                           manifest,captures)
        levels[site] = layer
        actions.extend(step["acknowledged"])
        releases.append(release)
        progress = root/directory/"progress.json"
        if progress.exists():
            latest = _read(root,directory+"/progress.json")
            _require(latest["schema"] == "stack9.progress.v1" and latest["part"] == i
                     and latest["inventory"] == inventory and latest["releases"] == releases
                     and latest["levels"] == levels and latest["observed_at_s"] == release["observed_at_s"]
                     and latest["motion_authorized"] is False and latest["entry_authorized"] is False,
                     "progress disagrees with replayed camera evidence")
            files.append(progress)
        elif has_progress and len(releases)>=4:
            raise ValueError("Missing placement progress file")
    if has_progress or per_move:
        _require(has_progress and files and set(files)==set(per_move)
                 and latest == _read(root, "progress.json"), "inconsistent progress files")
    if interrupted:
        actions.extend(_empty_tail(root,len(events)+1,motion,inventory,levels))
    else:
        status = motion["status"]
        _require(has_progress and motion["complete"] is False and
                 ((status == "NOT_STARTED" and motion["transfer_number"] == len(events)+1) or
                  (status == "STOP_CONFIRMED" and motion["exit_code"] == 0
                   and motion["clean_handoff_stop"] is True and motion["phase"] == "HANDOFF_STOP"
                   and motion["station_home_sample"] == step["station_home_sample"]
                   and motion["home_joint_sample"] == step["home_joint_sample"])),
                 "missing stopped Home progress")
    _require(motion["acknowledged"] == actions, "unexpected additional commands")
    shared = _read(root,"shared-state.json")["stack9"]
    reviews = inventory["layer_reviews"]
    candidate = _candidate(layout,inventory,[])
    columns, measured_levels = _columns_now(reviewed_layout(layout,reviews),inventory)
    _require(shared["status"] == "STOPPED" and not shared["held_conflicts"] and not candidate["holds"]
             and shared["entry_authorized"] is False and shared["motion_authorized"] is False
             and shared["calibration_id"] == layout["calibration_id"]
             and shared["site_prefix_layers"] == levels and shared["layer_reviews"] == reviews
             and set(reviews) == set(SITES) and all(r["source"]=="camera" for r in reviews.values())
             and measured_levels == levels,
             "unresolved or inconsistent stack evidence")
    result = dict(source=str(root), prior=candidate["inventory"], reviews=reviews,
                  levels=levels, releases=releases)
    if inventory.get("resume_observations"):
        result["confirmed_columns"] = columns
    return result


def load_progress(path, layout, registration, *, rig_path):
    """No hardware or live state. Call recheck_bases with fresh exposures before planning."""
    try:
        return _load(Path(path).resolve(strict=True),layout,registration,rig_path,set())
    except _ERRORS as exc:
        raise ValueError(f"Invalid camera placement record: {exc}") from exc
