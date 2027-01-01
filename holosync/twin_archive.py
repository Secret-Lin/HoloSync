"""Read pre-action Stack9 observations for offline collision replay.

The inputs to a prediction are independent of the outcome. A completed camera
check proves placement, not freedom from contact. No running device is queried.
"""
from hashlib import sha256
from itertools import permutations
import json
import math
from pathlib import Path

import numpy as np

from .rgb_stack9 import COLORS, load_layout, site_count
from .rizon_s1_archive import load_s1_candidate
from .spatial import RigidTransform
from .stack9_column import ColumnRules
from .twin_inventory import require_inventory, require_sites


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "artifacts/rgb_stack9"
LAYOUT = ROOT / "configs/rgb_stack9.station01.json"
LAYOUT12 = ROOT / "configs/rgb_stack12.station01.json"
LAYOUT12_INSET = ROOT / "configs/rgb_stack12.inset.station01.json"
LAYOUT12_CORNERS = ROOT / "configs/rgb_stack12.corners.station01.json"
LAYOUT12_QR = ROOT / "configs/rgb_stack12.qr.station01.json"
LAYOUT12_BETWEEN_TAGS = ROOT / "configs/rgb_stack12.between_tags.reregistered.station01.json"
# Only offline replay may accept the superseded, pinned dual-QR layout.
QR_ARCHIVE = ARCHIVE / "qr_refresh_20261215_2336/previous/rgb_stack12.qr.station01.json"
QR_ARCHIVE_SHA256 = "33ae886f3f1459f869c4537e2e1fa5820723ffba44b01ae25368c7986aee2850"
CONTACT_SESSION = "pick_20261214_192136_064189"
_KEYS = ("world", "serial", "elements_tool", "tool_id", "handeye_source_sha256",
         "evidence_sha256", "correction_ots_mm")


def _read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _label(step):
    # Never infer success from a stopped batch, a gripper command, or the next run.
    command = step / "command_result.json"
    result = _read(command) if command.is_file() else {}
    camera = step / "camera_result.json"
    if result.get("complete") is True:
        if camera.is_file() and _read(camera).get("placement_seen") is True:
            return "placement_confirmed"
        return "returned_unconfirmed"
    if result.get("stop_reason") == "PK ERROR wrench_limit":
        if step.parent.name == CONTACT_SESSION and step.name == "move_01_S2_red":
            return "contact_reported"  # Operator report plus side-camera review.
        return "wrench_unverified"
    return None


def audit_archives(root=ARCHIVE):
    """Account for every planned action, including aborted or incomplete ones."""
    result = []
    root = Path(root)
    plans = list(root.glob("pick_*/move_*/planned.json"))
    plans.extend(root.glob("pick_*/resume_*/move_*/planned.json"))
    for plan in sorted(plans):
        step = plan.parent
        command = step / "command_result.json"
        cmd = _read(command) if command.is_file() else {}
        label = _label(step)
        result.append(dict(session=step.parent.relative_to(root).as_posix(), part=int(step.name.split("_")[1]),
                           step=step.name, label=label,
                           excluded_reason=None if label else cmd.get("stop_reason", "No completion receipt")))
    return result


def _checkpoint(records, part, name):
    matches = [r for r in records if r.get("part", 1) == part and r["checkpoint"] == name
               and r["event"] == "matched" and r["observation"]["valid"] is True]
    if len(matches) != 1:
        raise ValueError(f"Missing or ambiguous pre-action checkpoint {name} for part {part}")
    observed = matches[0]["observation"]["evidence"]
    if "scene_policy" in observed and (observed["scene_policy"] != "home_to_home"
                                      or observed.get("scope") != "home_task_frozen"):
        raise ValueError(f"Invalid frozen Home evidence policy at {name}")
    if observed.get("scope") == "home_task_frozen":
        # A frozen descent requires the explicit whole-transfer policy. Older
        # transition-only archives must still supply a fresh descent window.
        allowed = ("power", "above_source", "down_to_source") if "scene_policy" in observed else (
            "power", "above_source")
        if (name not in allowed or not observed.get("home_task")
                or any(k in observed for k in ("window_observations", "tracks", "unassigned_obstacles"))
                or (observed.get("digital_twin", {}).get("recheck") or {}).get("unassigned") is not None):
            raise ValueError(f"Invalid frozen Home evidence at {name}")
        return observed
    age = observed["checked_at_s"] - observed["last_exposure_s"]
    if (not 0 <= age <= observed["max_age_ms"] / 1000
            or observed["stable_cohorts"] < observed["required_cohorts"]):
        raise ValueError(f"Stale or insufficient observations at {name}")
    return observed


def cube_role(layout, move, color, pos):
    """Classify a measured OTS position in metres using the forecast's exact rules."""
    pos = np.asarray(pos,dtype=float)
    if pos.shape != (3,) or not np.isfinite(pos).all():
        raise ValueError("Bad camera coordinates")
    rules = ColumnRules(layout)
    tolerance = layout["observation_tolerance_m"]
    source = color == move["color"] and math.dist(move["source_center_ots_m"],pos) <= min(tolerance.values())
    for anchor in layout["sites"]:
        d = 1000*(pos - anchor["surface_center_xyz"])
        level = math.floor(float(d@rules.normal)/rules.side)
        if level in range(3) and rules.candidate(d,level,anchor["id"]):
            return source, anchor["id"], level+1
    return source, None, None


def snapshot_cubes(layout, base, move, observation, name, prior=None):
    """Preserve measured centers. Only a missing obstacle can use an older location."""
    if move["site"] not in require_sites(layout):
        raise ValueError("Unknown stack destination for the selected layout")
    side = layout["cube_side_m"]
    items = []
    for track in observation["tracks"]:
        pos = np.asarray(track["xyz_mm"], dtype=float) / 1000.
        color = track["color"]
        source,site,layer = cube_role(layout,move,color,pos)
        items.append(dict(id=track["object_id"], color=color, center_m=list(base.point(pos.tolist())),
                          visible=True, is_source=source,
                          site=site, layer=layer, origin=name, observed_at_s=observation["last_exposure_s"]))
    if len({i["id"] for i in items}) != len(items) or sum(i["is_source"] for i in items) != 1:
        raise ValueError("Ambiguous camera handles or unavailable live source")
    if prior is not None and len(items) < len(prior):
        # Local handles can change between checkpoints. Resolve occlusion by
        # same-color position, never by ID or a later observation. Reject
        # ambiguous or large apparent jumps rather than inventing a match.
        used = set()
        for item in items:
            matches = [i for i, prev in enumerate(prior)
                       if prev["color"] == item["color"]
                       and math.dist(prev["center_m"], item["center_m"]) < side / 2]
            if len(matches) != 1 or matches[0] in used:
                raise ValueError("Cannot identify missing inventory positions unambiguously")
            used.add(matches[0])
        for i, prev in enumerate(prior):
            if i not in used:
                if prev["is_source"]:
                    raise ValueError("Cannot substitute a historical pick source")
                items.append(dict(prev, visible=False, id="held:" + prev["id"]))
    require_inventory(layout, items)
    # Single-point site membership is never enough to exempt contact.
    # Require a unique, ordered column under the intended destination.
    rules = ColumnRules(layout)
    positions = []
    inv = base.inverse()
    for item in items:
        item["verified_support"] = False
    for level in range(1,move["layer"]):
        candidates = [item for item in items if item["site"] == move["site"] and item["layer"] == level]
        if (len(candidates)!=1 or candidates[0]["is_source"]
                or candidates[0]["color"] != layout["layers_bottom_to_top"][level-1]):
            break
        positions.append(1000*np.asarray(inv.point(candidates[0]["center_m"])))
        if level == move["layer"]-1:
            target = 1000*np.asarray(move["place_center_ots_m"])
            if "s4_trial" in move or "nominal_stack" in move:
                from .twin_s4 import predicted_center
                target = 1000*predicted_center(layout,move)
            candidates[0]["verified_support"] = bool(candidates[0]["visible"] and rules.chain(positions+[target])
                and all(rules.inside_registered(move["site"],p,i) for i,p in enumerate(positions+[target])))
    return items


def _session_layout(preflight):
    # Old captures predate layout logging and always used three sites. Never
    # infer a smaller task from a partially occluded four-site camera image.
    registration = preflight.get("registration") or {}
    four_sites = (registration.get("scope") == "stack12_supervised_experiment"
                  or len(registration.get("tag_ids", ())) == 4
                  or len(registration.get("site_surface_ots_m", ())) == 4)
    if "stack_layout" not in preflight:
        if four_sites:
            raise ValueError("Missing four-site stack layout in archive")
        return load_layout(LAYOUT)
    logged = preflight["stack_layout"]
    count = len(require_sites(logged))
    if four_sites and count != 4:
        raise ValueError("Four-site registration cannot use a three-site layout")
    if logged.get("layout_kind") == "surveyed_panels":
        from .stack9_station_profile import survey_for
        survey_for(logged)
        return logged
    # Four-site variants may share a calibration but not destination centers.
    paths = (LAYOUT,) if count == 3 else (
        LAYOUT12_CORNERS, LAYOUT12, LAYOUT12_INSET, LAYOUT12_QR, LAYOUT12_BETWEEN_TAGS)
    for path in paths:
        if path.is_file() and logged == load_layout(path):
            return logged
    if (count == 4 and logged.get("layout_kind") == "dual_qr" and QR_ARCHIVE.is_file()
            and sha256(QR_ARCHIVE.read_bytes()).hexdigest() == QR_ARCHIVE_SHA256
            and logged == load_layout(QR_ARCHIVE)):
        return logged
    raise ValueError("Archived stack layout does not match a registered layout")


def _replay_base(layout):
    """The original measured S1 is a base witness, not a new four-site destination."""
    if layout.get("layout_kind") == "surveyed_panels":
        from .stack9_station_profile import context
        from .station_init import DEFAULT_STATION, read_json
        state, registration = context(layout, read_json(DEFAULT_STATION)["robot"]["gripper_geometry"])
        return state[0], registration
    if site_count(layout) == 3:
        return load_s1_candidate(layout)
    original = load_layout(LAYOUT)
    keys = ("frame", "position_units", "world_reference_id", "station_id", "calibration_id",
            "cube_side_m", "table_normal_xyz", "layers_bottom_to_top", "observation_tolerance_m",
            "max_stack_offset_m")
    if any(layout[k] != original[k] for k in keys):
        raise ValueError("Archived sites and original S1 witness use different station geometry")
    base, registration = load_s1_candidate(original)
    if layout.get("layout_kind") == "dual_qr":
        registration = dict(registration, qr_reference=layout["layout_evidence"]["qr_reference"],
                            work_surface_offset_m=layout["work_surface_offset_m"])
    return base, dict(registration, scope="stack12_supervised_experiment", witness_layout=LAYOUT.name,
                      tag_ids=[s["tag_id"] for s in layout["sites"]],
                      site_surface_ots_m=[s["surface_center_xyz"] for s in layout["sites"]])


def _validate_four_site_target(layout, move, registration, records):
    # Tag IDs alone are ambiguous: the same physical tag supports a center
    # layout and a corner layout. Legacy center sessions predate this field.
    field = "site_surface_ots_m"
    if (layout.get("layout_kind") == "dual_qr" or any("tag_corner" in s or "qr_uv" in s for s in layout["sites"])
            or any(field in r for r in records)):
        if any(r.get(field) != registration[field] for r in records):
            raise ValueError("Archived site coordinates do not match the requested stack layout")
    if layout.get("layout_kind") == "dual_qr" and any(
            r.get(key) != registration[key] for r in records for key in ("qr_reference", "work_surface_offset_m")):
        raise ValueError("Archived QR registration or work surface differs")
    # Bind the planned destination itself to its measured site and level,
    # even if both registration records were copied from a different session.
    role = cube_role(layout, move, move["color"], move["place_center_ots_m"])
    if role[1:] != (move["site"], move["layer"]):
        raise ValueError("Archived destination is outside its site or layer")


def _resumed(folder):
    return folder.name.startswith("resume_") and folder.parent.name.startswith("pick_")


def _validated_resume(folder, preflight):
    """New-style resumed plans require their own freshly verified operator grant."""
    if not _resumed(folder) or preflight["source"] != "live_takeover":
        return False
    events = [json.loads(line) for line in (folder.parent / "takeover.jsonl").read_text(
        encoding="utf-8-sig").splitlines() if line]
    grants = [i for i, event in enumerate(events)
              if event.get("state") == "RESUME_VERIFIED" and event.get("folder") == folder.name]
    if len(grants) != 1 or grants[0] == 0:
        return False
    request = events[grants[0]-1]
    return (request.get("state") == "RESUME_REQUEST" and "cutoff" in request
            and request["cutoff"] == preflight.get("after_monotonic_s")
            and request["cutoff"] < events[grants[0]]["monotonic_s"])


def _segment_log(step, part, name):
    """The work segment owns its receipts. Never borrow a different part's log."""
    work = step.parent / f"station_{part:02d}" / "work"
    if work.is_dir() or (step / "home_task.json").is_file():
        if not (work / name).is_file():
            raise ValueError(f"Missing station work receipt {name} for part {part}")
        return work / name, True
    legacy = step.parent / name
    return (legacy if legacy.is_file() else step / name), False


def _home_obstacles(step, part, plan, layout, base, before, approach, down):
    """Reconstruct one committed Home scene and verify the recorded monitoring policy."""
    from .stack9_twin import CLEAR, _window, current_cubes

    if not (step / "home_task.json").is_file():
        raise ValueError("Missing Home task record for work segment")
    task = _read(step / "home_task.json")
    move, path = plan["move"], plan["path"]
    cutoff = task["committed_at_s"]
    if (task.get("number") != part or task.get("move") != move or task.get("path") != path
            or task.get("origin") not in ("station_home", "work_resume")
            or (task["origin"] == "work_resume" and (part != 1 or not _resumed(step.parent)))
            or task["check"].get("valid") is not True):
        raise ValueError("Home task disagrees with the submitted plan")
    evidence = task["check"]["evidence"]
    if (evidence.get("scope") != "pick" or evidence.get("source_id") != move["object_id"]
            or evidence.get("source_color") != move["color"] or evidence.get("site") != move["site"]
            or evidence.get("layer") != move["layer"]):
        raise ValueError("Home evidence belongs to a different transfer")
    frozen = before.get("scope") == "home_task_frozen"
    if frozen != (approach.get("scope") == "home_task_frozen"):
        raise ValueError("Mixed Home transition modes")
    policy = task.get("scene_policy")
    whole_step = policy == "home_to_home"
    if any(obs.get("scene_policy") != policy for obs in (before, approach, down)):
        raise ValueError("Mixed Home scene policies")
    if whole_step:
        ordered = all(obs["last_exposure_s"] == evidence["last_exposure_s"]
                      for obs in (before, approach, down))
    elif frozen:
        ordered = before["last_exposure_s"] == approach["last_exposure_s"] == evidence["last_exposure_s"]
    else:
        ordered = before["last_exposure_s"] < approach["last_exposure_s"] < down["last_exposure_s"]
    if (not plan["observed_at_s"] <= evidence["last_exposure_s"] <= evidence["checked_at_s"] <= cutoff
            or not cutoff <= before["checked_at_s"] < approach["checked_at_s"] < down["checked_at_s"]
            or not ordered):
        raise ValueError("Home task and monitoring windows out of sequence")
    # Rebuild only from the original seven exposures at the commit time. This
    # checks source visibility and clock freshness once, including all slots.
    identity = dict(number=part, origin=task["origin"], committed_at_s=cutoff,
                    exposure_s=evidence["last_exposure_s"], source_id=move["object_id"],
                    site=move["site"], layer=move["layer"])
    if any(task.get(k) != v for k, v in identity.items()):
        raise ValueError("Inconsistent Home task summary")
    tolerance = 1000 * min(layout["observation_tolerance_m"].values())
    slots = _window(layout, task["inventory"], evidence, tolerance, cutoff)
    source = np.asarray(move["source_center_ots_m"])*1000
    if any(sum(t["color"] == move["color"] and math.dist(t["xyz_mm"], source) <= tolerance
               for t in frame.values()) != 1 for frame in slots):
        raise ValueError("Missing measured pick source in Home archive")
    original, _, _ = current_cubes(layout, base, task["inventory"], move, evidence, task["origin"], cutoff)
    reports, cubes = {}, {}
    folder = step.parent
    departure = "power" if part == 1 else "before_stack_next"
    monitor_start = (cutoff if task["origin"] == "station_home"
                     else evidence["window_observations"][0]["observed_at_s"])
    if frozen and not whole_step:
        # The legacy transition-only policy requires an independent descent view.
        monitor_start = math.nextafter(approach["checked_at_s"], math.inf)
    for phase, observation in ((departure, before), ("above_source", approach), ("down_to_source", down)):
        link = observation.get("home_task") or {}
        twin = observation.get("digital_twin") or {}
        reuse_home = whole_step or (frozen and phase != "down_to_source")
        scope = "home_task_frozen" if reuse_home else "home_task_guard"
        if (link != identity or observation.get("scope") != scope
                or observation.get("checkpoint") != phase
                or twin.get("status") != CLEAR or twin.get("checkpoint") != phase):
            raise ValueError(f"Unbound Home task or unavailable Twin clearance at {phase}")
        extra = observation.get("unassigned_obstacles", [])
        if extra:
            audit = (twin.get("recheck") or {}).get("unassigned") or {}
            reserve = (audit.get("closest") or {}).get("reserve_mm")
            if (audit.get("samples", 0) < len(extra) or reserve is None
                    or not math.isfinite(reserve) or reserve <= .001):
                raise ValueError(f"Missing unassigned obstacle clearance at {phase}")
        fence = evidence["last_exposure_s"] if reuse_home else monitor_start
        if not reuse_home:
            frames = _window(layout, task["inventory"], observation, tolerance, observation["checked_at_s"])
            if not any(frames) or observation["window_observations"][0]["observed_at_s"] < fence:
                raise ValueError("Missing or stale monitoring observations")
        name = twin.get("report")
        if (not isinstance(name, str) or not name.startswith(f"twin_{part:02d}_{phase}_")
                or not name.endswith(".json") or Path(name).name != name
                or (folder / name).resolve().parent != folder.resolve()):
            raise ValueError("Invalid Twin report path")
        report = _read(folder / name)
        pred = report["prediction"]
        if (report.get("part") != part or report.get("checkpoint") != phase
                or report.get("path") != path or report.get("move") != move
                or report.get("scene_policy") != policy
                or report.get("home_task") != identity
                or report.get("latest_exposure_s") != twin.get("forecast_exposure_s")
                or not fence <= report["latest_exposure_s"] <= observation["last_exposure_s"]
                or report.get("calibration_id") != layout["calibration_id"]
                or RigidTransform(**report["base_from_ots"]) != base
                or pred.get("status") != CLEAR or pred.get("blocked") is not False):
            raise ValueError(f"Twin report does not describe the approved transfer at {phase}")
        expected = [dict(c, origin=phase) for c in original]
        if report.get("cubes") != expected:
            raise ValueError(f"Twin obstacles differ from Home evidence at {phase}")
        reports[phase] = name
        cubes[phase] = expected
    summary = dict(identity, last_exposure_s=evidence["last_exposure_s"], reports=reports)
    if frozen:
        summary.update(transition_scope="home_task_frozen", departure_checked_at_s=before["checked_at_s"],
                       approach_checked_at_s=approach["checked_at_s"])
    if whole_step:
        summary.update(scene_policy="home_to_home", descent_checked_at_s=down["checked_at_s"])
    return cubes[departure], cubes["down_to_source"], dict(home_task=summary)


def _prediction_inputs(step, part, layout, base, registration, preflight):
    folder = step.parent
    plan = _read(step / "planned.json")
    move, path = plan["move"], plan["path"]
    bindings = (plan["registration"], preflight["registration"])
    keys = _KEYS + (("scope", "witness_layout", "tag_ids") if site_count(layout) == 4 else ())
    source_ok = (preflight["source"] == "live_rgb_multiview" if not _resumed(folder)
                 else (step / "home_task.json").is_file() and _validated_resume(folder, preflight))
    if (not source_ok or preflight["preflight_passed"] is not True
            or preflight.get("mode", "run") != "run"
            or any(k not in r or r[k] != registration[k] for r in bindings for k in keys)):
        raise ValueError("Live station01 observations and the historical base correction must agree")
    if site_count(layout) == 4:
        _validate_four_site_target(layout, move, registration, bindings)
    if (step.name != f"move_{part:02d}_{move['site']}_{move['color']}"
            or any(move[k] != path[k] for k in ("color", "layer", "site", "object_id"))):
        raise ValueError("Camera task and TCP path disagree")
    home = RigidTransform(**path["home"])
    for action in path["actions"]:
        if action["position_base_m"] is not None:
            RigidTransform(position=action["position_base_m"])
    log, station = _segment_log(step, part, "camera-checks.jsonl")
    records = [json.loads(line) for line in log.read_text(encoding="utf-8-sig").splitlines() if line]
    departure = "power" if part == 1 or station else "before_stack_next"
    before = _checkpoint(records, part, departure)
    down = _checkpoint(records, part, "down_to_source")
    if (before.get("scene_policy") != "home_to_home"
            and not plan["observed_at_s"] <= before["last_exposure_s"] < down["last_exposure_s"]):
        raise ValueError("Camera frames out of sequence")
    details = {}
    if (step / "home_task.json").is_file() or "home_task" in before or "home_task" in down:
        approach = _checkpoint(records, part, "above_source")
        cubes, descent, details = _home_obstacles(step, part, plan, layout, base, before, approach, down)
    else:
        cubes = snapshot_cubes(layout, base, move, before, departure)
        descent = snapshot_cubes(layout, base, move, down, "down_to_source", prior=cubes)
    evidence = dict(plan=str(step / "planned.json"), camera_checks=str(log),
                    departure=departure, departure_s=before["last_exposure_s"],
                    descent_s=down["last_exposure_s"], calibration_id=layout["calibration_id"],
                    site_count=site_count(layout), cube_side_m=layout["cube_side_m"],
                    registration=plan["registration"], historical_obstacles=sum(not b["visible"] for b in descent),
                    **details)
    session = f"{folder.parent.name}/{folder.name}" if _resumed(folder) else folder.name
    return dict(session=session, part=part, move=move, path=path, color=move["color"],
                site=move["site"], layer=move["layer"], base_from_ots=base,
                source_m=list(base.point(move["source_center_ots_m"])),
                target_m=list(base.point(move["place_center_ots_m"])),
                tcp_xyzw=list(home.rotation), cubes=cubes, descent_cubes=descent, evidence=evidence)


def _with_outcome(step, case):
    """Attach labels separately after constructing the two predictive snapshots."""
    label = _label(step)
    if label is None:
        raise ValueError(f"No comparable transfer outcome for {step}")
    receipt = _read(step / "command_result.json")
    if (receipt["requested_site"], receipt["layer"]) != (case["site"], case["layer"]):
        raise ValueError("Command receipt belongs to a different destination")
    outcome = dict(command=str(step / "command_result.json"), returned=receipt["complete"],
                   reason=receipt.get("stop_reason", receipt["status"]))
    # A STOP_CONFIRMED at the end of a batch says nothing about the number of
    # successful transfers. Check the acknowledgements for this individual part.
    motion_log, station = _segment_log(step, case["part"], "motion-result.json")
    motion = _read(motion_log)
    groups = [[]]
    for ack in motion["acknowledged"]:
        if ack == "STACK_NEXT":
            groups.append([])
        elif ack not in ("ENABLE", "START"):
            groups[-1].append(ack)
    command_part = 1 if station else case["part"]
    if station and motion.get("transfer_number") != case["part"]:
        raise ValueError("Station work receipt has a different part number")
    if not motion["start_confirmed"] or command_part > len(groups):
        raise ValueError("No start or command record for this transfer")
    actions = case["path"]["actions"]
    names = [a["command"] for a in actions]
    if names != ["POWER", "OPEN", "STACK_UP", "STACK_ACROSS", "STACK_DOWN", "CLOSE", "STACK_UP",
                 "STACK_ACROSS", "STACK_DOWN", "OPEN", "STACK_UP", "STACK_ACROSS"]:
        raise ValueError("Unexpected Stack9 sequence")
    expected = names[2:] if command_part > 1 else names
    actual = groups[command_part-1]
    if actual != expected[:len(actual)] or (receipt["complete"] and actual != expected):
        raise ValueError("Transfer acknowledgement sequence disagrees with the receipt")
    outcome.update(motion_log=str(motion_log), acknowledged=actual)
    if label == "placement_confirmed":
        camera = _read(step / "camera_result.json")
        # A frozen source exposure predates the entire transfer. The receipt
        # must follow the actual descent checkpoint as well as that exposure.
        task = case["evidence"].get("home_task", {})
        checked = task.get("descent_checked_at_s", case["evidence"]["descent_s"])
        if (not checked < camera["after_transfer_monotonic_s"]
                < camera["scene"]["observed_at_s"] or not camera.get("camera_check", {}).get("valid", True)):
            raise ValueError("Camera confirmation does not follow the transfer")
        if task.get("scene_policy") == "home_to_home":
            # A new final frame alone cannot validate an old placement window.
            check = camera.get("camera_check", {})
            witness = check.get("evidence") or {}
            stamps = [row["observed_at_s"] for row in witness.get("window_observations", ())]
            if (check.get("valid") is not True or len(stamps) != 7
                    or not camera["after_transfer_monotonic_s"] < stamps[0]
                    or not all(a < b for a,b in zip(stamps, stamps[1:]))
                    or stamps[-1] != camera["scene"]["observed_at_s"]
                    or stamps[-1] != witness.get("last_exposure_s")):
                raise ValueError("Missing placement evidence or non-return exposures")
        outcome["placement"] = str(step / "camera_result.json")
    return dict(case, label=label, outcome=outcome)


def load_case(folder, part=1):
    """Load one archived move. All *_m cube centers are metres in the robot base."""
    folder = Path(folder)
    step, = folder.glob(f"move_{part:02d}_*")
    preflight = _read(folder / "preflight.json")
    layout = _session_layout(preflight)
    base, registration = _replay_base(layout)
    return _with_outcome(step, _prediction_inputs(step, part, layout, base, registration, preflight))


def load_cases(root=ARCHIVE, *, layout_path=LAYOUT):
    """Replay only the requested layout's sessions. Reject inconsistent evidence."""
    layout = load_layout(layout_path)
    base, registration = _replay_base(layout)
    cases = []
    for entry in audit_archives(root):
        if entry["label"] is not None:
            step = Path(root) / entry["session"] / entry["step"]
            preflight = _read(step.parent / "preflight.json")
            if _session_layout(preflight) != layout:
                continue
            data = _prediction_inputs(step, entry["part"], layout, base, registration, preflight)
            cases.append(_with_outcome(step, data))
    return cases


def neighbor_changes(case):
    """Post-hoc diagnostic only. Do not pass measurements from here to a predictor.

    Compare departure with the first camera-confirmed placement. Track handles
    are local to each view. A shift is an observation difference, not a measured
    contact or a persistent physical identity. Every unpaired track stays unknown.
    """
    before = [c for c in case["cubes"] if not c["is_source"]]
    rows = [dict(id=c["id"], color=c["color"], before_m=c["center_m"], new_id=None,
                 after_m=None, shift_mm=None, status="unknown", reason="no_verified_placement")
            for c in before]

    def unknown(reason):
        return [dict(r, reason=reason) for r in rows]

    source = [c for c in case["cubes"] if c["is_source"]]
    if len(source) != 1 or not source[0]["visible"] or source[0]["color"] != case["color"]:
        return unknown("ambiguous_source")
    path = case["outcome"].get("placement")
    if case["label"] != "placement_confirmed" or not path or not Path(path).is_file():
        return rows
    result = _read(Path(path))
    scene = result.get("scene") or {}
    if (result.get("placement_seen") is not True or not result.get("camera_check", {}).get("valid", True)
            or not case["evidence"]["descent_s"] < result.get("after_transfer_monotonic_s", 0)
            < scene.get("observed_at_s", 0)):
        return rows
    count = case["evidence"].get("site_count", 3)
    if count not in (3, 4):
        return unknown("invalid_layout")
    levels = [s["levels"] for s in scene.get("sites", []) if s["id"] == case["site"]]
    layer = case["layer"]
    if len(levels) != 1 or tuple(levels[0][:layer]) != COLORS[:layer]:
        return unknown("unverified_target_layers")
    base = case["base_from_ots"]
    after = [(t["object_id"], t["color"], list(base.point([x / 1000 for x in t["xyz_mm"]])))
             for t in scene.get("tracks", [])]
    if len({t[0] for t in after}) != len(after) or not all(np.isfinite(t[2]).all() for t in after):
        return unknown("invalid_observations")
    # The measured target has to be uniquely assignable before excluding it.
    side = case["evidence"].get("cube_side_m")
    gate = (load_layout(LAYOUT)["cube_side_m"] if side is None else side) / 2
    targets = [t for t in after if math.dist(t[2], case["target_m"]) < gate]
    if len(targets) != 1 or targets[0][1] != case["color"]:
        return unknown("ambiguous_target")
    after.remove(targets[0])
    if any(math.dist(t[2], case["source_m"]) < gate for t in after):
        return unknown("source_still_occupied")
    for color in COLORS:
        old = [r for r in rows if r["color"] == color]
        new = [t for t in after if t[1] == color]
        reason = "missing_or_extra_same_color"
        if len(old) == len(new) <= count:
            # At most 4! assignments. Keep the minimum-total-distance assignment
            # only if *unique* under the half-side displacement bound.
            options = []
            for candidate in permutations(new):
                shifts = [math.dist(r["before_m"], t[2]) for r, t in zip(old, candidate)]
                if all(s < gate for s in shifts):
                    options.append((sum(shifts), shifts, candidate))
            if len(options) == 1:
                _, shifts, matched = min(options)
                for r, t, shift in zip(old, matched, shifts):
                    r.update(new_id=t[0], after_m=t[2], shift_mm=shift * 1000., status="matched", reason=None)
                continue
            reason = "ambiguous_assignment" if options else "unresolved_displacement"
        for r in old:
            r["reason"] = reason
    return rows
