"""Recover a stopped collaboration turn as a hypothesis at a fresh Home stop.

Only a verified, clean shutdown of a stopped demo review is eligible. Historic
observations remain obstacles, never a live measurement or a movement grant.
"""
from copy import deepcopy
import json
import math
from pathlib import Path

from .stack9_checkpoint import (
    _ERRORS, _binding, _binding_receipt, _candidate, _check_measurements,
    _digest, _events, _file, _pending_release, _point, _read, _require, _stopped, _takeover_clock,
)
from .stack9_collaboration import CollaborationDemo, _columns_now, turn_question, last_blue_card
from .stack9_collision_demo import is_collision
from .stack9_incremental import record_placed
from .stack9_nominal import BIAS, PROFILE, RED_QR_MM, SURVEY, validate_nominal_move
from .stack9_reviewed_layout import registered_layout, reviewed_layout
from .station_init import DEFAULT_STATION, read_json, write_json

_FILE = "collaboration-checkpoint.json"
_SCHEMA = "stack9.collaboration.stopped.v1"
# The first build logged the entire release chain, but the ordinary snapshot
# writer rejected the session-local, recentered support layout.
_FIRST_BUILD = "3133d674030efdc38c975b8e093017ed8b3d0584ebf47f27891dcc4073bed971"
_FIRST_CLEARANCE_BUILD = "de301099be960ce3926cd459c730a1672452929f62f97cec54b6ed835453e149"
_DISCARDED_BUILD = "711a5002d6bdf51d4495981d2d087f70f7366fc4d9aec389c15d8d7645faf678"
_SEAM_STOP_BUILD = "082ddf13c3da57d47875e5f799d222e16f92175043aec2fe06dc3db078e9dd05"


def cleared_review_card(card, inventory, point_mm):
    """Name one already moved blue. Do not carry a previous action or preview."""
    if not is_collision(card) or not inventory or point_mm is None:
        return None
    tol = inventory["tolerance_mm"]
    near = [t for t in inventory["tracks"] if t["color"] == "blue"
            and math.dist(point_mm, t["xyz_mm"]) <= tol]
    if (len(near) != 1 or any(math.dist(card["source_mm"], t["xyz_mm"]) <= tol
                               for t in inventory["tracks"])):
        return None
    fields = ("kind", "collaboration", "stage", "site", "layer", "color", "source_mm",
              "before", "status", "entry_authorized", "motion_authorized")
    return dict({k:deepcopy(card[k]) for k in fields}, cleared_mm=_point(near[0]),
                check_bases=True, retry_after_done=True, review_sites=sorted(card["before"]))


def _audit(root, layout, registration, rig_path, *, closed, blocked=False):
    pre, manifest = _binding(root, layout, registration, rig_path)
    records, events = _stopped(root, closed=closed,blocked_review=blocked)
    log = _events(root, "collaboration.jsonl")
    if blocked:
        done,end = _events(root,"takeover.jsonl")[-2:]
        action=done["review_request"]["action"]
        _require(log[-1]["event"]=="review_rejected" and log[-1]["monotonic_s"]<=end["monotonic_s"],
                 "missing final unsuccessful review")
        while log and log[-1]["event"]=="review_rejected":
            rejected=log.pop()
            _require(rejected["turn"]==action and done["cutoff"]<=rejected["monotonic_s"]
                     and rejected["entry_authorized"] is False
                     and rejected["motion_authorized"] is False,"different failed action")
        card=log[-1]["card"]
        _require(card["collaboration"]==action and card["retry_after_done"] is True
                 and is_collision(card)==(action=="clear_blue")
                 and turn_question(card)==done["review_request"],"unbound recheck")
    _require(_read(root, "nominal_policy.json") == dict(
                 profile=PROFILE, registration=SURVEY, red_qr_mm=list(map(list, RED_QR_MM)),
                 bias_qr_mm=list(BIAS), first_blue="S4", motion_authorized=False),
             "nominal policy changed")
    _require(events[-1]["state"] == "HUMAN_TAKEOVER"
             and log[-1]["event"] == "operator_prompt"
             and log[-1]["monotonic_s"] <= events[-1]["monotonic_s"]
             and _takeover_clock(records[-1]) <= events[-1]["monotonic_s"]
             and all(r["motion_authorized"] is False and r["entry_authorized"] is False for r in log),
             "not a stopped collaboration prompt")
    receipt = _binding_receipt(root, pre, manifest, records, events)
    receipt.update(collaboration_sha256=_digest(log))
    if closed:
        end = _events(root, "takeover.jsonl")[-1]
        _require(end["state"]==("COLLABORATION_BLOCKED" if blocked else "CANCELLED") and end["entry_authorized"] is False
                 and not end.get("motion_authorized")
                 and end["monotonic_s"] <= _takeover_clock(_events(root, "rdk-link.jsonl")[-1]),
                 "stale or unclosed collaboration session")
    return pre, manifest, records, events, log, receipt


def _snapshot(root,layout,inventory,holds,turns,releases,card,receipt,*,recovery=None):
    candidate = _candidate(layout,inventory,holds)
    candidate["evidence"].update(receipt)
    reviews = deepcopy(inventory.get("layer_reviews",{}))
    view = reviewed_layout(layout,reviews)
    candidate["inventory"]["layer_reviews"] = reviews
    if card.get("collaboration")=="last_blue":
        # S4 appears twice in the release history: once before the operator
        # took its top down, and once when the robot rebuilt the stack.
        expected=last_blue_card(view,candidate["inventory"])
        _require(expected and card==expected and len(turns)==3 and len(releases)==11
                 and all(t["event"]=="turn_observed" and t["stage"]==i+1
                         and t["turn"]==("place_green","move_blues","remove_blue")[i]
                         for i,t in enumerate(turns))
                 and turns[-1]["site"]=="S4" and releases[7]["site"]=="S4"
                 and all(p["event"]=="placement_verified" and p["site"] in expected["before"]
                         and p["source"] in ("camera","review")
                         and p["color"]==("red" if i<4 else "green" if i<7 else "blue")
                         for i,p in enumerate(releases))
                 and len({p["site"] for p in releases[:4]})==4
                 and len({p["site"] for p in releases[4:7]}|{turns[0]["site"]})==4
                 and {p["site"] for p in releases[8:]}==
                     {s for s,depth in expected["before"].items() if depth==3}
                 and all(r["motion_authorized"] is False and r["entry_authorized"] is False
                         for r in [*turns,*releases]),"last-blue progress mismatch")
        if expected["before"]["S4"]==3:
            rebuilt,=[p for p in releases[9:] if p["site"]=="S4"]
            _require(recovery and recovery["event"]=="s4_rebuilt"
                     and recovery["motion_authorized"] is False and recovery["entry_authorized"] is False
                     and recovery["monotonic_s"]>=rebuilt["monotonic_s"]>turns[-1]["monotonic_s"]
                     and recovery["elapsed_s"]==rebuilt["monotonic_s"]-turns[-1]["monotonic_s"],
                     "missing S4 recovery evidence")
        else:
            _require(not recovery,"premature S4 recovery")
        candidate.update(demo_pause=expected,operator_turns=deepcopy(turns),
                         verified_placements=deepcopy(releases),recovery=deepcopy(recovery))
        return candidate
    demo = CollaborationDemo(root)
    demo.turns = turns
    expected = demo.card(view,candidate["inventory"])
    clearance=is_collision(card)
    if clearance:
        columns,depths=_columns_now(view,candidate["inventory"])
        fixed={slot for col in columns.values() for slot in col}
        loose=[t["xyz_mm"] for t in candidate["inventory"]["tracks"]
               if t["object_id"] not in fixed and t["color"]=="blue"]
        _require(len(turns)==2 and depths==dict(S1=2,S2=2,S3=2,S4=3)
                 and card["before"]==depths and card["site"] in depths
                 and card["collaboration"]=="clear_blue" and card["stage"]==2
                 and card["color"]=="blue" and card["layer"]==3
                 and len(loose)==3 and card.get("cleared_mm",card["source_mm"]) in loose
                 and card["status"] in ("predicted_overlap","review_margin","spacing_only")
                 and card["motion_authorized"] is False and card["entry_authorized"] is False,
                 "unbound clearance source or tower state")
        # No old clip, movement hint, operator confirmation or trajectory.
        expected={k:deepcopy(card[k]) for k in ("kind","collaboration","stage","site","layer","color",
                                                 "source_mm","before","status","motion_authorized","entry_authorized")}
        if "cleared_mm" in card:
            old=_point(dict(color="blue",xyz_mm=card["source_mm"]))
            _require(card.get("check_bases") and card.get("retry_after_done") and holds
                     and all(math.dist(old,p)>inventory["tolerance_mm"] for p in loose),
                     "unverified post-clearance pause")
            expected["cleared_mm"]=deepcopy(card["cleared_mm"])
    _require(expected and all(card.get(k)==v for k,v in expected.items())
             and len(releases)==7+len(turns)-int(clearance)
             and all(t["event"]=="turn_observed" and t["stage"]==i+1
                     and t["turn"]==("place_green","move_blues")[i] for i,t in enumerate(turns))
             and all(p["event"]=="placement_verified" and p["site"] in expected["before"]
                     and p["source"] in ("camera","review")
                     and p["color"]==("red" if i<4 else "green" if i<7 else "blue")
                     for i,p in enumerate(releases))
             and len({(p["site"],p["color"]) for p in releases})==len(releases)
             and (not turns or releases[7]["site"]=="S4")
             and all(expected["before"][p["site"]]>=("red","green","blue").index(p["color"])+1
                     for p in releases)
             and all(r["motion_authorized"] is False and r["entry_authorized"] is False
                     for r in [*turns,*releases]), "stage, map or progress mismatch")
    # Never revive MOVE arrows from a previous session, including when the
    # old session was closed before the person pressed DONE.
    candidate.update(demo_pause=dict(expected,retry_after_done=True),
                     operator_turns=deepcopy(turns),verified_placements=deepcopy(releases))
    if clearance:
        candidate["demo_pause"].update(check_bases=True,review_sites=sorted(depths))
        if "cleared_mm" in card:
            # Derive this display hint from the retained red point, never
            # from the old prompt. High, unbound returns need different UI.
            base, = (t for t in candidate["inventory"]["tracks"]
                     if t["object_id"] == columns["S4"][0] and t["color"]=="red")
            if any(h["region"]=="unbound" and h["color"]=="red"
                   and math.dist(h["xyz_mm"],base["xyz_mm"]) <= layout["cube_side_m"]*500
                   for h in candidate["holds"]):
                candidate["demo_pause"]["remote_site"]="S4"
    return candidate


def save_collaboration_checkpoint(root, layout, registration, state, collab):
    """Write only at the already stopped prompt, after logging HUMAN_TAKEOVER."""
    try:
        root = Path(root).resolve(strict=True)
        layout = registered_layout(layout)
        _require(state.pending is None and state.conflict is None, "pending release or conflict")
        _,_,_,_,log,receipt = _audit(root,layout,registration,None,closed=False)
        _require(log[-1]["card"]==state.demo_pause, "not the displayed collaboration prompt")
        data = _snapshot(root,layout,state.inventory,state.holds,collab.turns,collab.releases,
                         state.demo_pause,receipt,recovery=collab.recovery)
        path = root/_FILE
        write_json(path,dict(schema=_SCHEMA,sha256=_digest(data),candidate=data),replace=True)
        return path
    except _ERRORS as exc:
        raise ValueError(f"Cannot save collaboration snapshot: {exc}") from exc


def _legacy(root,layout,pre,manifest,records,events,log,receipt):
    """Only the original, uninterrupted seven-release run before turn one."""
    from tools.rizon_station_route import poses
    from tools.stack9_station_task import verified_task_home
    from .stack9_layer_review import nominal_red_receipt
    from .stack9_scene import StationaryScene

    _require(manifest["source_sha256"].get("tools/rizon_stack9.py")==_FIRST_BUILD
             and not (root/"checkpoint.json").exists()
             and pre["source"]=="live_rgb_multiview" and pre["preflight_passed"] is True
             and pre["camera_stable"] is True and len(records)==36
             and all(e["kind"]=="station-task" for e in records[8:])
             and [e["state"] for e in events]==["HUMAN_TAKEOVER","DONE"]*(len(events)//2)+["HUMAN_TAKEOVER"]
             and [e["event"] for e in log]==["placement_verified"]*7+["operator_prompt","review_rejected"]*(len(events)//2)+["operator_prompt"],
             "missing collaboration snapshot or unsupported interrupted history")
    motion = _read(root,"motion-result.json")
    command = _read(root,"command_result.json")
    _require(command==dict(motion,goal_confirmed=False) and motion["complete"] is False
             and motion["transfer_number"]==len(motion["verified_placements"])==7
             and motion["phase"]=="HANDOFF_STOP" and motion["clean_handoff_stop"] is True
             and motion["status"]=="STOP_CONFIRMED" and motion["exit_code"]==0
             and records[-1]["monotonic_s"]<=events[0]["monotonic_s"],
             "unverified collaboration stop")
    inventory = deepcopy(pre["inventory_evidence"])
    holds = []
    for i,done in enumerate(events[1::2],1):
        review = _read(root,f"review_{i:02d}/preflight.json")
        _require(review["preflight_passed"] is False and review["pending_placement"] is None
                 and review["after_monotonic_s"]==done["cutoff"],"unbound review")
        holds = review["held_conflicts"]
    _check_measurements(root,layout,inventory,holds)
    geom = read_json(DEFAULT_STATION)["robot"]["gripper_geometry"]
    # Use the original fused records for all seven Home windows. Do not replay
    # the previous operator's attempts as answers to a new question.
    folders = sorted(f.name for f in root.glob("move_*") if f.is_dir())
    with _file(root,"nominal_placements.jsonl").open(encoding="utf8") as stream:
        nominal = list(map(json.loads,stream))
    _require(len(folders)==len(nominal)==7,"unexpected number of archived transfers")
    camera = [_read(root,f+"/camera_result.json") for f in folders]
    stamps = {e["observed_at_s"] for q in camera
              for e in q["camera_check"]["evidence"]["window_observations"]}
    with _file(root,"tracks.jsonl").open(encoding="utf8") as stream:
        observations = [r for r in map(json.loads,stream) if r["observed_at_s"] in stamps]
    observed = {r["observed_at_s"]:r for r in observations}
    _require(len(observations)==len(observed)==49,"missing release observations")
    acknowledgements = []
    for i,(name,q) in enumerate(zip(folders,camera),1):
        task = _read(root,name+"/home_task.json")
        plan = _read(root,name+"/planned.json")
        result = _read(root,name+"/command_result.json")
        step = _read(root,f"station_{i:02d}/work/motion-result.json")
        move = task["move"]
        site,layer,color = move["site"], move["layer"], move["color"]
        expected = dict(part=i,site=site,layer=layer,color=color,object_id=move["object_id"])
        row = log[i-1]
        proof = q["camera_check"]["evidence"]
        check = task["check"]["evidence"]
        t = q["after_transfer_monotonic_s"]
        _require(task["number"]==i and task["inventory"]==inventory and task["origin"]=="station_home"
                 and task["scene_policy"]=="home_to_home" and task["motion_authorized"] is False
                 and name==f"move_{i:02d}_{site}_{color}" and plan["registration"]==pre["registration"]
                 and plan["move"]==move and plan["path"]==task["path"] and result["complete"] is True
                 and result["status"]=="returned_station_home" and task["check"]["valid"] is True
                 and check["scope"]=="pick" and check["stable_cohorts"]==check["required_cohorts"]==7
                 and check["last_exposure_s"]==task["exposure_s"]<=task["committed_at_s"]
                 <= records[4*(i+1)]["monotonic_s"]<t<proof["last_exposure_s"]<=row["monotonic_s"]
                 and motion["verified_placements"][i-1]==expected and verified_task_home(step,poses(stack9=True))
                 and step["rdk_segment"]==i+2 and step["transfer_number"]==i
                 and step["requested_site"]==result["requested_site"]==row["site"]==site
                 and step["layer"]==result["layer"]==layer and row["color"]==color
                 and row["source"]=="camera" and q["placement_seen"] is True
                 and q["camera_check"]["valid"] is True and proof["scope"]=="placement"
                 and row["observed_at_s"]==proof["last_exposure_s"]==q["scene"]["observed_at_s"]
                 and all(proof[k]==check[k] for k in ("site","layer","source_id","source_color"))
                 and move["object_id"]==proof["source_id"] and color==proof["source_color"],
                 f"archived release mismatch at transfer {i}")
        acknowledgements.extend(step["acknowledged"])
        view = reviewed_layout(layout,inventory.get("layer_reviews",{}))
        predicted = validate_nominal_move(view,move)
        scene = StationaryScene(view,max_age_s=manifest["config"]["fusion"]["scene_max_age_s"])
        for exposure in proof["window_observations"]:
            scene.add(observed[exposure["observed_at_s"]])
        _,validated = scene.local_inspection(geom,move,placed=True,now=proof["checked_at_s"],newer_than=t)
        _require(validated["valid"],f"unconfirmed placement in transfer {i}")
        measured = validated["evidence"]["measured_roles"][-1]
        placed = nominal[i-1]
        _require(all(proof["measured_roles"][-1][k]==measured[k] for k in ("object_id","xyz_mm","color"))
                 and all(placed[k]==move[k] for k in ("site","layer","color"))
                 and placed["measured_ots_mm"]==measured["xyz_mm"]
                 and placed["command_ots_mm"]==[1000*x for x in move["place_center_ots_m"]]
                 and placed["predicted_ots_mm"]==(1000*predicted).tolist()
                 and placed["observed_at_s"]==row["observed_at_s"] and placed["source"]=="camera"
                 and placed["motion_authorized"] is False,
                 "placement measurement changed")
        if layer==1:
            answer = nominal_red_receipt(view,geom,inventory,move,q["camera_check"],after=t)
            _require(answer and answer==q["measured_layer"],"red evidence changed")
            inventory.setdefault("layer_reviews",{})[site]=answer
        record_placed(inventory,move,measured,row["observed_at_s"],scene.tolerance_mm)
    _require(acknowledgements==motion["acknowledged"] and step["station_home_sample"]==motion["station_home_sample"]
             and _read(root,folders[-1]+"/demo-pause.json")==log[7]["card"],"unmatched Home receipt")
    return _snapshot(root,layout,inventory,holds,[],log[:7],log[-1]["card"],receipt)


def _legacy_clearance(root,layout,pre,manifest,records,events,log,saved,receipt):
    """Old build saved the 3-blue prompt, but omitted the separate clearance stop."""
    from .stack9_disturbance import analyze
    prior=saved["candidate"]
    _require(manifest["source_sha256"].get("tools/rizon_stack9.py")==_FIRST_CLEARANCE_BUILD
             and not (root/"checkpoint.json").exists() and not prior["holds"]
             and prior["demo_pause"]["collaboration"]=="move_blues"
             and len(prior["operator_turns"])==1 and len(prior["verified_placements"])==8,
             "missing matching pre-rearrangement checkpoint")
    # Bind the archived snapshot to the preceding stopped prompt. There
    # must be no controller segment after that prompt, even one that stopped.
    n=next(i for i,e in enumerate(events) if e.get("attempt")==prior["evidence"]["attempt"]
           and e["state"]=="HUMAN_TAKEOVER")
    j=next(i for i,e in enumerate(log) if e["event"]=="operator_prompt"
           and e["card"]["collaboration"]=="move_blues")
    witness=_binding_receipt(root,pre,manifest,records,events[:n+1])
    witness.update(collaboration_sha256=_digest(log[:j+1]))
    _require(all(prior["evidence"][k]==v for k,v in witness.items())
             and [e["state"] for e in events[n:]]==["HUMAN_TAKEOVER","DONE","HUMAN_CONFIRMED",
                                                     "HUMAN_TAKEOVER","DONE","HUMAN_TAKEOVER"]
             and [e["event"] for e in log[j:]]==["operator_prompt","turn_observed","collision_preview",
                                                 "operator_prompt","review_rejected","operator_prompt"]
             and records[-1]["monotonic_s"]<=events[n]["monotonic_s"]
             and not any(e.get("entry_authorized") or e.get("motion_authorized") for e in events[n:]),
             "unexpected interleaved action after the three-blue prompt")
    original=log[j]["card"]
    _snapshot(root,layout,prior["inventory"],[],prior["operator_turns"],
              prior["verified_placements"],original,witness)
    move,preview=log[j+1:j+3]
    card=preview["card"]
    _require(move["turn"]=="move_blues" and move["done_s"]==events[n+1]["cutoff"]
             and move["operator_report"]["question"]["collaboration_turn"]==turn_question(original)
             and move["operator_report"]["done_at_s"]==move["done_s"]
             and move["operator_report"]["evidence"]>=move["operator_report"]["threshold"]
             and preview["observed_at_s"]==move["observed_at_s"] and is_collision(card)
             and card==log[j+3]["card"] and dict(card,retry_after_done=True)==log[-1]["card"]
             and events[n+4]["review_request"]==turn_question(card)
             and events[n+3]["hold"]==preview["hold"] and preview["hold"]["prediction"]["blocked"]
             and preview["hold"]["prediction"]["status"]==card["status"]
             and math.dist([v*1000 for v in preview["hold"]["source_ots_m"]],card["source_mm"])<1e-6,
             "wrong clearance prompt or reported change")
    # Reconstruct just the pre-clearance scene from the actual seven
    # camera exposures. Do not accept the later relocation via the archive.
    inv=deepcopy(prior["inventory"])
    view=reviewed_layout(layout,inv["layer_reviews"])
    for t in inv["tracks"]:
        if t["color"]=="red":
            t["verified_red"]=deepcopy(prior["evidence"]["verified_red"][t["object_id"]])
    first=prior["operator_turns"][0]
    last_placement=log[j-1]  # only the recorded first turn can explain a buried base
    _require(first["turn"]=="place_green" and last_placement["event"]=="placement_verified"
             and last_placement==prior["verified_placements"][-1] and last_placement["site"]=="S4"
             and first in log[:j] and first["operator_report"]["question"]["collaboration_turn"]["check_bases"],
             "missing covered-base history")
    cols,_=_columns_now(view,inv)
    verified=prior["evidence"]["verified_red"]
    inv["collaboration_review"]=dict(report=first["operator_report"],
         bases={s:dict(verified[col[0]],slot=col[0]) for s,col in cols.items()})
    rows=[]
    with _file(root,"tracks.jsonl").open(encoding="utf8") as stream:
        for row in map(json.loads,stream):
            if move["first_exposure_s"]<=row["observed_at_s"]<=move["observed_at_s"]:
                _require(row["frame_id"]==layout["frame"] and row["calibration_id"]==layout["calibration_id"],
                         "wrong rearrangement calibration")
                rows.append(row)
    observed=analyze(view,inv,rows,after=move["done_s"],now=move["monotonic_s"],loose_set_color="blue")
    _require(observed.events==move["events"] and len(rows)==7
             and observed.inventory["observed_at_s"]==preview["observed_at_s"]
             and all(t["visible"] for t in observed.inventory["tracks"] if t["color"]=="blue"),
             "rearrangement differs from the archived evidence")
    return _snapshot(root,layout,observed.inventory,[],prior["operator_turns"]+[move],
                     prior["verified_placements"],log[-1]["card"],receipt)


def _verify_turn_tail(root,layout,event,card,done,stop,rejected,result):
    """Bind the failed turn to the stopped prompt and published receipt.

    The report and camera observations are used solely to audit the old
    question. Never promote the attempted relocation to a verified placement.
    """
    guidance=event["guidance"]
    expected=card["before"].copy()
    if card["stage"] in (1,3):
        expected[card["site"]]=2
    _require(guidance["stage"]==card["stage"] and guidance["site"]==card["site"]
             and guidance["category"]=="collaboration_recheck" and guidance["manual_move"] is False
             and guidance["review_sites"]==card["review_sites"]==sorted(expected)
             and guidance["expected"]=={s:"RGB"[:n] for s,n in expected.items()}
             and not event.get("hold") and not done.get("manual_task") and not done.get("manual_fallback"),
             "not a named collaboration recheck")
    with _file(root,"shared-events.jsonl").open(encoding="utf8") as stream:
        history=list(map(json.loads,stream))
    final=history[-1]
    state=final["stack9"]
    report=state["last_report"]
    question=report["question"]
    revision=question["revision"]
    _require(final==_read(root,"shared-state.json") and final["frame_id"]==layout["frame"]
             and state["calibration_id"]==layout["calibration_id"]
             and state["status"]=="MANUAL_REPORTED" and state["reason"]==stop["reason"]
             and state["held_conflicts"]==rejected["held_conflicts"]
             and state["site_prefix_layers"]==card["before"]
             and type(revision) is int and 1<=revision<len(history)
             and [h["revision"] for h in history]==list(range(1,len(history)+1))
             and all(h["color_sort_session_id"]==question["session_id"]
                     and h["stack9"]["motion_authorized"] is False
                     and h["stack9"]["entry_authorized"] is False for h in history[revision-1:])
             and history[revision-1]["stack9"]["status"]=="HUMAN_TAKEOVER"
             and history[revision-1]["stack9"]["confirmation"]==question
             and history[revision]["stack9"]["last_report"]==report
             and question["scope"]=="collaboration_turn" and question["session_id"]
             and question["collaboration_turn"]==done["review_request"]
             and report["done_at_s"]==done["cutoff"] and report["reporters"]
             and 0<report["threshold"]<=report["evidence"] and report["motion_authorized"] is False
             and report["entry_authorized"] is False,"inconsistent stopped operator confirmation")
    tracks={t["object_id"]:t for t in final["tracks"]}
    _require(len(tracks)==len(final["tracks"])==len(result["inventory"]["tracks"])
             and all(tracks[t["object_id"]]["color"]==t["color"]
                     and tracks[t["object_id"]]["last_seen"]==t["measured_at_s"]
                     and tracks[t["object_id"]]["world_position"]==[v/1000 for v in t["xyz_mm"]]
                     for t in result["inventory"]["tracks"]),"stopped inventory differs from shared scene")
    if any(name.startswith("quest/") for name in report["reporters"]):
        with _file(root,"quest-operator.jsonl").open(encoding="utf8") as stream:
            answers=[x for x in map(json.loads,stream) if x["event"]=="accepted"]
        q=answers[-1]
        _require(q["decision"]=="DONE" and q["cutoff"]==done["cutoff"] and q["revision"]==revision
                 and "quest/"+q["device"] in report["reporters"]
                 and q["color_sort_session_id"]==question["session_id"]
                 and q["request_id"] and sum(a["request_id"]==q["request_id"] for a in answers)==1,
                 "unbound Quest confirmation")


def _failed_review(root,layout,events,log,result):
    """Preserve the unbound positives from the final rejected window too."""
    from .stack9_incremental import retain_conflict
    end,stop=_events(root,"takeover.jsonl")[-2:]
    question=turn_question(log[-1]["card"])
    attempt=events[-1]["attempt"]
    rejected=_read(root,f"review_{attempt:02d}/preflight.json")
    _require(question==end["review_request"] and rejected["preflight_passed"] is False
             and rejected["after_monotonic_s"]==end["cutoff"] and not rejected["pending_placement"]
             and rejected["motion_blocker"] and rejected["motion_blocker"] in stop["reason"],
             "unbound failed review")
    if not is_collision(log[-1]["card"]):
        _verify_turn_tail(root,layout,events[-1],log[-1]["card"],end,stop,rejected,result)
    for hold in rejected["held_conflicts"]:
        _require(hold["region"]=="unbound" and hold["color"] in ("red","green","blue"),
                 "unexpected unresolved obstacle")
        _point(hold)
        _require(math.isfinite(hold["observed_at_s"]) and hold["observed_at_s"]<=stop["monotonic_s"],
                 "invalid review hold timestamp")
        retain_conflict(result["holds"],hold,result["inventory"]["tolerance_mm"])


def _discarded_clearance(root,layout,registration,rig_path):
    """Recover only the verified map before a series of discarded grants.

    The legacy launcher missed the first operator snapshot by comparing a
    perf_counter receipt to a time.monotonic prompt. Use independent Quest
    receipts on the perf clock, and rederive the relocation from exposures.
    Never revive a planned transfer or an earlier human answer.
    """
    from .stack9_collaboration import reviewed_inventory
    from .stack9_collision_demo import accept_intervention
    from .stack9_disturbance import analyze
    from .stack9_incremental import conflict_resolved
    from .stack9_restore import restart_state

    pre,manifest=_binding(root,layout,registration,rig_path)
    records,events=_stopped(root,True,discarded_clearance=True)
    log=_events(root,"collaboration.jsonl")
    _require(manifest["source_sha256"].get("holosync/stack9_collaboration_restart.py")==_DISCARDED_BUILD
             and not (root/_FILE).exists() and pre["source"]=="live_checkpoint_review"
             and pre["motion_authorized"] is False and not pre["preflight_passed"]
             and _read(root,"nominal_policy.json")==dict(
                 profile=PROFILE,registration=SURVEY,red_qr_mm=list(map(list,RED_QR_MM)),
                 bias_qr_mm=list(BIAS),first_blue="S4",motion_authorized=False)
             and [e["event"] for e in log]==["progress_restored","operator_prompt","collision_preview",
                                               "collision_cleared","plan_ready"]
             and all(e["motion_authorized"] is False and e["entry_authorized"] is False for e in log),
             "unsupported interrupted post-clearance history")
    restored,prompt,preview,cleared,plan=log
    history=_read(root,"restart-source.json")
    parent=Path(pre["checkpoint_source"]).resolve(strict=True)
    _require(parent.parent==root.parent and parent.name==restored["source"]
             and parent.name.startswith("pick_") and parent.name<root.name
             and _events(parent,"takeover.jsonl")[-1]["state"]=="COLLABORATION_BLOCKED"
             and history==load_collaboration_checkpoint(parent,layout,registration,rig_path=rig_path)
             and restored["placements"]==len(history["verified_placements"])==8
             and restored["prior_turns"]==len(history["operator_turns"])==2,
             "unverified pre-clearance record")
    card=history["demo_pause"]
    _require(is_collision(card) and card==prompt["card"] and "cleared_mm" not in card
             and [e["state"] for e in events]==["HUMAN_TAKEOVER","DONE","HUMAN_CONFIRMED"]
                   +["WAIT_RESUME","RESUME_REQUEST","RESUME_DISCARDED","HUMAN_TAKEOVER","DONE"]*3
                   +["HUMAN_TAKEOVER","DONE","MANUAL_REPORTED"]
             and all(e["stop_location"]=="station Home" and not e["hold"] and not e["placement_feedback"]
                     for e in events if e["state"]=="HUMAN_TAKEOVER")
             and all(not e["manual_task"] for e in events if e["state"]=="DONE")
             and events[0]["guidance"]["category"]=="collision_recheck"
             and events[1]["review_request"]==events[2]["question"]==turn_question(card)
             and events[1]["cutoff"]==cleared["done_s"]<cleared["observed_at_s"]==preview["observed_at_s"]
             and preview["hold"] is None and preview["card"] is None
             and events[-2]["manual_fallback"] and not events[-3]["guidance"].get("manual_task"),
             "unmatched clearance or non-discarded transfer")
    for index,kind in enumerate(("home","home_open"),1):
        result=_read(root,kind+"/result.json")
        _require(result["status"]=="STOP_CONFIRMED" and result["complete"] and result["exit_code"]==0
                 and result["rdk_segment"]==index and result["rdk_segment_kind"]==records[index*4-1]["kind"],
                 "missing stopped Home receipt")

    with _file(root,"quest-operator.jsonl").open(encoding="utf8") as stream:
        quest=[e for e in map(json.loads,stream) if e["event"]=="accepted"]
    with _file(root,"shared-events.jsonl").open(encoding="utf8") as stream:
        shared=list(map(json.loads,stream))
    commands=[e for e in events if e["state"] in ("DONE","RESUME_REQUEST")]
    answer=cleared["operator_report"]
    closed=_events(root,"rdk-link.jsonl")[-1]
    _require(len(quest)==len(commands) and len({q["request_id"] for q in quest})==len(quest)
             and [s["revision"] for s in shared]==list(range(1,len(shared)+1))
             and all(a["logged_perf_s"]<b["logged_perf_s"] and a["revision"]<b["revision"]
                     for a,b in zip(quest,quest[1:]))
             and all(q["decision"]==e["state"].removesuffix("_REQUEST") and q["cutoff"]==e["cutoff"]
                     and 1<=q["revision"]<=len(shared)
                     and shared[q["revision"]-1]["stack9"]["status"]==(
                         "READY" if q["decision"]=="RESUME" else "HUMAN_TAKEOVER")
                     and q["color_sort_session_id"]==answer["question"]["session_id"]
                     and records[-1]["monotonic_s"]<q["logged_perf_s"]<closed["monotonic_s"]
                     for q,e in zip(quest,commands))
             and shared[1]["stack9"]["confirmation"]==answer["question"]
             and shared[2]["stack9"]["last_report"]==answer
             and shared[1]["stack9"]["held_conflicts"]==history["holds"]
             and all(e["color_sort_session_id"]==answer["question"]["session_id"]
                     and not e["stack9"]["motion_authorized"] and not e["stack9"]["entry_authorized"]
                     for e in shared),"mismatched stopped Quest receipts")

    state=restart_state(history,{"archived":True})
    view=reviewed_layout(layout,state.inventory["layer_reviews"])
    prior=reviewed_inventory(card,view,state.inventory,answer,cleared["done_s"])
    # This exact archived build retained the bottom-only review schema.
    # Reproduce its historical evidence before comparing every inventory
    # field. The new session still obtains an independent named answer.
    prior["collaboration_review"].pop("stacks",None)
    last=_read(root,"manual-result.json")
    holds=last["held_conflicts"]
    final=_read(root,"review_05/preflight.json")
    _require(last["status"]==shared[-1]["stack9"]["status"]=="MANUAL_REPORTED"
             and not any(last[k] for k in ("task","motion_authorized","entry_authorized","complete","placement_verified"))
             and last["done_at_s"]==events[-2]["cutoff"]==final["after_monotonic_s"]
             and not final["preflight_passed"] and final["pending_placement"] is None
             and last["scene_issue"]==final["motion_blocker"]==events[-1]["reason"]
             and holds and holds==final["held_conflicts"]==shared[-1]["stack9"]["held_conflicts"]
             and all(h["region"]=="unbound" for h in holds),"missing unresolved obstacles")
    for i in range(3):
        waiting,request,discard=events[3+i*5:6+i*5]
        ready=_read(root,f"ready_{i+1:02d}/preflight.json")
        rejected=_read(root,f"resume_{i+1:02d}/preflight.json")
        _require(waiting["named_review"] and waiting["move"]==ready["plan"]["moves"][0]
                 and waiting["move"]["color"]==plan["color"]=="blue"
                 and waiting["move"]["site"]==plan["site"] and waiting["move"]["layer"]==3
                 and not rejected["preflight_passed"] and not rejected["pending_placement"]
                 and request["cutoff"]==rejected["after_monotonic_s"]
                 and discard["reason"]==rejected["motion_blocker"]
                 and rejected["held_conflicts"]==shared[5+2*i]["stack9"]["held_conflicts"],
                 "unmatched discarded grant")
    wanted={h["observed_at_s"]:[] for h in holds}
    for h in holds:
        wanted[h["observed_at_s"]].append(h)
    rows=[]
    with _file(root,"tracks.jsonl").open(encoding="utf8") as stream:
        for row in map(json.loads,stream):
            stamp=row["observed_at_s"]
            during=cleared["done_s"]<stamp<=cleared["observed_at_s"]
            if not during and stamp not in wanted:
                continue
            _require(row["frame_id"]==layout["frame"] and row["calibration_id"]==layout["calibration_id"],
                     "unbound post-clearance frame")
            if during:
                rows.append(row)
            for h in wanted.pop(stamp,()):
                _require(any(t["xyz_mm"]==h["xyz_mm"] and t["color"]==h["color"] for t in row["tracks"]),
                         "unmatched obstacle position")
    _require(not wanted and len(rows)==7,"missing clearance or obstacle observations")
    change=analyze(view,prior,rows,after=cleared["done_s"],now=cleared["monotonic_s"])
    inv=change.inventory
    unresolved=[h for h in history["holds"] if not conflict_resolved(h,inv)]
    _require(unresolved==[p["observation"] for p in cleared["remote_obstacle_checks"]],
             "unaccounted prior obstacle")
    inv["held_conflicts"]=[]
    measured=accept_intervention(card,view,read_json(DEFAULT_STATION)["robot"]["gripper_geometry"],
                                 state.inventory,inv,change,rows,cleared["done_s"],cleared["monotonic_s"])
    _require(all(cleared[k]==v for k,v in measured.items()) and measured["after_mm"]==plan["source_mm"]
             and inv==_read(root,"review_01/preflight.json")["inventory_evidence"],
             "archived clearance does not match measurements")
    receipt=_binding_receipt(root,pre,manifest,records,events)
    receipt.update(collaboration_sha256=_digest(log))
    return _snapshot(root,layout,inv,holds+unresolved,history["operator_turns"],history["verified_placements"],
                     dict(card,cleared_mm=measured["after_mm"]),receipt)


def _verify_seam_inventories(layout,view,history,card,turn,invs,observations,age):
    from .stack9_collaboration import reviewed_inventory
    from .stack9_disturbance import analyze
    from .stack9_incremental import conflict_resolved, reconcile
    from .stack9_restore import restart_state

    archived=restart_state(history,{"offline":True})
    previous=reviewed_inventory(card,view,archived.inventory,turn["operator_report"],turn["done_s"])
    for i,inv in enumerate(invs):
        rows=[r for stamp,r in observations.items() if inv["first_exposure_s"]<=stamp<=inv["observed_at_s"]]
        _require(len(rows)==7,"missing inventory observations")
        dt=dict(after=turn["done_s"] if i==0 else previous["observed_at_s"],
                now=inv["observed_at_s"],max_age_s=age)
        current=reconcile(view,previous,rows,**dt)
        if i==0:
            change=analyze(view,previous,rows,merged=current,**dt)
            current=change.inventory
            _require(change.events==turn["events"] and all(conflict_resolved(h,current) for h in archived.holds),
                     "unverified S4 disturbance or outstanding earlier obstacle")
        else:
            _require(not current["relocations"],"unexpected pre-transfer displacement")
        _require(all(current[k]==inv[k] for k in ("tracks","layer_reviews","held_slots",
                    "observations_per_position","collaboration_review","relocations")),
                 "inconsistent logged inventory")
        previous=current


def _seam_turn(root,layout,records,events,history,turn):
    """Check the old Quest answer, its exact revision and the discarded authorizations."""
    with _file(root,"shared-events.jsonl").open(encoding="utf8") as stream:
        shared=list(map(json.loads,stream))
    with _file(root,"quest-operator.jsonl").open(encoding="utf8") as stream:
        quest=[e for e in map(json.loads,stream) if e["event"]=="accepted"]
    answer=turn["operator_report"]
    session=answer["question"]["session_id"]
    commands=[e for e in events if e["state"] in ("DONE","RESUME_REQUEST")]
    _require(len(shared)==16 and shared[-1]==_read(root,"shared-state.json")
             and [e["revision"] for e in shared]==list(range(1,17))
             and all(e["color_sort_session_id"]==session and e["frame_id"]==layout["frame"]
                     and e["stack9"]["calibration_id"]==layout["calibration_id"]
                     and e["stack9"]["motion_authorized"] is False
                     and e["stack9"]["entry_authorized"] is False for e in shared)
             and shared[1]["stack9"]["held_conflicts"]==history["holds"]
             and shared[1]["stack9"]["confirmation"]==answer["question"]
             and shared[2]["stack9"]["last_report"]==shared[-1]["stack9"]["last_report"]==answer
             and answer["question"]["collaboration_turn"]==events[1]["review_request"]==events[2]["question"]
             and answer["question"]["revision"]==2 and answer["motion_authorized"] is False
             and answer["entry_authorized"] is False and 0<answer["threshold"]<=answer["evidence"]
             and answer["done_at_s"]==turn["done_s"]==events[1]["cutoff"]
             and [q["revision"] for q in quest]==[2,5,12,14]
             and len({q["request_id"] for q in quest})==4
             and all(q["decision"]==e["state"].removesuffix("_REQUEST") and q["cutoff"]==e["cutoff"]
                     and q["color_sort_session_id"]==session and "quest/"+q["device"] in answer["reporters"]
                     and shared[q["revision"]-1]["stack9"]["status"]==(
                          "READY" if q["decision"]=="RESUME" else "HUMAN_TAKEOVER")
                     for q,e in zip(quest,commands))
             and records[7]["monotonic_s"]<=quest[0]["logged_perf_s"]<quest[1]["logged_perf_s"]
                 <records[8]["monotonic_s"]<records[-1]["monotonic_s"]
                 <quest[2]["logged_perf_s"]<quest[3]["logged_perf_s"]
                 <_events(root,"rdk-link.jsonl")[-1]["monotonic_s"],
             "unbound Quest report or interleaved transfer")
    return shared[-1]


def _seam_stop(root,layout,registration,rig_path):
    """Read the legacy no-checkpoint ordinary stop after a verified S4 repair.

    Import no motion, pose, operator grant or stale review. Require independent
    records for every closed segment, both releases and all unexplained points.
    """
    from tools.rizon_station_route import poses
    from tools.stack9_station_task import verified_task_home
    from .stack9_scene import StationaryScene
    from .stack9_station_profile import footprint_info, survey_for
    pre,manifest=_binding(root,layout,registration,rig_path)
    records,events=_stopped(root,True,last_blue_report=True)
    log=_events(root,"collaboration.jsonl")
    _require(manifest["source_sha256"].get("holosync/stack9_collaboration_restart.py")==_SEAM_STOP_BUILD
             and pre["source"]=="live_checkpoint_review" and pre["motion_authorized"] is False
             and not pre["preflight_passed"] and _read(root,"nominal_policy.json")==dict(
                 profile=PROFILE,registration=SURVEY,red_qr_mm=list(map(list,RED_QR_MM)),
                 bias_qr_mm=list(BIAS),first_blue="S4",motion_authorized=False)
             and [e["event"] for e in log]==["progress_restored","operator_prompt","turn_observed",
                 "plan_ready","placement_verified","s4_rebuilt","placement_verified"]
             and all(e["motion_authorized"] is False and e["entry_authorized"] is False for e in log),
             "unsupported interrupted last-blue history")
    restored,prompt,turn,plan,first,rebuilt,second=log
    parent=Path(pre["checkpoint_source"]).resolve(strict=True)
    history=_read(root,"restart-source.json")
    _require(parent.parent==root.parent and parent.name==restored["source"]
             and parent.name.startswith("pick_") and parent.name<root.name
             and _events(parent,"takeover.jsonl")[-1]["state"]=="COLLABORATION_BLOCKED"
             and history==load_collaboration_checkpoint(parent,layout,registration,rig_path=rig_path)
             and restored["placements"]==len(history["verified_placements"])==9
             and restored["prior_turns"]==len(history["operator_turns"])==2,
             "unverified preceding removal checkpoint")
    saved=_read(root,_FILE)
    original=saved["candidate"]
    witness=_binding_receipt(root,pre,manifest,records[:8],events[:1])
    witness.update(collaboration_sha256=_digest(log[:2]))
    _require(saved["schema"]==_SCHEMA and saved["sha256"]==_digest(original)
             and all(original["evidence"][k]==v for k,v in witness.items())
             and all(v==history[k] for k,v in original.items() if k!="evidence")
             and original["evidence"]["verified_red"]==history["evidence"]["verified_red"]
             and prompt["card"]==dict(history["demo_pause"],review_sites=sorted(history["demo_pause"]["before"]))
             and turn_question(prompt["card"])==events[1]["review_request"]
             and turn["turn"]=="remove_blue" and turn["site"]==plan["site"]=="S4"
             and turn["before"]==prompt["card"]["before"] and turn["after"]==dict(turn["before"],S4=2)
             and plan["color"]=="blue" and events[4]["single_step"] is False
             and events[5]["single_step"] is False and events[5]["folder"]=="resume_01"
             and events[4]["cutoff"]<events[5]["monotonic_s"]<=events[4]["pending_until_s"],
             "unmatched removal or progress snapshot")
    final=_seam_turn(root,layout,records,events,history,turn)
    for index,kind in enumerate(("home","home_open"),1):
        result=_read(root,kind+"/result.json")
        _require(result["status"]=="STOP_CONFIRMED" and result["complete"] and result["exit_code"]==0
                 and result["rdk_segment"]==index and result["rdk_segment_kind"]==records[index*4-1]["kind"],
                 "missing stopped Home receipt")
    motion=_read(root,"resume_01/motion-result.json")
    _require(_read(root,"resume_01/command_result.json")==dict(motion,goal_confirmed=False)
             and motion["complete"] is False and motion["transfer_number"]==len(motion["verified_placements"])==2
             and motion["phase"]=="HANDOFF_STOP" and motion["clean_handoff_stop"] is True
             and motion["status"]=="STOP_CONFIRMED" and motion["exit_code"]==0
             and "panel seam" in motion["stop_reason"]==events[6]["reason"]
             and events[6]["guidance"]["category"]=="vision" and events[8]["guidance"]["category"]=="manual_fallback"
             and all(not e.get("manual_task") and not e.get("review_request") for e in events[6:])
             and events[9]["manual_fallback"] is True,"not a stopped seam review")
    geom=read_json(DEFAULT_STATION)["robot"]["gripper_geometry"]
    age=manifest["config"]["fusion"]["scene_max_age_s"]
    base=root/"resume_01"
    folders=sorted(f.name for f in base.glob("move_*") if f.is_dir())
    with _file(root,"nominal_placements.jsonl").open(encoding="utf8") as stream:
        nominal=list(map(json.loads,stream))
    _require(folders==["move_01_S4_blue","move_02_S2_blue"] and len(nominal)==2,
             "unexpected transfer files")
    manual=_read(root,"manual-result.json")
    holds=deepcopy(manual["held_conflicts"])
    state=final["stack9"]
    _require(manual["status"]==state["status"]=="MANUAL_REPORTED"
             and not manual["task"] and manual["placement_verified"] is False
             and manual["complete"] is False and manual["entry_authorized"] is False
             and manual["motion_authorized"] is False and manual["done_at_s"]==events[9]["cutoff"]
             and state["held_conflicts"]==holds and state["reason"]==manual["scene_issue"]==events[-1]["reason"],
             "inconsistent manual report")
    # Unverified changes from failed rescans remain separate obstacles. Never
    # replace an old, validated support by a contradictory manual-window pose.
    changes=[]
    for i in (2,3):
        failed=_read(root,f"review_{i:02d}/preflight.json")
        _require(failed["preflight_passed"] is False and failed["pending_placement"] is None
                 and failed["after_monotonic_s"]==events[2*i+3]["cutoff"]
                 and failed["motion_blocker"]==events[2*i+4]["reason"]
                 and (i==2 or failed["held_conflicts"]==holds),"unbound failed review")
        for update in failed["review_wait"]["obstacle_updates"]:
            for shift in update["relocations"]:
                changes.append((shift,update["last_exposure_s"]))
    _require(len(changes)==1 and changes[0][0]["color"]=="red","unverified obstacle changes")
    shift,when=changes[0]
    holds.append(dict(region="unbound",color=shift["color"],xyz_mm=shift["after_mm"],observed_at_s=when))
    # Keep only the rows needed for the three inventory windows, the two
    # pick/place checks and the retained positives.
    invs=[]
    windows=[]
    for folder,cut in zip(("review_01","ready_01","resume_01"),
                          (events[1]["cutoff"],plan["monotonic_s"],events[4]["cutoff"])):
        check=_read(root,folder+"/preflight.json")
        inv=check["inventory_evidence"]
        _require(check["registration"]==registration and check["camera_stable"] and check["preflight_passed"]
                 and check["after_monotonic_s"]==cut<inv["first_exposure_s"]<inv["observed_at_s"]
                 and not inv["held_conflicts"] and inv["collaboration_review"]["report"]==turn["operator_report"],
                 "unverified inventory window")
        invs.append(inv)
        windows.append((inv["first_exposure_s"],inv["observed_at_s"]))
    transfers=[]
    for name in folders:
        path="resume_01/"+name+"/"
        task=_read(root,path+"home_task.json")
        camera=_read(root,path+"camera_result.json")
        transfers.append((path,task,camera))
        for ev in (task["check"],camera["camera_check"]):
            rows=ev["evidence"]["window_observations"]
            windows.append((rows[0]["observed_at_s"],rows[-1]["observed_at_s"]))
    wanted={h["observed_at_s"] for h in holds}
    observations={}
    with _file(root,"tracks.jsonl").open(encoding="utf8") as stream:
        for row in map(json.loads,stream):
            stamp=row["observed_at_s"]
            if stamp in wanted or any(lo<=stamp<=hi for lo,hi in windows):
                _require(row["frame_id"]==layout["frame"] and row["calibration_id"]==layout["calibration_id"]
                         and stamp not in observations,"changed or duplicate camera frame")
                observations[stamp]=row
    for h in holds:
        _require(h["region"]=="unbound" and events[7]["cutoff"]<h["observed_at_s"]<=events[-1]["monotonic_s"]
                 and any(t["color"]==h["color"] and t["xyz_mm"]==_point(h)
                         for t in observations[h["observed_at_s"]]["tracks"]),"unbound obstacle evidence")
    view=reviewed_layout(layout,history["inventory"]["layer_reviews"])
    _verify_seam_inventories(layout,view,history,prompt["card"],turn,invs,observations,age)
    inv=deepcopy(invs[-1])
    acknowledgements=[]
    for i,((path,task,camera),release) in enumerate(zip(transfers,(first,second)),1):
        issued=_read(root,path+"planned.json")
        result=_read(root,path+"command_result.json")
        step=_read(root,f"resume_01/station_{i:02d}/work/motion-result.json")
        move=task["move"]
        site=move["site"]
        cut=camera["after_transfer_monotonic_s"]
        _require(task["number"]==i and task["inventory"]==inv and task["origin"]=="station_home"
                 and task["scene_policy"]=="home_to_home" and task["motion_authorized"] is False
                 and move==issued["move"] and task["path"]==issued["path"] and issued["registration"]==registration
                 and motion["verified_placements"][i-1]==dict(
                     part=i,site=site,layer=3,color="blue",object_id=move["object_id"])
                 and move["color"]==release["color"]=="blue" and move["layer"]==step["layer"]==result["layer"]==3
                 and site==("S4","S2")[i-1]==result["requested_site"]==step["requested_site"]==release["site"]
                 and result["complete"] and result["status"]=="returned_station_home"
                 and verified_task_home(step,poses(stack9=True))
                 and step["rdk_segment"]==i+2 and step["transfer_number"]==i
                 and task["exposure_s"]<=task["committed_at_s"]<=_takeover_clock(records[4*(i+1)])
                 and _takeover_clock(records[4*(i+2)-1])<=cut<release["observed_at_s"]<=release["monotonic_s"]
                 and camera["placement_seen"] and release["source"]=="camera",
                 "unverified station Home task")
        acknowledgements.extend(step["acknowledged"])
        for placed,check in ((False,task["check"]),(True,camera["camera_check"])):
            proof=check["evidence"]
            rows=proof["window_observations"]
            scene=StationaryScene(view,max_age_s=age)
            stamps=[e["observed_at_s"] for e in rows]
            _require(stamps==[s for s in observations if stamps[0]<=s<=stamps[-1]]
                     and check["valid"] and proof["stable_cohorts"]==proof["required_cohorts"]==len(rows)==7
                     and proof["last_exposure_s"]==stamps[-1]==(release["observed_at_s"] if placed else task["exposure_s"])
                     and proof["source_id"]==move["object_id"] and proof["site"]==site,
                     "missing or changed transfer evidence")
            for stamp in stamps:
                scene.add(observations[stamp])
            _,validated=scene.local_inspection(geom,move,placed=placed,now=proof["checked_at_s"],
                                              newer_than=cut if placed else None,review_inventory=inv)
            def roles(items):
                return [(t["object_id"],t["color"],t["xyz_mm"]) for t in items]
            _require(validated["valid"] and all(roles(r["tracks"])==roles(observations[s]["tracks"])
                                                for r,s in zip(rows,stamps))
                     and roles(validated["evidence"]["measured_roles"])==roles(proof["measured_roles"]),
                     "unconfirmed source or placement")
        measured=proof["measured_roles"][-1]
        sample=nominal[i-1]
        _require(all(sample[k]==move[k] for k in ("site","layer","color"))
                 and sample["observed_at_s"]==release["observed_at_s"]==camera["scene"]["observed_at_s"]
                 and sample["source"]=="camera" and sample["motion_authorized"] is False
                 and sample["measured_ots_mm"]==measured["xyz_mm"]
                 and sample["command_ots_mm"]==[1000*x for x in move["place_center_ots_m"]]
                 and sample["predicted_ots_mm"]==(1000*validate_nominal_move(view,move)).tolist(),
                 "changed placement evidence")
        record_placed(inv,move,measured,release["observed_at_s"],scene.tolerance_mm)
    _require(motion["acknowledged"]==acknowledgements and motion["station_home_sample"]==step["station_home_sample"],
             "inconsistent controller acknowledgements")
    tracks={t["object_id"]:t for t in final["tracks"]}
    _require(len(tracks)==len(final["tracks"])==12 and shift["slot"] in tracks,
             "unbound final inventory")
    for t in inv["tracks"]:
        other=tracks[t["object_id"]]
        moved=t["object_id"]==shift["slot"]
        _require(other["color"]==t["color"] and (not moved or t["xyz_mm"]==shift["before_mm"])
                 and other["last_seen"]==(when if moved else t["measured_at_s"])
                 and other["world_position"]==[v/1000 for v in (shift["after_mm"] if moved else t["xyz_mm"])],
                 "changed final inventory")
    card=last_blue_card(view,inv)
    _require(card and card["site"]=="S3" and card["before"]==state["site_prefix_layers"]
             and card["source_mm"]==events[6]["guidance"]["markers"][0]["xyz_mm"]
             and footprint_info(layout,survey_for(layout),[v/1000 for v in card["source_mm"]])["issue"]=="panel seam",
             "unmatched last source at the seam")
    receipt=_binding_receipt(root,pre,manifest,records,events)
    receipt.update(collaboration_sha256=_digest(log))
    return _snapshot(root,layout,inv,holds,history["operator_turns"]+[turn],
                     history["verified_placements"]+[first,second],card,receipt,recovery=rebuilt)


def _green_questions(view, inventory, exposures, move):
    """Corroborate two possible green changes. Never apply either to the map."""
    import numpy as np
    from .stack9_column import ColumnRules

    columns, levels = _columns_now(view, inventory)
    sites = {s["id"]:1000*np.asarray(s["surface_center_xyz"]) for s in view["sites"]
             if levels[s["id"]] == 1}
    slots = {slot for column in columns.values() for slot in column}
    by_id = {t["object_id"]:t for t in inventory["tracks"]}
    loose = [t["xyz_mm"] for t in by_id.values() if t["color"]=="green" and t["object_id"] not in slots]
    rules = ColumnRules(view)
    tolerance = min(rules.height, rules.planar)
    source = [1000*x for x in move["source_center_ots_m"]]
    stamps = [row["observed_at_s"] for row in exposures]
    _require(sorted(levels.values()) == [1,1,2,2] and move["site"] in sites
             and len(loose) == 2 and sum(math.dist(source,p)<=tolerance for p in loose)==1
             and len(exposures)==7 and stamps==sorted(set(stamps)) and all(map(math.isfinite,stamps)),
             "ambiguous last two green sources or destinations")
    for row in exposures:
        tracks = row["tracks"]
        _require(row["frame_id"]==view["frame"] and row["calibration_id"]==view["calibration_id"]
                 and not any(rules.lateral(np.subtract(_point(t),p))<=rules.side/2
                             for t in tracks for p in [source, *loose]),
                 "green source occupied or archived calibration changed")
        for site, origin in sites.items():
            hits = [t for t in tracks if rules.candidate(np.subtract(t["xyz_mm"],origin),1,site)]
            base = by_id[columns[site][0]]
            _require(len(hits)==1 and hits[0]["color"]=="green"
                     and hits[0].get("visible",True) and hits[0].get("evidence")!="held_obstacle"
                     and rules.aligned(base["xyz_mm"],hits[0]["xyz_mm"])
                     and rules.aligned(inventory["layer_reviews"][site]["xyz_mm"],hits[0]["xyz_mm"]),
                     "missing independent green evidence at "+site)


def _pending_green_turn(root, layout, registration, rig_path):
    """Interrupted third robot green with the remaining green already relocated.

    Both greens remain at their original slots in the archived map. Live
    confirmation of the robot release must precede the separate operator
    turn. Unscoped historical DONE events cannot confirm either one.
    """
    from tools.rizon_station_route import poses
    from tools.stack9_station_task import verified_task_home
    from .stack9_base_recheck import recheck_bases
    from .stack9_progress import _capture_rows, _initial_scene, _load

    pre, manifest = _binding(root,layout,registration,rig_path)
    records, events = _stopped(root,closed=True)
    _require(len(records)==12 and events[-1]["state"]=="MANUAL_REPORTED"
             and not (root/_FILE).exists() and not (root/"restart-source.json").exists()
             and _read(root, "nominal_policy.json") == dict(
                 profile=PROFILE, registration=SURVEY, red_qr_mm=list(map(list,RED_QR_MM)),
                 bias_qr_mm=list(BIAS), first_blue="S4", motion_authorized=False),
             "expected one completed nominal task and an unresolved handoff")
    candidate = _pending_release(root,layout,pre,records,events)
    site = candidate["pending"]["site"]
    directory = f"move_01_{site}_green/"
    task = _read(root,directory+"home_task.json")
    move = task["move"]
    camera = _read(root,directory+"camera_result.json")
    _require(move["color"]=="green" and move["layer"]==2 and task["inventory"]==pre["inventory_evidence"]
             and verified_task_home(_read(root,"station_01/work/motion-result.json"),poses(stack9=True))
             and _takeover_clock(records[-1]) <= camera["after_transfer_monotonic_s"]
             and not any((root/name).exists() for name in ("progress.json",directory+"progress.json")),
             "missing pending middle-layer release at Home")
    log = _events(root,"collaboration.jsonl")
    start = log[0]
    parent = Path(pre["base_recheck_source"])
    _require(len(log)==1 and start["event"]=="bases_rechecked"
             and start["motion_authorized"] is False and start["entry_authorized"] is False
             and parent.parent==root.parent and parent.name.startswith("pick_")
             and parent.resolve(strict=True).parent==root.parent and str(parent)==start["source"],
             "invalid previous camera session or unexpected collaboration event")
    saved = _load(parent.resolve(),layout,registration,rig_path,{root})
    captures = _capture_rows(root)
    initial, windows = _initial_scene(layout,manifest,captures,start["observed_at_s"])
    view, inv = recheck_bases(layout,saved,initial,windows=windows)
    columns, levels = _columns_now(view,inv)
    _require(inv==task["inventory"] and levels==start["levels"]==saved["levels"]==pre["rechecked_layers"]
             and len(saved["releases"])==6 and sorted(levels.values())==[1,1,2,2] and levels[site]==1
             and _takeover_clock(records[7]) < inv["first_exposure_s"]
             and inv["observed_at_s"] <= start["monotonic_s"] <= _takeover_clock(records[8])
             and set(candidate["evidence"]["verified_red"])=={slots[0] for slots in columns.values()},
             "six-placement history differs from the measured departure map")
    validate_nominal_move(view,move)
    shared = _read(root,"shared-state.json")
    board = shared["stack9"]
    tracks = {t["object_id"]:t for t in shared["tracks"]}
    _require(board["status"]=="MANUAL_REPORTED" and board["site_prefix_layers"]==levels
             and board["calibration_id"]==layout["calibration_id"] and board["layer_reviews"]==saved["reviews"]
             and board["held_conflicts"]==candidate["holds"] and not board["step"] and not board.get("last_report")
             and board["reason"]==events[-1]["reason"] and shared["frame_id"]==layout["frame"]
             and len(tracks)==len(shared["tracks"])==len(inv["tracks"])
             and all(tracks[t["object_id"]]["color"]==t["color"]
                     and tracks[t["object_id"]]["last_seen"]==t["measured_at_s"]
                     and tracks[t["object_id"]]["world_position"]==[v/1000 for v in t["xyz_mm"]]
                     for t in inv["tracks"]),
             "different shared progress, release or outstanding conflicts")
    with _file(root,"quest-operator.jsonl").open(encoding="utf8") as stream:
        answers = [r for r in map(json.loads,stream) if r["event"]=="accepted"]
    with _file(root,"shared-events.jsonl").open(encoding="utf8") as stream:
        history = list(map(json.loads,stream))
    prompts = [r for r in history if r["stack9"]["status"]=="HUMAN_TAKEOVER"]
    done = events[1:-1:2]
    _require(history[-1]==shared and len(answers)==len(prompts)==len(done)
             and [h["revision"] for h in history]==list(range(1,len(history)+1))
             and all(h["color_sort_session_id"]==shared["color_sort_session_id"]
                     and h["stack9"]["motion_authorized"] is False and h["stack9"]["entry_authorized"] is False
                     for h in history)
             and len({a["request_id"] for a in answers if a["request_id"]})==len(done),
             "inconsistent or repeated Quest responses")
    for i,(prompt,answer,event) in enumerate(zip(prompts,answers,done,strict=True)):
        _require(prompt["color_sort_session_id"]==answer["color_sort_session_id"]==shared["color_sort_session_id"]
                 and prompt["revision"]==answer["revision"] and answer["decision"]=="DONE"
                 and answer["cutoff"]==event["cutoff"] and event["review_request"] is None
                 and events[2*i]["review_request"] is None and not prompt["stack9"].get("confirmation")
                 and prompt["stack9"]["step"]=={k:move[k] for k in ("site","layer","color","object_id")},
                 "quest response belongs to a different placement review")
        stamps = [t for t in captures if event["cutoff"]<t<=events[2*i+2]["monotonic_s"]][:7]
        _green_questions(view,inv,[captures[t] for t in stamps],move)
    candidate["pending"].update({k:deepcopy(move[k]) for k in ("nominal_stack","support_centers_ots_m")})
    candidate["inventory"]["layer_reviews"] = deepcopy(saved["reviews"])
    candidate["evidence"].update(_binding_receipt(root,pre,manifest,records,events),
                                 collaboration_sha256=_digest(log),quest_sha256=_digest(answers))
    candidate.update(pending_turn=True,operator_turns=[],verified_placements=saved["releases"])
    return candidate


def _nine_answers(root,layout,records,events,log,closed):
    """Bind each answer to its actual Quest revision, never to an inferred prompt."""
    from .stack9_shared import require_named_report
    with _file(root,"quest-operator.jsonl").open(encoding="utf8") as stream:
        quest=[q for q in map(json.loads,stream) if q["event"]=="accepted"]
    with _file(root,"shared-events.jsonl").open(encoding="utf8") as stream:
        shared=list(map(json.loads,stream))
    commands=[e for e in events if e["state"] in ("DONE","RESUME_REQUEST")]
    session=shared[0]["color_sort_session_id"]
    _require(len(commands)==len(quest)==7 and len(shared)==23
             and shared[-1]==_read(root,"shared-state.json")
             and shared[-1]["stack9"]["status"]=="STOPPED" and not shared[-1]["stack9"]["step"]
             and [s["revision"] for s in shared]==list(range(1,24))
             and all(s["color_sort_session_id"]==session and s["frame_id"]==layout["frame"]
                     and s["stack9"]["calibration_id"]==layout["calibration_id"]
                     and not s["stack9"]["motion_authorized"] and not s["stack9"]["entry_authorized"]
                     for s in shared)
             and [q["revision"] for q in quest]==[2,5,8,12,15,18,21]
             and len({q["request_id"] for q in quest if q["request_id"]})==7
             and all(a["logged_perf_s"]<b["logged_perf_s"] for a,b in zip(quest,quest[1:]))
             and records[7]["monotonic_s"]<quest[0]["logged_perf_s"]
                 <quest[2]["logged_perf_s"]<records[8]["monotonic_s"]
                 <records[-1]["monotonic_s"]<quest[3]["logged_perf_s"]
                 <quest[-1]["logged_perf_s"]<closed["monotonic_s"],
             "inconsistent Quest history or interleaved command")
    for q,e in zip(quest,commands,strict=True):
        rev=q["revision"]
        prompt=shared[rev-1]["stack9"]
        _require(q["decision"]==e["state"].removesuffix("_REQUEST")
                 and q["color_sort_session_id"]==session and q["cutoff"]==e["cutoff"]
                 and prompt["status"]==("READY" if q["decision"]=="RESUME" else "HUMAN_TAKEOVER"),
                 "wrong operator decision or prompt")
        if q["decision"]=="DONE":
            answer=shared[rev]["stack9"]["last_report"]
            require_named_report(e["review_request"],answer,q["cutoff"])
            _require(answer["question"]==prompt["confirmation"] and answer["question"]["revision"]==rev
                     and answer["question"]["session_id"]==session
                     and "quest/"+q["device"] in answer["reporters"],"unbound Quest evidence")
    _require(all(log[i]["operator_report"]==shared[j]["stack9"]["last_report"]
                 for i,j in ((3,5),(9,15),(13,18)))
             and all(turn_question(log[i]["card"])==events[j]["review_request"]
                     for i,j in ((2,4),(6,10),(8,12),(11,15))),
             "unmatched green, loose-blue or clearance answer")
    return shared,quest


def _nine_inventory(root,layout,registration,manifest,records,events,log,shared,parent,saved,captures):
    """Rebuild the two green receipts, S4 release and both changes to the loose blues."""
    from .stack9_collaboration import reviewed_inventory
    from .stack9_collision_demo import accept_intervention
    from .stack9_disturbance import analyze
    from .stack9_incremental import reconcile, conflict_resolved
    from .stack9_layer_review import layer_question,answer_layer
    from .stack9_restore import restart_state
    from .stack9_scene import StationaryScene
    from tools.stack9_station_task import verified_task_home
    from tools.rizon_station_route import poses
    geometry=read_json(DEFAULT_STATION)["robot"]["gripper_geometry"]
    age=manifest["config"]["fusion"]["scene_max_age_s"]
    def window(stamp):
        stamps=[t for t in captures if t<=stamp][-7:]
        _require(len(stamps)==7 and stamps[-1]==stamp and stamp-stamps[0]<=age
                 and all(captures[t]["frame_id"]==layout["frame"]
                         and captures[t]["calibration_id"]==layout["calibration_id"] for t in stamps),
                 "missing or mismatched camera exposures")
        return [captures[t] for t in stamps]
    def scene(view,stamp):
        result=StationaryScene(view,max_age_s=age)
        for frame in window(stamp):
            result.add(frame)
        return result
    state=restart_state(parent,{"offline":True})
    current=state.inventory
    view=reviewed_layout(layout,current["layer_reviews"])
    request=events[0]["review_request"]
    before=scene(view,request["items"][0]["observed_at_s"])
    _require(request==events[1]["review_request"]==layer_question(before,geometry,current,state.pending,
             after=_takeover_clock(records[7]),now=events[0]["monotonic_s"]),"unverified green question")
    stamp=log[1]["observed_at_s"]
    measured,receipt,view=answer_layer(scene(view,stamp),geometry,current,state.pending,request,
                                      cutoff=events[1]["cutoff"],now=events[2]["monotonic_s"])
    receipt.update(operator_report=shared[2]["stack9"]["last_report"],red_receipt=current["layer_reviews"]["S4"])
    _require(_read(root,"review_01/placement.json")==dict(move=state.pending,measured=measured,
             human_review=receipt,observed_at_s=stamp),"changed S4 green evidence")
    record_placed(current,state.pending,measured,stamp,current["tolerance_mm"])
    current["layer_reviews"]["S4"]=receipt
    def human(prior,index,action,*,scatter=False):
        card,turn=log[index]["card"],log[action]
        prior=reviewed_inventory(card,view,prior,turn["operator_report"],turn["done_s"])
        samples=window(turn["observed_at_s"])
        change=analyze(view,prior,samples,after=turn["done_s"],now=turn["monotonic_s"],
                       max_age_s=age,**({"loose_set_color":"blue"} if scatter else {}))
        inv=change.inventory
        inv["held_conflicts"]=[]
        if turn["event"]=="collision_cleared":
            proof=accept_intervention(card,view,geometry,prior,inv,change,samples,turn["done_s"],turn["monotonic_s"])
            _require(all(turn[k]==v for k,v in proof.items()),"unverified loose-blue clearance")
        else:
            _require(change.events==turn["events"],"changed operator relocation")
        return inv
    def verify_departure(prior,number,site,wait):
        for name in ("review","ready","resume"):
            p=_read(root,f"{name}_{number:02d}/preflight.json")
            move,=p["plan"]["moves"]
            validate_nominal_move(view,move)
            if name!="review":
                prior=reconcile(view,prior,window(p["observed_at_s"]),after=p["after_monotonic_s"],
                                now=p["local_evidence"]["checked_at_s"],max_age_s=age)
                _require(not prior["relocations"],"unexpected displacement before RESUME")
                prior["held_conflicts"]=[]
            _require(p["stack_layout"]==view and p["registration"]==registration and p["preflight_passed"]
                     and not p["digital_twin"]["blocked"] and p["inventory_evidence"]==prior
                     and (move["color"],move["site"],move["layer"])==("blue",site,3)
                     and (name!="ready" or move==events[wait]["move"]),"unbound blue plan or inventory")
        folder=f"resume_{number:02d}"
        planned=_read(root,folder+f"/move_01_{site}_blue/planned.json")
        _require(p["resume_proposal"]==events[wait]["move"] and p["after_monotonic_s"]==events[wait+1]["cutoff"]
                 and events[wait+2]["folder"]==folder and planned["move"]==move
                 and planned["observed_at_s"]==prior["observed_at_s"] and planned["registration"]==registration,
                 "changed RESUME proposal")
        return prior,move
    current=human(current,2,3)
    _require(all(conflict_resolved(h,current) for h in state.holds),"unresolved prior obstacle")
    current,move=verify_departure(current,2,"S4",6)
    folder="resume_02/move_01_S4_blue/"
    task=_read(root,folder+"home_task.json")
    work=_read(root,"resume_02/station_01/work/motion-result.json")
    motion=_read(root,"resume_02/motion-result.json")
    camera=_read(root,folder+"camera_result.json")
    proof=camera["camera_check"]["evidence"]
    stamp=log[5]["observed_at_s"]
    after=camera["after_transfer_monotonic_s"]
    _require(task["inventory"]==current and task["move"]==move and work["rdk_segment"]==3
             and work["requested_site"]=="S4" and work["layer"]==3 and verified_task_home(work,poses(stack9=True))
             and motion["status"]=="STOP_CONFIRMED" and motion["clean_handoff_stop"] is True
             and work["acknowledged"]==motion["acknowledged"]
             and motion["verified_placements"]==[dict(part=1,site="S4",layer=3,color="blue",object_id=move["object_id"])]
             and _read(root,"resume_02/command_result.json")==dict(motion,goal_confirmed=False)
             and _read(root,folder+"command_result.json")==dict(complete=True,status="returned_station_home",
                                                               requested_site="S4",layer=3)
             and camera["placement_seen"] and camera["camera_check"]["valid"]
             and _takeover_clock(records[-1])<=after<stamp<=proof["checked_at_s"]<=log[5]["monotonic_s"],
             "missing verified S4 transfer and stopped Home")
    _,check=scene(view,stamp).local_inspection(geometry,move,placed=True,now=proof["checked_at_s"],
                                              newer_than=after,review_inventory=current)
    _require(check["valid"] and all(check["evidence"][k]==proof[k] for k in
             ("measured_roles","window_observations","site","layer","last_exposure_s")),"invalid S4 placement")
    record_placed(current,move,proof["measured_roles"][-1],stamp,current["tolerance_mm"])
    progress=_read(root,"resume_02/progress.json")
    _require(progress==_read(root,folder+"progress.json") and current==progress["inventory"]
             and progress["releases"]==saved["verified_placements"] and progress["levels"]==log[9]["before"],
             "inconsistent post-S4 progress")
    current=human(current,8,9,scatter=True)
    _require(_snapshot(root,layout,current,[],saved["operator_turns"],saved["verified_placements"],
                       log[11]["card"],{k:v for k,v in saved["evidence"].items() if k not in
                       ("prior_hits","verified_red")})==saved,"changed pre-clearance snapshot")
    current=human(current,11,13)
    current,move=verify_departure(current,5,"S1",17)
    return current,view,move,geometry


def _nine_not_started(root,layout,registration,rig_path):
    """Import the archived, uncommitted second blue after the S4 placement."""
    from .stack9_progress import _capture_rows
    from .stack9_scope import TransferScope
    pre,manifest=_binding(root,layout,registration,rig_path)
    records,events=_stopped(root,True,not_started_review=True)
    log=_events(root,"collaboration.jsonl")
    closed=_events(root,"rdk-link.jsonl")[-1]
    _require(pre["source"]=="live_checkpoint_review" and pre["motion_authorized"] is False
             and not pre["preflight_passed"] and _read(root,"nominal_policy.json")==dict(
                 profile=PROFILE,registration=SURVEY,red_qr_mm=list(map(list,RED_QR_MM)),
                 bias_qr_mm=list(BIAS),first_blue="S4",motion_authorized=False)
             and [e["state"] for e in events[:-6]]==[
                 "HUMAN_TAKEOVER","DONE","HUMAN_CONFIRMED","HUMAN_TAKEOVER","DONE","HUMAN_CONFIRMED",
                 "WAIT_RESUME","RESUME_REQUEST","RESUME_VERIFIED","HUMAN_TAKEOVER","DONE",
                 "HUMAN_TAKEOVER","DONE","HUMAN_CONFIRMED"]
             and [x["event"] for x in log]==[
                 "progress_restored","placement_verified","operator_prompt","turn_observed","plan_ready",
                 "placement_verified","operator_prompt","review_rejected","operator_prompt","turn_observed",
                 "collision_preview","operator_prompt","collision_preview","collision_cleared","plan_ready"]
             and all(not x["entry_authorized"] and not x["motion_authorized"] for x in log)
             and log[10]["card"]==log[11]["card"] and log[10]["hold"]==events[14]["hold"]
             and log[12]["card"] is None and log[12]["hold"] is None
             and log[13]["after_mm"]==log[14]["source_mm"] and log[14]["site"]=="S1"
             and _takeover_clock(records[7])<=events[0]["monotonic_s"]
             and events[8]["monotonic_s"]<=_takeover_clock(records[8])
             and _takeover_clock(records[-1])<=events[9]["monotonic_s"],
             "unexpected 9/12 collaboration history")
    reason="Observation conflicts with unaccounted_red clearance or occupancy at S1"
    folder="resume_05/"
    stopped=dict(complete=False,status="NOT_STARTED",stop_reason=reason)
    motion=dict(stopped,acknowledged=[],verified_placements=[],transfer_number=1,
                route="station-home",mode="camera-stack-batch")
    _require(_read(root,folder+"motion-result.json")==motion
             and _read(root,folder+"command_result.json")==dict(motion,goal_confirmed=False)
             and _read(root,folder+"move_01_S1_blue/command_result.json")==dict(stopped,requested_site="S1",layer=3)
             and not any((root/folder).glob("station_*")) and not (root/folder/"progress.json").exists()
             and not any((root/folder).glob("move_*/home_task.json"))
             and not any((root/folder).glob("move_*/camera_result.json")),
             "second blue might have started")
    parent=Path(pre["checkpoint_source"]).resolve(strict=True)
    _require(parent.parent==root.parent and parent.name.startswith("pick_") and parent.name<root.name
             and parent.name==log[0]["source"] and _events(parent,"takeover.jsonl")[-1]["state"]=="MANUAL_REPORTED",
             "invalid green source session")
    history=load_collaboration_checkpoint(parent,layout,registration,rig_path=rig_path)
    _require(history.get("pending_turn") and history==_read(root,"restart-source.json")
             and log[0]["placements"]==6 and log[0]["prior_turns"]==0,"wrong green recovery")
    receipt=_binding_receipt(root,pre,manifest,records,events[:-5])
    receipt.update(collaboration_sha256=_digest(log[:-3]))
    saved=_load_stopped(root,layout,pre,manifest,records,events[:-5],log[:-3],receipt,False)
    _require(saved["verified_placements"]==history["verified_placements"]+[log[1],log[5]]
             and saved["operator_turns"]==[log[3],log[9]],"mismatched green or blue progress")
    shared,quest=_nine_answers(root,layout,records,events,log,closed)
    captures=_capture_rows(root)
    inv,view,move,geometry=_nine_inventory(root,layout,registration,manifest,records,events,log,shared,
                                           history,saved,captures)
    tail=[r for t,r in captures.items() if t>inv["observed_at_s"]]
    _require(tail and all(r["frame_id"]==layout["frame"] and r["calibration_id"]==layout["calibration_id"]
             and not r.get("obstacle_conflicts") for r in tail),"missing or inconsistent stop observations")
    # The legacy NOT_STARTED receipt lacks a frame ID. Retain every disputed
    # remote red in the tail until a *new* named check and seven fresh frames.
    raw=TransferScope(view,geometry,move).review(inv,tail,hidden_base=True)["conflicts"]
    _require(raw and all(h["region"]=="unaccounted_red" and h["color"]=="red" for h in raw),
             "unexpected obstacle in the interrupted task")
    holds=[dict(h,region="unbound") for h in raw]
    card=cleared_review_card(saved["demo_pause"],inv,log[13]["after_mm"])
    _require(card and shared[-1]["stack9"]["site_prefix_layers"]==card["before"]
             and shared[-1]["stack9"]["observed_at_s"]==inv["observed_at_s"],
             "ambiguous cleared blue or final board")
    receipt.update(collaboration_sha256=_digest(log),handoff_sha256=_digest(events),quest_sha256=_digest(quest))
    return _snapshot(root,layout,inv,holds,saved["operator_turns"],saved["verified_placements"],card,receipt)


def load_collaboration_checkpoint(path,layout,registration,*,rig_path=None):
    """Read before opening a controller session. Never return an old joint sample."""
    try:
        root = Path(path).resolve(strict=True)
        status=_events(root,"takeover.jsonl")[-1]["state"]
        blocked=status=="COLLABORATION_BLOCKED"
        if status=="RESUME_VERIFIED":
            result=_nine_not_started(root,layout,registration,rig_path)
        elif status=="MANUAL_REPORTED":
            last = _events(root,"collaboration.jsonl")[-1]["event"]
            if last=="bases_rechecked":
                result=_pending_green_turn(root,layout,registration,rig_path)
            elif last=="placement_verified":
                result=_seam_stop(root,layout,registration,rig_path)
            else:
                result=_discarded_clearance(root,layout,registration,rig_path)
        else:
            pre,manifest,records,events,log,receipt = _audit(root,layout,registration,rig_path,
                                                           closed=True,blocked=blocked)
            result=_load_stopped(root,layout,pre,manifest,records,events,log,receipt,blocked)
        ledger = _read(root,"collaboration-result.json")
        _require(not ledger["task_complete"] and not ledger["demonstrated"]
                 and ledger["operator_turns"]==result["operator_turns"]
                 and ledger["verified_placements"]==result["verified_placements"]
                 and ledger.get("recovery")==result.get("recovery"),
                 "mismatched or completed demonstration")
        result["source"] = str(root)
        return result
    except (*_ERRORS,StopIteration) as exc:
        raise ValueError(f"Missing or invalid stopped collaboration record: {exc}") from exc


def _load_stopped(root,layout,pre,manifest,records,events,log,receipt,blocked):
    if not (root/_FILE).exists():
        return _legacy(root,layout,pre,manifest,records,events,log,receipt)
    saved = _read(root,_FILE)
    data = saved["candidate"]
    _require(saved["schema"]==_SCHEMA and saved["sha256"]==_digest(data),
             "collaboration snapshot superseded or changed")
    if blocked and is_collision(log[-1]["card"]) and not is_collision(data["demo_pause"]):
        result=_legacy_clearance(root,layout,pre,manifest,records,events,log,saved,receipt)
    else:
        _require(all(data["evidence"][k]==v for k,v in receipt.items()),
                 "collaboration snapshot superseded")
        result = _snapshot(root,layout,data["inventory"],data["holds"],data["operator_turns"],
                           data["verified_placements"],log[-1]["card"],receipt,recovery=data.get("recovery"))
        result["evidence"].update(prior_hits=data["evidence"]["prior_hits"],
                                  verified_red=data["evidence"]["verified_red"])
    if blocked:
        _failed_review(root,layout,events,log,result)
    return result


def restore_progress(checkpoint,collab,nominal):
    """Transfer progress counters. Do not carry over any READY or RESUME grant."""
    collab.turns = deepcopy(checkpoint["operator_turns"])
    collab.releases = deepcopy(checkpoint["verified_placements"])
    collab.recovery = deepcopy(checkpoint.get("recovery"))
    pause = checkpoint.get("demo_pause")
    if checkpoint.get("pending_turn"):
        _require(not pause and checkpoint["pending"]["color"]=="green" and checkpoint["pending"]["layer"]==2
                 and not collab.turns and not collab.recovery and len(collab.releases)==6,
                 "invalid pending operator turn")
        nominal.s4_verified = False
    else:
        nominal.s4_verified = pause["before"]["S4"]==3
    if is_collision(pause):
        import time
        collab.pending_replan=dict(collab.turns[-1],monotonic_s=time.monotonic())
    collab.event("progress_restored",source=Path(checkpoint["source"]).name,
                 placements=len(collab.releases),prior_turns=len(collab.turns))
