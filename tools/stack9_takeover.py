"""Interactive Stack9 intervention between confirmed stopped motion phases.

No device transport here. The original station lock stays held. A DONE or
RESUME typed before its prompt must never cross the phase boundary.
"""
from copy import copy, deepcopy
from dataclasses import dataclass
import json
import math
import time

import numpy as np

from holosync.rgb_stack9 import COLORS
from holosync.stack9_column import ColumnRules
from holosync import stack9_external_review as external_review
from holosync.stack9_operator import current_operator, preview_sink
from holosync.stack9_cross_view import disputed_pair
from holosync.stack9_completion import answer_stacks, confirmed_goal, stack_question, valid_receipts
from holosync.stack9_collaboration import (is_collaboration, reviewed_inventory, turn_question, pending_green_check,
                                           last_blue_card, confirm_last_blue)
from holosync.stack9_collision_demo import (is_collision, predict_intervention,
                                            accept_intervention, verify_remote_holds, after_clearance_veto)
from holosync.stack9_release import answer_release, is_blue_release, release_question
from holosync.stack9_layer_review import answer_layer, layer_question
from holosync.stack9_reviewed_layout import reviewed_layout, reviewed_sites
from holosync.stack9_manual import last_blue_task, manual_result, check_last_blue
from holosync.stack9_checkpoint import invalidate_checkpoint, write_checkpoint
from holosync.stack9_restore import collect, restart_state, RecoveryTimeout
from holosync.stack9_incremental import (Inconclusive, ReviewState, reconcile, record_placed,
                                         conflict_resolved, remember_unbound, retain_review_progress)
from holosync.stack9_human_review import assess_hidden_layer, assess_support, support_receipt
from holosync.stack9_support_evidence import review_support_window
from holosync.stack9_relocation import staging_advice
from holosync.stack9_scene import StationaryScene, match_observed_positions
from holosync.stack9_scope import TransferScope
from holosync.stack9_twin import current_cubes, make_case, forecast_case, describe, hold_detail
from holosync.station_init import write_json
from tools.rizon_session import console_keys
from tools.rizon_stack9_session import (STACK9_BATCH_FEATURE, StackOperator, fresh_resume,
                                        release_to_operator, review_pose_name)
from tools.stack9_link import VERSION as LINK_VERSION, require_stopped
from tools.stack9_review_display import show_takeover, takeover_guidance, manual_guidance, final_guidance


class StoppedReview(Exception):
    """Only before an active phase or after its independent stop receipt."""
    def __init__(self, reason, used, state=None):
        super().__init__(reason)
        self.used = used
        self.state = state

    @classmethod
    def from_result(cls, result, state=None):
        commands = result["acknowledged"]
        jaw = next((cmd for cmd in reversed(commands) if cmd in ("OPEN", "CLOSE")), None)
        idle = (result.get("idle_review_confirmed") is True
                and result.get("start_confirmed") is False
                and result.get("rdk_link") == LINK_VERSION
                and result.get("rdk_segment_kind") == "camera-stack-batch"
                and result.get("guest_feature") == STACK9_BATCH_FEATURE
                and result.get("start_checks") == 0 and result.get("enable_requested") is False
                and result.get("mode_switch_ms") is None and result.get("reference") is None
                and bool(result.get("home_joint_sample")))
        if (result.get("clean_handoff_stop") is not True or result.get("status") != "STOP_CONFIRMED"
                or result.get("phase") != "HANDOFF_STOP" or result.get("exit_code") != 0
                or (not result.get("start_confirmed") and not idle) or result.get("complete") is not False
                or jaw == "CLOSE" or result.get("controller_status_before_stop")
                or any(result.get(k) for k in ("following_fault", "lateral_fault", "orientation_fault"))):
            raise ValueError("Stop is not eligible for takeover. No resume.")
        return cls(result["stop_reason"], commands.count("CLOSE"), state)


def drain(key, *, enter_stops=False):
    """Discard stale letters but honor an abort. Never queue future commands."""
    for _ in range(512):
        ch = key()
        if not ch:
            return
        if ch in ("\x03", "\x1b") or (enter_stops and ch in ("\r","\n")):
            raise KeyboardInterrupt
    raise ValueError("Too many unread console keys; no resume")


def prompt(key, word, *, allow_all=False, allow_rescan=False):
    drain(key)
    accepted = (word, "RESUME ONE") if word == "RESUME" else (word,)
    if allow_all and word == "DONE":
        accepted += ("ALL",)
    local = accepted + (("RESCAN",) if allow_rescan and word == "DONE" else ())
    print(f"{' or '.join(local)} + Enter | Esc / Ctrl+C to end this run.", flush=True)
    operator = current_operator.get()
    if operator is not None:
        with operator.waiting(accepted):
            return _read_prompt(key, word, local, operator)
    return _read_prompt(key, word, local)


def _read_prompt(key, word, accepted, operator=None):
    typed = ""
    while True:
        ch = key()
        if not ch:
            if operator is not None and not typed:
                remote = operator.consume()
                if remote is not None:
                    stamp, decision = remote
                    if decision == "CANCEL":
                        raise KeyboardInterrupt
                    if decision not in accepted or decision == "RESCAN":
                        raise ValueError("Invalid operator response")
                    drain(key, enter_stops=word.startswith("RESUME"))
                    return (stamp, decision) if decision != word else stamp
            time.sleep(.02)
            continue
        if ch in ("\x03", "\x1b"):
            raise KeyboardInterrupt
        if ch in ("\r", "\n"):
            if operator is not None and len(typed)==7 and typed[0]=="P" and typed[1:].isdigit():
                print("Quest paired" if operator.pair(typed[1:]) else "Pairing failed", flush=True)
                typed = ""
                continue
            if typed not in accepted:
                raise ValueError(f"Expected {word}. Run cancelled, no motion authorized.")
            drain(key, enter_stops=word.startswith("RESUME"))
            stamp = time.monotonic()
            return (stamp, typed) if typed != word else stamp
        if ch == "\b":
            typed = typed[:-1]
        elif operator is not None and typed.startswith("P") and ch in "0123456789" and len(typed)<7:
            typed += ch
        elif ((ch.isascii() and ch.isalpha()) or (ch == " " and typed == "RESUME")) and len(typed) < 10:
            typed += ch.upper()
        else:
            raise ValueError("Invalid confirmation. Run cancelled.")
        echo = "P"+"*"*(len(typed)-1) if operator and typed.startswith("P") else typed
        print(f"\r> {echo:<11}", end="", flush=True)


def _same_transfer(x, y, tolerance_mm):
    if "nominal_stack" in x or "nominal_stack" in y:
        if "nominal_stack" not in x or "nominal_stack" not in y:
            return False
        a,b = x["nominal_stack"],y["nominal_stack"]
        if (any(a[k]!=b[k] for k in ("profile","bias_qr_mm","predicted_center_ots_m"))
                or 1000*math.dist(a["support_goal_ots_m"],b["support_goal_ots_m"]) > tolerance_mm):
            return False
    return (all(x[k] == y[k] for k in ("site", "layer", "color"))
            and all(1000*math.dist(x[k],y[k]) <= tolerance_mm
                    for k in ("source_center_ots_m", "place_center_ots_m")))


def same_task(before, after, tolerance_mm):
    """Bind by positions and roles, never by ephemeral track IDs."""
    # Newly occluded slots cannot invalidate a task just by disappearing.
    # Actual relocations or new observations inconsistent with DONE do.
    observed = [t for t in after["inventory_evidence"]["tracks"] if t.get("evidence") != "held_obstacle"]
    if match_observed_positions(before["inventory_evidence"], {"tracks":observed}, tolerance_mm) is None:
        return False
    a, b = before["plan"], after["plan"]
    site = b.get("focus_site")
    if site is not None:
        if (site != a["moves"][0]["site"] or site != b["moves"][0]["site"]
                or a["site_prefix_layers"].get(site) != a["moves"][0]["layer"]-1
                or b["site_prefix_layers"].get(site) != a["site_prefix_layers"][site]):
            return False
    elif a["site_prefix_layers"] != b["site_prefix_layers"]:
        return False
    return _same_transfer(a["moves"][0],b["moves"][0],tolerance_mm)


def _support_question(scene, geometry, state, site, after, now):
    if (state.pending or state.holds or state.assistance or state.conflict
            or not isinstance(scene,StationaryScene)):
        return None
    item = assess_support(scene.layout,geometry,state.inventory,site,scene.recent,
                          now=now,after=after,max_age_s=scene.max_age_s)
    if item:
        return dict(scope="support",items=[item],epoch=scene.review_epoch)


def _external_obstacle(feed):
    """Optional observation channel. Only a structured latch can open a question."""
    event = getattr(feed,"external_obstacle",lambda:None)()
    return event if isinstance(event,dict) else None


def _ordinary_blue_review(layout, state, reason):
    """Only replace an unscoped rescan, never a motion veto or release check."""
    if (not state.inventory or state.pending or state.demo_pause or state.assistance or state.conflict
            or layout.get("layout_kind")!="surveyed_panels"):
        return None
    prior=state.inventory.get("collaboration_review",{}).get("report",{})
    previous=prior.get("question",{}).get("collaboration_turn",{})
    area=("PICK AREA | " in reason and " blue | " in reason)
    dispute=reason.startswith(("Ambiguous or duplicate red location","Ambiguous or duplicate green location",
        "Unresolved red relocation","Unresolved green relocation","Unresolved obstacle from the previous camera window"))
    if not area and not (dispute and (previous.get("action")=="last_blue" or state.holds)):
        return None
    return last_blue_card(layout,state.inventory)


def _offer(scene, geometry, state, after, now, *, reason="", allow_support=False):
    """Describe a question while stopped. This snapshot cannot answer it."""
    if not isinstance(scene, StationaryScene) or not state.inventory:
        return None
    if state.pending:
        if state.pending_turn:
            return layer_question(scene,geometry,state.inventory,state.pending,after=after,now=now)
        saved = state.release_question
        if (saved and saved["epoch"] == scene.review_epoch
                and saved["continuity_epoch"] == scene.continuity_epoch
                and saved["items"][0]["site"] == state.pending["site"]
                and 0 <= now-saved["items"][0]["first_exposure_s"] <= scene.max_age_s):
            return saved
        item = assess_hidden_layer(scene.layout,geometry,state.inventory,state.pending,scene.recent,
                                   now=now,after=after,max_age_s=scene.max_age_s)
        if item:
            return dict(scope="placement",items=[item])
        return (release_question(scene,geometry,state.inventory,state.pending,after=after,now=now)
                or layer_question(scene,geometry,state.inventory,state.pending,after=after,now=now))
    elif not state.holds:
        saved = state.completion_question
        if (saved and saved["epoch"]==scene.review_epoch
                and 0 <= now-saved["items"][0]["first_exposure_s"] <= scene.max_age_s):
            return saved
        if state.manual_site or saved or state.inventory.get("completed_stacks"):
            question = _completion_offer(scene,state.inventory,state.manual_site,after,now)
            if question:
                return question
        final = scene.stopped_goal_review(geometry,state.inventory,now=now,newer_than=after)
        if final and not state.inventory.get("completed_stacks"):
            return dict(scope="final",items=final["missing_layers"])
        if not state.pending and not state.assistance and not state.conflict:
            question = stack_question(scene,state.inventory,after=after,now=now)
            if question:
                return question
        if allow_support:
            saved = state.support_question
            if (saved and saved["epoch"]==scene.review_epoch
                    and 0 <= now-saved["items"][0]["first_exposure_s"] <= scene.max_age_s):
                return saved
            for site in scene.layout["sites"]:
                if f"Expected one red at {site['id']} layer 1" in reason:
                    return _support_question(scene,geometry,state,site["id"],after,now)
    return None


def _release_preview(feed, geometry, state, seconds, key):
    """Look for an eligible prompt while stopped, before asking for any input."""
    def stop():
        require_stopped()
        drain(key, enter_stops=True)

    start = time.monotonic()
    deadline = start + min(3., seconds)
    last = None
    while time.monotonic() < deadline:
        stop()
        try:
            scene, _ = feed.review_window(deadline-time.monotonic(), start, stop,
                                          geometry, None, last_seen=last)
        except Inconclusive:
            break
        if last is not None and scene.last_timestamp <= last:
            break
        last = scene.last_timestamp
        request = _offer(scene,geometry,state,start,time.monotonic())
        if request:
            return scene,request
    return feed.stopped_review_scene(),None


def _completion_offer(scene,inventory,site,after,now):
    # DONE may follow any manual takeover, including an unreachable pick.
    # Ask about other newly occupied blue slots only if vision cannot
    # already verify them. A clear column should not interrupt replanning.
    # A relocation by itself is never an answer.
    moved = {x["slot"] for x in inventory.get("relocations",()) if x.get("color")=="blue"}
    candidates = [site] if site else []
    if moved:
        candidates.extend(s["id"] for s in scene.layout["sites"] if s["id"]!=site)
    local = None
    for name in candidates:
        question = stack_question(scene,inventory,after=after,now=now,site=name)
        if not question:
            continue
        item, = question["items"]
        if name!=site and (item["camera_complete"] or item["slot_ids"]["blue"] not in moved):
            continue
        if local:
            local["items"].extend(question["items"])
        else:
            local = question
    final = stack_question(scene,inventory,after=after,now=now)
    if local and final:
        named = {x["site"] for x in local["items"]}
        final["items"] = local["items"]+[x for x in final["items"] if x["site"] not in named]
    return final or local


def _named(item):
    return item["site"],item["missing_layer"],item["missing_color"]


def _matches(request, items, tolerance_mm):
    """A new site/layer, replacement support or shifted top needs a new question."""
    asked = {_named(x):x for x in request["items"]}
    for item in items:
        prev = asked.get(_named(item))
        if (prev is None or prev["historical_xyz_mm"] != item["historical_xyz_mm"]
                or prev["historical_observed_at_s"] != item["historical_observed_at_s"]
                or math.dist(prev["measured_top"]["xyz_mm"], item["measured_top"]["xyz_mm"]) > tolerance_mm):
            return False
    return bool(items)


def _remote_check(card,prior,state):
    """A cancelled departure must not ask for the physical clearance a second time."""
    if (not is_collision(card) or not prior or not state.inventory or not state.holds
            or state.pending or state.demo_pause or state.external_veto or state.conflict or state.assistance
            or any(h.get("remote_site")!="S4" or h.get("region")!="unbound" or h.get("color")!="red"
                   for h in state.holds)):
        return None
    from holosync.stack9_collaboration_restart import cleared_review_card
    point=card.get("cleared_mm")
    if point is None:
        # Bind to the inventory slot, never the camera's temporary ID.
        source=[t["object_id"] for t in prior["tracks"]
                if t["color"]=="blue" and t["xyz_mm"]==card["source_mm"]]
        matched=[t["xyz_mm"] for t in state.inventory["tracks"]
                 if t["color"]=="blue" and source==[t["object_id"]]]
        if len(matched)!=1:
            return None
        point=matched[0]
    return cleared_review_card(card,state.inventory,point)


def _covered_question(feed, snapshot, state, layout, geometry, seconds):
    """The stopped release may have just cleared the acquisition ring."""
    from holosync.stack9_covered_base import conflict_offer
    if not isinstance(snapshot, StationaryScene) or not state.holds or any(
            h.get("region")!="unbound" or h.get("color")!="red" for h in state.holds):
        return snapshot, None
    now = time.monotonic()
    if len(snapshot.recent)!=7 or not snapshot.last_timestamp <= now <= snapshot.recent[0]["observed_at_s"]+snapshot.max_age_s:
        # Wait only for a prompt snapshot, while stopped. The actual review
        # will acquire seven independent post-DONE exposures as usual.
        if not hasattr(feed,"review_window"):
            return snapshot, None
        with console_keys(single_press=True) as key:
            try:
                snapshot,_ = feed.review_window(min(seconds,StackOperator.camera_wait_s),now,
                    lambda:drain(key,enter_stops=True),geometry,None,last_seen=None)
            except Inconclusive:
                return snapshot, None
        require_stopped()
    return snapshot,conflict_offer(layout,state.inventory,state.holds,snapshot.recent,
                                   target=(state.selected or {}).get("site"))


def _show_request(request):
    if request and request["scope"] == "covered_base":
        site = request["site"]
        print(f"CHECK ONLY | {site} 底红、中绿是否对齐。请保持方块原位，不要进入工位。"
              f"核实无误后 DONE 只确认 {site}，不确定请取消。READY 后另行 RESUME。",flush=True)
        return
    if request and request["scope"] == "measured_layer":
        item, = request["items"]
        detail = ("取放区重叠。只核对底红一块，周围没有第二块，勿搬动。" if request.get("source_overlap")
                  else "请核实该层位置、颜色、支撑和原取块位已空。")
        print(f"LAYER CHECK | {item['site']} L{item['layer']} {item['color'].upper()} | "
              f"距登记中心 {item['site_planar_mm']:.1f} mm。{detail}"
              "撤离后 DONE 确认该层，不启动。电脑输入 RESCAN 仅刷新，无法判断按 Esc。",flush=True)
        return
    if request and request["scope"] == "whole_task":
        print("ALL STACKS | 请逐一核对 S1–S4，每堆恰好底红、中绿、顶蓝，共 12 块，无余块。"
              "全部无误并撤离后输入 DONE，直接 COMPLETE，不再复扫，不启动机械臂。不确定按 Esc。",flush=True)
        return
    if request and request["scope"] == "release_stack":
        site = request["items"][0]["site"]
        print(f"RELEASE CHECK | {site} | 请核实该堆底红、中绿、顶蓝三块对齐，原取块位为空。"
              "不要再放一块蓝。已核实且撤离后输入 DONE，无法核实按 Esc。"
              "相机会复查顶蓝和原取块位。下一步须另行授权。",flush=True)
        return
    if request and request["scope"]=="resume_inventory":
        for item in request["items"]:
            layers = " / ".join(item["levels"])
            hidden = ", ".join(item["missing"]) or "-"
            print(f"RESUME CHECK | {item['site']} | 底至顶 {layers} | 需补核 {hidden}",flush=True)
        print("请核实以上各堆的层序、位置、对齐和周围无多余物体。已撤离且无误输入 DONE，不确定按 Esc。",flush=True)
        return
    if request and request["scope"]=="completed_stack":
        names = "、".join(item["site"] for item in request["items"])
        print(f"STACK CHECK | {names} | 仅确认以上堆均已完成，每堆三块，底红、中绿、顶蓝且上下对齐。"
              "保持原位，亲眼核实并撤离后输入 DONE。看不清或不符按 Esc。DONE 不授权运动。",flush=True)
        return
    if request and request["scope"]=="support":
        item, = request["items"]
        print(f"SUPPORT CHECK | {item['site']} | 底红在原位、中绿与它对齐且没有蓝顶。"
              "仅在亲眼核对无误、已撤离后输入 DONE。无法核实或有移动请按 Esc。",flush=True)
        return
    if not request:
        print("Inspect the scene. Correct only if necessary. Withdraw before DONE. DONE only rescans.",
              flush=True)
        return
    print("VISUAL REVIEW | Verify bottom RED / middle GREEN / top BLUE.", flush=True)
    for x in request["items"]:
        hits=x["observed_counts"]
        print(f"  {x['site']} | check L{x['missing_layer']} {x['missing_color'].upper()} | "
              f"camera R/G/B {hits['red']}/7 {hits['green']}/7 {hits['blue']}/7",flush=True)
    print("DONE means you personally verified the named layer(s) and stack order. "
          "Withdraw first. If unsure, Esc. DONE cannot start motion.",flush=True)


def manual_corners(layout,geometry,state):
    """Name only the two surveyed corner goals proven out of this tool's reach."""
    if (not state.inventory or state.pending or state.holds or
            [s.get("tag_id") for s in layout.get("sites",())] != [5,0,30,35]):
        return None
    from holosync.stack9_pick_plan import plan_stack9
    plan=plan_stack9(layout,state.inventory,geometry,next_only=True)
    if plan.get("remaining_count"):
        return remaining_corners(layout, plan["site_prefix_layers"])


def remaining_corners(layout, depths):
    """Only the outer board layout has two nominally unreachable stacks."""
    if ([s.get("tag_id") for s in layout["sites"]] != [5,0,30,35] or
            any(depths.get(site)!=3 for site in ("S3","S4"))):
        return None
    items=[dict(site=s["id"],tag=s["tag_id"],remaining=list(COLORS[depths[s["id"]]:]))
           for s in layout["sites"][:2] if depths[s["id"]]<3]
    if items:
        return dict(scope="remote_corners",items=items,motion_authorized=False,entry_authorized=False)


def assistance_hint(layout, geometry, context, state, snapshot, now, budget):
    """After release_to_operator only. A location is advice, never a witness."""
    hold = state.assistance
    hint = dict(scope="assistance",site=hold["site"],layer=hold["layer"],color=hold["color"],
                source_mm=[round(x*1000,1) for x in hold["source_ots_m"]],
                status=hold["prediction"]["status"])
    if ((budget is None or budget > 0) and not state.holds and not state.pending and state.home_joint_sample and context and context[0]
            and isinstance(snapshot,StationaryScene)):
        # A clean handoff can have a later synchronized Home packet than
        # the veto. Re-screen the original source with that stopped pose.
        latest = dict(hold,prediction=dict(hold["prediction"],home_joint_sample=state.home_joint_sample))
        point = staging_advice(layout,geometry,context[0],state.inventory,latest,scene=snapshot,now=now)
        if point:
            hint["relocation"] = point
    return hint


def _returning_base(layout, inventory, rejection, rows):
    """A bound red base briefly measured below its layer. Reject that entire window.

    This is only a reason to collect more data at rest. Never retry a real
    clearance conflict, a missing/shifted base or an unassociated positive.
    """
    site = rejection["site"]
    detail = rejection["reason"]
    if (len(rows) != 7 or not detail.startswith("local cohorts ") or
            not detail.partition(": ")[2].startswith(f"Placement review at {site} | inconsistent table height | ")
            or " (red) | " not in detail):
        return False
    rules = ColumnRules(layout)
    surface = next(1000*np.asarray(s["surface_center_xyz"]) for s in layout["sites"] if s["id"] == site)
    base = [t for t in inventory["tracks"] if t["color"] == "red"
            and rules.candidate(np.asarray(t["xyz_mm"])-surface,0,site)]
    if len(base) != 1:
        return False
    bands = []
    named_outlier = False
    for row in rows:
        matches = [t for t in row["tracks"] if t["color"]=="red"
                   and math.dist(t["xyz_mm"],base[0]["xyz_mm"]) <= inventory["tolerance_mm"]]
        if len(matches) != 1:
            return False
        delta = np.asarray(matches[0]["xyz_mm"])-surface
        if rules.lateral(delta)>rules.planar:
            return False
        bands.append(rules.candidate(delta,0,site))
        if (delta @ rules.normal < rules.side/2-rules.height
                and f" | {matches[0]['object_id']} (red) | " in detail):
            named_outlier = True
    return bool(bands[-1] and named_outlier)


def _transient_camera_plan(layout, report, rows=()):
    """Only a stopped DONE review may wait for new evidence. Never relax a check."""
    plan = report["plan"]
    if report.get("motion_blocker") or report["preflight_passed"]:
        return False
    if plan["status"] == "awaiting_visible_transfer":
        rejected = plan.get("local_rejections", [])
        return bool(rejected) and all(item["retry"] or
            _returning_base(layout,report["inventory_evidence"],item,rows) for item in rejected)
    # A single noisy last exposure can break a supported column in the map
    # before any local candidate exists. Never poll clearance / spacing errors,
    # invalid inventory, or a visibly wrong colour occupying a layer.
    if (plan["status"] != "blocked" or not plan["reasons"]
            or not all(reason.endswith("expected a scattered cube or an observed supported goal layer")
                       for reason in plan["reasons"])):
        return False
    rules = ColumnRules(layout)
    for site in layout["sites"]:
        surface = np.asarray(site["surface_center_xyz"])*1000
        for track in report["inventory_evidence"]["tracks"]:
            delta = np.asarray(track["xyz_mm"]) - surface
            if any(track["color"] != color and rules.candidate(delta, level, site["id"])
                   for level, color in enumerate(COLORS)):
                return False
    return True


def _low_base_before_ready(layout, report, move, rows):
    """A low last red sample may remove the entire candidate before local inspection.

    Reject this window. Only a still-stopped preview of the same blue task
    may await another window. Never retry a clearance rejection here.
    """
    plan = report["plan"]
    if (not is_blue_release(move) or len(rows) != 7 or report.get("motion_blocker")
            or plan["status"] != "blocked" or plan.get("focus_site") != move["site"]
            or plan.get("site_prefix_layers",{}).get(move["site"]) != 0
            or plan.get("reasons") != ["No eligible next transfer with current clearance and supports"]
            or len(move.get("support_centers_ots_m",())) != 2
            or report["inventory_evidence"].get("relocations")):
        return False
    rules = ColumnRules(layout)
    origin = 1000*np.asarray(next(s["surface_center_xyz"] for s in layout["sites"]
                                  if s["id"] == move["site"]))
    red,green = 1000*np.asarray(move["support_centers_ots_m"])
    source = 1000*np.asarray(move["source_center_ots_m"])
    if not (rules.candidate(red-origin,0,move["site"]) and rules.candidate(green-origin,1,move["site"])
            and rules.aligned(red,green)):
        return False
    for row in rows:
        local = {}
        blues = []
        for track in row["tracks"]:
            point = np.asarray(track["xyz_mm"])
            if rules.lateral(point-origin) <= rules.limit:
                if track["color"] in local:
                    return False
                local[track["color"]] = point
            if rules.lateral(point-source) <= rules.limit:
                blues.append(track)
        tol = min(rules.planar,rules.height)
        if (set(local) != {"red","green"} or len(blues) != 1 or blues[0]["color"] != "blue"
                or math.dist(blues[0]["xyz_mm"],source) > tol
                or math.dist(local["red"],red) > tol or math.dist(local["green"],green) > tol
                or not rules.candidate(local["green"]-origin,1,move["site"])
                or rules.lateral(local["red"]-origin) > rules.planar):
            return False
    return bool(0 < (local["red"]-origin) @ rules.normal < rules.side/2-rules.height)


def _remote_noise(layout, geometry, context, move, holds):
    """Classify remote observations for rechecking. Keep all obstacle holds."""
    if not holds or any(t["region"]!="unbound" for t in holds):
        return False
    base, home, _ = context[0]
    scope = TransferScope(layout,geometry,move,np.asarray(base.inverse().point(home.position))*1000)
    rules = ColumnRules(layout)
    for hold in holds:
        point = np.asarray(hold["xyz_mm"])
        if scope.region(point) or not any(
                site["id"] != move["site"]
                and rules.lateral(point-np.asarray(site["surface_center_xyz"])*1000) <= rules.limit
                and 0 <= (point-np.asarray(site["surface_center_xyz"])*1000) @ rules.normal <= 3*rules.side
                for site in layout["sites"]):
            return False
    return True


def _pending_noise(layout, geometry, context, move, inventory, rows, support_check,
                   *, scene, after, now, wait):
    """Can this rejected window be followed by a new one under the same request?

    Inspect every positive before deduplication in the obstacle ledger. A
    transient under the top green cannot excuse a second point in the path.
    This never supplies a usable scene, a placement or a clearance verdict.
    """
    tol = 1000*min(layout["observation_tolerance_m"].values())
    source = np.asarray(move["source_center_ots_m"])*1000
    suspects = {(s["observed_at_s"],s["object_id"],s["color"],tuple(s["xyz_mm"]))
                for s in (support_check or {}).get("samples",())}
    remote = []
    disputed = []
    remote_frames = set()
    for sample in rows:
        stamp = sample["observed_at_s"]
        tracks = sample["tracks"]
        if (len({t["object_id"] for t in tracks}) != len(tracks)
                or sum(t["color"]==move["color"] and math.dist(t["xyz_mm"],source)<=tol
                       for t in tracks) != 1):
            return False
        used = set()
        for t in tracks:
            xyz = t["xyz_mm"]
            if not all(map(math.isfinite,xyz)) or t["color"] not in COLORS:
                return False
            matches = [i for i,b in enumerate(inventory["tracks"]) if b["color"]==t["color"]
                       and math.dist(xyz,b["xyz_mm"])<=tol]
            if matches:
                if len(matches)!=1 or matches[0] in used:
                    return False
                used.add(matches[0])
                continue
            if (stamp,t["object_id"],t["color"],tuple(xyz)) in suspects:
                continue
            if t.get("fusion_health") != "Degraded":
                return False
            pair = disputed_pair(layout,inventory,t,sample,scene.rgb_origins_mm,
                                 after=after,now=now,skew=scene.rgb_skew_s)
            if pair:
                disputed.append(pair)
                continue
            remote_frames.add(stamp)
            remote.append(dict(region="unbound",xyz_mm=xyz))
    if remote and (len(remote_frames)*2 >= len(rows)
                   or not _remote_noise(layout,geometry,context,move,remote)):
        return False
    if disputed:
        # Only a minority of frames with one consistent disputed position.
        # Never supply these frames to planning or retire their obstacle holds.
        if (len(disputed)*2 >= len(rows)
                or len({d["observed_at_s"] for d in disputed}) != len(disputed)
                or any(d["anchor_slot"] != disputed[0]["anchor_slot"]
                       or math.dist(d["xyz_mm"],disputed[0]["xyz_mm"]) > tol for d in disputed)):
            return False
        wait.setdefault("cross_view_conflicts",[]).extend(disputed)
    return bool(suspects or remote or disputed)


def _elevated_obstacle(layout, geometry, context, move, holds):
    """Surface an unexplained high point even if the same frame had a suspect red."""
    rules = ColumnRules(layout)
    datum = np.asarray(layout["sites"][0]["surface_center_xyz"])*1000
    highest = max((item for item in holds if item["region"]=="unbound"),
                  key=lambda x: (np.asarray(x["xyz_mm"])-datum) @ rules.normal,default=None)
    if highest:
        pos = np.asarray(highest["xyz_mm"])
        height = (pos-datum) @ rules.normal
        if height > 3*rules.side:
            base, home, _ = context[0]
            scope = TransferScope(layout,geometry,move,np.asarray(base.inverse().point(home.position))*1000)
            region = scope.region(pos) or "unbound"
            return (f"ELEVATED OBSERVATION | {highest['color']} | {region} | "
                    f"{height:.1f} mm | OTS mm {np.round(pos,1).tolist()}")


def _review(feed, args, layout, geometry, context, folder, cutoff, key, inspect, record_hold, state,
            *, wait_for_stability=False, placement_only=False, proposed=None, request=None,
            terminal_only=False, one=False, expected_support=None, pending_until=None, expected_epoch=None,
            restored_scene=None, turn_report=None):
    """Use new exposures for action evidence, and the prior map for hidden obstacles."""
    red_trial = getattr(args,"red_trial",None)
    collab = getattr(args,"collaboration",None)
    ordinary_blue = (state.demo_pause or {}).get("collaboration")=="last_blue"
    turn = state.demo_pause if (collab or ordinary_blue) and turn_question(state.demo_pause) else None
    if turn and (proposed or request or state.pending or not wait_for_stability or pending_until):
        raise Inconclusive("Operator turn needs its own stopped DONE")
    set_args = {"loose_set_color":"blue"} if turn and turn["collaboration"]=="move_blues" else {}
    support = request if request and request["scope"]=="support" else None
    completion = request if request and request["scope"]=="completed_stack" else None
    release = request if request and request["scope"]=="release_stack" else None
    layer = request if request and request["scope"]=="measured_layer" else None
    if state.pending_turn and not layer:
        raise Inconclusive("Confirm the named robot release before the next operator turn")
    if layer and (not state.pending or terminal_only or len(layer.get("items",())) != 1 or
                  any(layer["items"][0][k]!=state.pending[k] for k in ("site","layer","color"))):
        raise ValueError("Layer confirmation must match the pending release")
    if release and (not is_blue_release(state.pending) or terminal_only
                    or len(release.get("items",())) != 1
                    or release["items"][0]["site"] != state.pending["site"]):
        raise ValueError("Release review requires the same pending robot blue placement")
    pending = pending_until is not None
    # A named handoff keeps its strict first-departure checks even when the
    # operator authorizes the remaining batch. Scope is independent of evidence.
    bound_first = one or pending
    if bound_first and (not proposed or request or state.pending or terminal_only or placement_only):
        raise ValueError("Resume review requires one proposed transfer at a stopped boundary")
    if pending and (wait_for_stability or not math.isfinite(pending_until)
                    or not cutoff < pending_until <= cutoff + min(StackOperator.camera_wait_s,args.wait_seconds)):
        raise ValueError("Invalid stopped resume observation interval")
    focus = proposed["site"] if proposed is not None else support["items"][0]["site"] if support else None
    if support and (state.pending or placement_only or terminal_only or len(support["items"])!=1):
        raise ValueError("Support review requires one pending blue destination and no open placement")
    if completion and (state.pending or placement_only or state.holds or not completion.get("items")):
        raise ValueError("Cannot review completion with a pending release or unresolved obstacle")
    if request and (proposed is not None or not wait_for_stability
                    or (not support and not completion and not release and not layer
                        and request["scope"] != ("placement" if state.pending else "final"))
                    or any(x["observed_at_s"] >= cutoff for x in request["items"])):
        raise ValueError("Layer review requires a matching, newly prompted DONE")
    state.completion_question = None
    state.release_question = None
    state.support_question = None
    state.retry_ready = False
    if restored_scene is None:
        feed.begin_inventory(cutoff)
    scope = ("Final stacks only. No moves left." if terminal_only else
             "Last placement only. No moves left." if placement_only else "Local placement and next transfer.")
    if not pending:
        print(f"\nRECHECK | {scope} Motion stopped.", flush=True)
    def stop():
        drain(key, enter_stops=True)
        if pending:
            require_stopped()
    deadline = pending_until if pending else time.monotonic()+args.wait_seconds
    # Broad planning retries are only available before a key. A pending
    # request admits only the specific stopped evidence cases below.
    can_wait = wait_for_stability and (proposed is None or one)
    window_after = cutoff
    support_check = None
    last_seen = issue = None
    report = None
    wait = {}

    def can_resample():
        return _pending_noise(layout,geometry,context,proposed,state.inventory,scene.recent,
                              support_check,scene=scene,after=window_after,now=now,wait=wait)

    def remember_progress(row):
        audit = retain_review_progress(state,row)
        if audit:
            wait.setdefault("obstacle_updates",[]).append(audit)

    def another_window(reason):
        nonlocal issue, last_seen
        issue, last_seen = reason, scene.last_timestamp
        if "first_reason" not in wait:
            wait.update(first_reason=reason, first_exposure_end_s=last_seen, windows_retried=0)
            if pending:
                print("WAIT VISION | 恢复请求仍有效，正在等新画面。通过即执行，按 Enter 或 Esc 取消。",flush=True)
            else:
                print(f"WAIT VISION | {reason} | Checking new exposures. No motion.", flush=True)
        wait.update(last_reason=reason, last_exposure_end_s=last_seen,
                    windows_retried=wait["windows_retried"]+1)

    def local(move):
        from holosync.stack9_incremental import has_named_review
        if support and (move["site"] != support["items"][0]["site"] or move["layer"]!=3
                        or move["color"]!="blue"):
            return None, dict(valid=False,reason="Not the named blue destination",retry=True)
        # RESUME may only validate the transfer the operator saw. Rebuild
        # its path from current evidence even if the global ranking changed.
        if proposed is not None and not _same_transfer(proposed,move,tolerance_mm):
            return None, dict(valid=False,reason="Not the proposed transfer")
        scope = TransferScope(layout,geometry,move,home_mm)
        if any(scope.region(item["xyz_mm"]) or (item["region"] == "unaccounted_red"
               and item.get("site") == move["site"])
               for item in row["held_conflicts"]):
            return None, dict(valid=False, reason="Unresolved prior clearance conflict")
        return scene.local_inspection(geometry,move,newer_than=cutoff,now=now,
                    **({"review_inventory":row} if has_named_review(row) else {}))

    try:
        while True:
            remaining = deadline-time.monotonic()
            if remaining <= 0:
                raise Inconclusive("Camera review timed out")
            if restored_scene is not None:
                # Exactly the seven post-DONE exposures. All normal local and
                # twin checks below still run. Never supply a historical frame.
                scene, placement, restored_scene = restored_scene, None, None
            else:
                # A plain rescan may discover a *new question*. It can never
                # answer it on the operator's behalf.
                scan_release = not request and can_wait and bool(state.pending)
                scene, placement = feed.review_window(remaining, window_after, stop, geometry,
                                                      None if request or scan_release else state.pending,
                                                      last_seen=last_seen)
            stop()
            now = time.monotonic()
            if now > deadline:
                raise Inconclusive("Camera review timed out")
            if last_seen is not None and scene.last_timestamp <= last_seen:
                raise Inconclusive("No newer camera exposure")
            if not (len(scene.recent) == 7 and window_after < scene.recent[0]["observed_at_s"]
                    <= scene.last_timestamp <= now <= scene.recent[0]["observed_at_s"]+scene.max_age_s):
                raise Inconclusive("Post-intervention exposure fence failed")
            issue = None
            if state.inventory and state.inventory.get("completed_stacks"):
                valid = valid_receipts(layout,state.inventory,continuity=scene.continuity_epoch)
                expired = sorted(set(state.inventory["completed_stacks"])-set(valid))
                if expired:
                    state.inventory["completed_stacks"] = valid
                    wait.setdefault("expired_confirmations",[]).extend(expired)
                    if proposed or completion:
                        raise Inconclusive("Stream or registered stack changed. Request discarded.")
            if pending and expected_epoch is not None and scene.review_epoch != expected_epoch:
                raise Inconclusive("Camera stream changed after READY")
            if (pending and state.inventory.get("collaboration_review") and proposed["layer"]==3
                    and scene.recent[0]["observed_at_s"]<=scene._invalidated_at.get(focus,-math.inf)):
                # The old camera-only support was just retired. No frame at
                # or before that fence counts, even after a named answer.
                remember_unbound(state,scene.recent,scene.tolerance_mm)
                window_after = scene.last_timestamp
                another_window("Awaiting seven new exposures after support invalidation")
                continue
            goal = scene.final_stacks(newer_than=cutoff, now=now)
            if red_trial and goal:
                raise Inconclusive("Full towers are not part of the red trial")
            if goal and not completion and not release and not layer and not turn:
                write_json(folder/"final-scene.json", dict(complete=True, scene=goal,review_wait=wait))
                return dict(complete=True), None, None
            attestation = None
            if layer:
                if (scene.review_epoch != layer["epoch"]
                        or scene.continuity_epoch != layer["continuity_epoch"]):
                    raise Inconclusive("Camera changed after layer review. DONE discarded.")
                answer = answer_layer(scene,geometry,state.inventory,state.pending,layer,cutoff=cutoff,now=now)
                if not answer:
                    another_window("Named layer, support or empty source not corroborated after DONE")
                    continue
                placement,attestation,layout = answer
                if "historical_support_mm" in attestation:
                    from holosync.stack9_shared import require_named_report
                    require_named_report(layer,turn_report,cutoff)
                    attestation["operator_report"] = deepcopy(turn_report)
                    attestation["red_receipt"] = deepcopy(state.inventory["layer_reviews"][attestation["site"]])
            elif release:
                if (scene.review_epoch != release["epoch"]
                        or scene.continuity_epoch != release["continuity_epoch"]):
                    raise Inconclusive("Camera changed after the release question. DONE discarded.")
                answer = answer_release(scene,geometry,state.inventory,state.pending,release,
                                        cutoff=cutoff,now=now)
                if not answer:
                    another_window(f"{state.pending['site']} 顶蓝、原取块位或层序尚未通过复核。")
                    continue
                placement,attestation = answer
            elif state.pending and (red_trial or ("nominal_stack" in state.pending
                                                  and state.pending["layer"]==1)):
                # A generic rescan cannot answer a layer-specific question.
                if layer_question(scene,geometry,state.inventory,state.pending,after=cutoff,now=now):
                    raise Inconclusive("Inspect the named red layer and its source area before confirming.")
                another_window("Waiting for a measured red layer and clear source. No motion.")
                continue
            elif not request and can_wait and state.pending and placement is None:
                placement,reason = scene.intervention_placement(geometry,state.pending,now=now,newer_than=cutoff)
                if not placement:
                    question = _offer(scene,geometry,state,cutoff,now)
                    if question:
                        if question["scope"] == "release_stack":
                            state.release_question = question
                        raise Inconclusive("Fresh evidence available. Inspect the named stack before confirming.")
                    another_window(f"Unverified release at {state.pending['site']} | {reason}")
                    continue
            elif request and not support and not completion:
                if state.pending:
                    placement,_ = scene.intervention_placement(geometry,state.pending,now=now,newer_than=cutoff)
                    evidence = assess_hidden_layer(layout,geometry,state.inventory,state.pending,scene.recent,
                        now=now,after=cutoff,max_age_s=scene.max_age_s) if not placement else None
                    items = [evidence] if evidence else []
                else:
                    goal = scene.stopped_goal_review(geometry,state.inventory,now=now,newer_than=cutoff)
                    items = goal["missing_layers"] if goal else []
                if not placement:
                    if not _matches(request,items,scene.tolerance_mm):
                        issue = "Named layer not corroborated. Check the stack, source and surrounding cubes."
                        if items or now >= deadline:
                            raise Inconclusive(issue)
                        another_window(issue)
                        continue
                    attestation = dict(source="operator_and_camera",scope=request["scope"],items=items,
                                       done_at_s=cutoff, motion_authorized=False,entry_authorized=False)
                    if goal:
                        goal.update(complete=True,scope="human_reviewed_goal",human_review=attestation)
                        write_json(folder/"final-scene.json", dict(complete=True, scene=goal))
                        return dict(complete=True,human_review=attestation), None, None
                    placement = items[0]["measured_top"]
            if state.pending:
                if placement is None:
                    raise Inconclusive("Last placement not verified")
                record_placed(state.inventory, state.pending, placement, scene.last_timestamp, scene.tolerance_mm)
                if getattr(args,"nominal_policy",None):
                    args.nominal_policy.record(layout,state.pending,placement,source="review",
                                               stamp=scene.last_timestamp,observation=scene.recent[-1])
                if collab:
                    collab.placed(state.pending,scene.last_timestamp,"review")
                if red_trial:
                    red_trial.record(state.pending,scene.recent,
                        source="checkpoint_confirmed" if state.pending["site"]=="S1" else "operator_and_camera")
                if request or can_wait:
                    feed.finish_stopped_placement(state.pending["site"])
                    request = None  # consumed even if unrelated observations need another window
                    issue = None
                if layer:
                    site = state.pending["site"]
                    feed.adopt_reviewed_layout(layout)
                    scene.layout = layout
                    state.inventory.setdefault("layer_reviews",{})[site] = attestation
                    print(f"HUMAN_CONFIRMED | {site} L{attestation['layer']} {attestation['color']} "
                          "| measured position retained. No motion.",flush=True)
                    layer = None
                elif release:
                    site = state.pending["site"]
                    state.inventory.setdefault("completed_stacks",{})[site] = attestation
                    write_json(folder/"stack-confirmation.json",dict(scope="release_stack",
                               stacks={site:attestation},motion_authorized=False,entry_authorized=False))
                    print(f"HUMAN_CONFIRMED | {site} 整堆已确认。下一步须另行授权。",flush=True)
                    release = None
                elif attestation:
                    state.inventory.setdefault("human_reviews",{})[state.pending["site"]] = attestation
                    print(f"REVIEW ACCEPTED | {state.pending['site']} | operator + camera. No motion.",flush=True)
                write_json(folder/"placement.json",dict(move=state.pending, measured=placement,
                           human_review=attestation,
                           observed_at_s=scene.last_timestamp))
                released = state.pending
                state.pending = None
                if collab and released["color"]=="green" and not placement_only:
                    next_check = pending_green_check(collab,layout,state.inventory,scene.recent,
                                                     restoring=state.pending_turn)
                    if next_check:
                        state.pending_turn = False
                        state.demo_pause = next_check
                        # Retain every unaccounted observation, including a green
                        # at the other destination. Only the new question and a
                        # disjoint camera window may resolve these observations.
                        remember_unbound(state,scene.recent,scene.tolerance_mm)
                        return dict(operator_check=next_check),None,None
                if placement_only:
                    # A spent move limit permits a receipt, never another plan.
                    # Only ask a *separate* final question if all sites are
                    # already accounted for except a named hidden support.
                    final_review = not state.holds and scene.stopped_goal_review(
                        geometry,state.inventory,now=now,newer_than=cutoff) is not None
                    return dict(complete=False,placement_verified=True,human_review=attestation,
                                final_review_available=final_review), None, None
            if terminal_only and not completion and not state.inventory.get("completed_stacks"):
                raise Inconclusive("Final stacks not verified. No moves left.")
            report = None
            row = None
            if bound_first and proposed["layer"] == 3:
                witness = scene._supports.get(focus)
                receipt = witness.operator_review if witness else None
                if expected_support and receipt != expected_support:
                    raise Inconclusive(f"SUPPORT REVIEW | {focus} | Named support expired or changed")
                if receipt:
                    if witness.invalid or receipt["epoch"] != scene.review_epoch:
                        raise Inconclusive(f"SUPPORT REVIEW | {focus} | Named support expired")
                    support_check = review_support_window(layout, receipt, scene.recent,
                        after=window_after, now=now, max_age_s=scene.max_age_s)
                    if support_check["status"] != "clear":
                        remember_unbound(state, scene.recent, scene.tolerance_mm)
                        if support_check["status"] == "transient" and (can_wait or
                                (pending and can_resample())):
                            wait.setdefault("rejected_support_windows", []).append(support_check)
                            # No erasure, no overlapping retries. Unbound positives
                            # must also clear the ordinary obstacle ledger below.
                            window_after = scene.last_timestamp
                            another_window(support_check["reason"])
                            continue
                        state.retry_ready = not pending and support_check["status"] == "transient"
                        raise Inconclusive(f"SUPPORT REVIEW | {focus} | {support_check['reason']}")
            try:
                prior = (reviewed_inventory(turn,layout,state.inventory,turn_report,cutoff)
                         if turn and turn_report is not None else state.inventory)
                row = reconcile(layout,prior,scene.recent,after=cutoff,now=now,max_age_s=scene.max_age_s,
                                **set_args)
                if proposed and row["relocations"]:
                    raise Inconclusive("Scene changed after READY. Resume request cancelled.")
                change = None
                if row["relocations"] and not proposed:
                    from holosync.stack9_disturbance import analyze
                    try:
                        change = analyze(layout,prior,scene.recent,after=cutoff,now=now,
                                          max_age_s=scene.max_age_s,merged=row,**set_args)
                    except Inconclusive:
                        # Do not let retain_review_progress adopt an ambiguous
                        # relocation just because the position count balances.
                        row = None
                        raise
                    row = change.inventory
                if pending and wait.get("cross_view_conflicts"):
                    # An occluded slot with a confirmed top can normally count
                    # as accounted for. Here require positive re-observation.
                    counted = {t["object_id"]:n for t,n in zip(
                        row["tracks"],row["observations_per_position"])}
                    if any(counted.get(d["anchor_slot"],0) < 4 for d in wait["cross_view_conflicts"]):
                        another_window("Awaiting positive remeasurement of the disputed stack")
                        continue
                row["held_conflicts"] = [item for item in state.holds if not conflict_resolved(item,row)]
                inspect_blues = bool(turn and turn["collaboration"] in ("move_blues","clear_blue")
                                     and getattr(args,"collision_demo",False))
                clearance_review = None
                confirming_veto = bool(is_collision(turn) and "cleared_mm" in turn)
                if turn:
                    try:
                        if is_collision(turn):
                            proofs=verify_remote_holds(turn,layout,context[0][0],row,scene.recent,
                                                       turn_report,cutoff)
                            clearance_review = accept_intervention(turn,layout,geometry,state.inventory,row,
                                                                   change,scene.recent,cutoff,now)
                            if proofs:
                                clearance_review["remote_obstacle_checks"]=proofs
                        elif ordinary_blue and not collab:
                            wait["last_blue_confirmed"]=confirm_last_blue(
                                turn,layout,state.inventory,row,change,scene.recent,cutoff,now,turn_report)
                        else:
                            collab.accept(turn,layout,state.inventory,row,change,scene.recent,cutoff,now,
                                          report=turn_report)
                    except Inconclusive:
                        row=None
                        raise
                    state.demo_pause = turn = None
                    set_args={}
                    state.inventory=deepcopy(row)
                    state.holds=row["held_conflicts"]
                    if not change or not change.events:
                        shared=getattr(args,"stack9_shared",None)
                        if shared:
                            shared.update("VERIFYING",inventory=row,holds=state.holds)
                if change and change.events:
                    from holosync.stack9_boundary import publish_changes
                    state.inventory = deepcopy(row)
                    state.holds = row["held_conflicts"]
                    if reviewed_sites(layout) - row.get("layer_reviews",{}).keys():
                        layout = reviewed_layout(layout,row.get("layer_reviews",{}))
                        feed.adopt_reviewed_layout(layout)
                        scene.layout = layout
                    wait.setdefault("scene_changes",[]).extend(change.events)
                    publish_changes(folder,getattr(args,"stack9_shared",None),change,state.holds,source="done")
                    if support and focus in change.affected_sites:
                        raise Inconclusive("Reviewed support moved. Check the affected stack again.")
                if inspect_blues:
                    require_stopped()
                    card, hold = predict_intervention(layout,geometry,row,scene.recent,
                                                       context[0],state.home_joint_sample)
                    require_stopped()
                    collab.event("collision_preview",card=card,hold=hold,observed_at_s=row["observed_at_s"])
                    if clearance_review:
                        event = "collision_reconfirmed" if confirming_veto else "collision_cleared"
                        collab.event("collision_still_blocked" if card else event,
                                     operator_report=turn_report,**clearance_review)
                    if card:
                        # This is a separate stopped question. No dispatchable
                        # plan, READY or motion consent can come out of this branch.
                        state.demo_pause, state.assistance = card, hold
                        return dict(collision_pause=card),None,None
                    if time.monotonic()-row["first_exposure_s"]>scene.max_age_s:
                        window_after = scene.last_timestamp
                        another_window("Refresh after the optional stopped preview")
                        continue
                if any(item["region"] == "unbound" for item in row["held_conflicts"]):
                    if can_wait:
                        remember_progress(row)
                    raise Inconclusive("Unresolved obstacle from the previous camera window")
            except Inconclusive as exc:
                if turn:
                    # Do not adopt a partial/new set on a failed rehearsal.
                    # The next DONE must prove the entire change against the same map.
                    # Preserve every unexpected positive, including other
                    # colours. A later complete window must resolve them.
                    remember_unbound(state,scene.recent,scene.tolerance_mm)
                    if collab:
                        collab.event("review_rejected",turn=turn["collaboration"],reason=str(exc))
                    if (turn_report and turn.get("retry_after_done") and can_wait
                            and wait.get("windows_retried",0)<12):
                        window_after = scene.last_timestamp
                        another_window(str(exc))
                        continue
                    raise
                if row is None:
                    remember_unbound(state,scene.recent,scene.tolerance_mm)
                if pending:
                    from holosync.stack9_incremental import transient_base_window, last_blue_window
                    if (row is None and str(exc).startswith(("Ambiguous or duplicate red location",
                            "Ambiguous or duplicate green location","Unresolved red relocation",
                            "Unresolved green relocation"))
                            and last_blue_window(layout,state.inventory,scene.recent,proposed)=="wait"):
                        wait.setdefault("rejected_obstacle_windows",[]).append(deepcopy(state.holds))
                        window_after=scene.last_timestamp
                        another_window("Awaiting seven fresh exposures of the reviewed towers")
                        continue
                    if (row is None and str(exc).startswith("Unresolved red relocation")
                            and transient_base_window(layout,state.inventory,scene.recent,proposed)):
                        wait.setdefault("rejected_obstacle_windows",[]).append(deepcopy(state.holds))
                        window_after = scene.last_timestamp
                        another_window(str(exc))
                        continue
                    if (str(exc).startswith("Unresolved ") and support_check
                            and support_check["status"] == "clear" and
                            can_resample()):
                        wait.setdefault("rejected_obstacle_windows",[]).append(deepcopy(state.holds))
                        # For an off-path, low-quality point the obstacle ledger
                        # requires a full window after its last positive frame.
                        window_after = max(t["observed_at_s"] for t in state.holds
                                           if t["region"]=="unbound")
                        # Only the window containing the actual pairing is
                        # quarantined in full. An unrelated later remote
                        # observation keeps its own last-positive fence.
                        if any(d["observed_at_s"] >= scene.recent[0]["observed_at_s"]
                               for d in wait.get("cross_view_conflicts",())):
                            window_after = scene.last_timestamp
                        another_window(str(exc))
                        continue
                    if row and not row["relocations"] and wait and any(
                            item["region"] == "unbound" for item in row["held_conflicts"]):
                        another_window(str(exc))
                        continue
                    raise
                if not can_wait or now >= deadline:
                    if (not can_wait and bound_first and support_check and support_check["status"]=="clear"
                            and str(exc).startswith("Unresolved ") and _remote_noise(
                                layout,geometry,context,proposed,state.holds)):
                        state.retry_ready = True
                    raise
                another_window(str(exc))
                continue

            if completion:
                if scene.review_epoch != completion["epoch"] or row["relocations"]:
                    raise Inconclusive("Stack observation changed after the question. DONE discarded.")
                answers = answer_stacks(scene,row,completion,cutoff=cutoff,now=now)
                if not answers:
                    another_window("Waiting for fresh named stack evidence. No motion.")
                    continue
                row.setdefault("completed_stacks",{}).update(answers)
                if getattr(args,"nominal_policy",None) and "S4" in answers:
                    args.nominal_policy.s4_verified = True
                state.inventory = deepcopy(row)
                state.holds = row["held_conflicts"]
                state.manual_site = None
                write_json(folder/"stack-confirmation.json",dict(scope="completed_stack",stacks=answers,
                           motion_authorized=False,entry_authorized=False))
                print("HUMAN_CONFIRMED | "+"、".join(answers)+" | 指定堆已确认。未授权运动。",flush=True)
                completion = request = None
            if (not proposed and not request and not state.pending and not row["held_conflicts"]):
                goal = confirmed_goal(scene,row,after=cutoff,now=now)
                if goal:
                    state.inventory,state.holds = row,[]
                    write_json(folder/"final-scene.json",dict(complete=True,scene=goal,review_wait=wait))
                    return dict(complete=True,human_review=goal),None,None
                if (state.manual_site or row.get("completed_stacks") or
                        (not terminal_only and not state.assistance and not state.conflict and not attestation)):
                    question = _completion_offer(scene,row,state.manual_site,cutoff,now)
                    if question:
                        state.inventory,state.holds,state.completion_question = row,[],question
                        names = ", ".join(item["site"] for item in question["items"])
                        raise Inconclusive("STACK CHECK | "+names)
            if terminal_only:
                raise Inconclusive("Final stacks not verified. No moves left.")
            base, home, _ = context[0]
            home_mm = [1000*x for x in base.inverse().point(home.position)]
            tolerance_mm = 1000*min(layout["observation_tolerance_m"].values())
            if support:
                site = support["items"][0]["site"]
                if scene.review_epoch != support["epoch"] or row["held_conflicts"]:
                    raise Inconclusive("Support review expired or conflicting observations remain")
                item = assess_support(layout,geometry,row,site,scene.recent,
                                      now=now,after=cutoff,max_age_s=scene.max_age_s)
                attestation = support_receipt(support,item,cutoff,tolerance_mm)
                if attestation:
                    attestation["epoch"] = scene.review_epoch
                    if not scene.accept_operator_support(attestation):
                        raise Inconclusive("Could not bind the checked support to this stopped scene")
                elif item:
                    raise Inconclusive(f"{site} support changed after the question. Review discarded.")
                else:
                    # A fully remeasured pair can pass on its own. Otherwise the
                    # local check cannot use this answer as a measured support.
                    witness = scene._supports.get(site)
                    if not witness or witness.invalid or witness.operator_review:
                        another_window(f"{site} red/green check lacks current camera evidence")
                        continue
            report, paths = inspect(layout, geometry, row, stable=True, context=context,
                                    stack9_trial=args.stack9_trial, local_check=local,progress=True,
                                    **({"red_trial":red_trial} if red_trial else {}),
                                    **({"green_trial":args.green_trial} if getattr(args,"green_trial",None) else {}),
                                    **({"nominal_policy":args.nominal_policy} if getattr(args,"nominal_policy",None) else {}),
                                    **({"focus_site":focus} if focus else {}))
            report.update(inventory_evidence=row, source="live_takeover", after_monotonic_s=cutoff)
            report["review_epoch"] = scene.review_epoch
            if pending:
                report["pending_until_s"] = pending_until
            if bound_first:
                # READY checks one fixed proposal before the user chooses scope.
                if not wait_for_stability:
                    report["single_step"] = one
                report["support_check"] = support_check
            if support and attestation:
                report["support_review"] = attestation
            if proposed is not None:
                report["resume_proposal"] = proposed
                if not can_wait and report["plan"]["status"] == "awaiting_visible_transfer":
                    report["motion_blocker"] = "Proposed transfer not verified. RESUME discarded."
                    rejected = report["plan"].get("local_rejections",())
                    detail = next((r["reason"] for r in rejected if r["site"]==proposed["site"]
                                   and r["reason"]!="Not the proposed transfer"),None)
                    if detail:
                        report["motion_blocker"] += " " + detail
            retry = can_wait and not row["held_conflicts"] and _transient_camera_plan(layout,report,scene.recent)
            if (one and proposed and can_wait and not pending and not row["held_conflicts"]
                    and _low_base_before_ready(layout, report, proposed, scene.recent)):
                # No key has been requested yet. Wait within the original
                # deadline for a fresh valid support rather than using this one.
                another_window(f"{focus} 底红高度暂时偏低，等待重新测量。")
                continue
            if (can_wait and not proposed and not request and not row["held_conflicts"]
                    and report["plan"]["status"]=="awaiting_goal"
                    and (row.get("completed_stacks") or state.manual_site)):
                # Keep the same stopped scan alive while another column is
                # occluded. This does not extend the deadline or answer it.
                retry = True
            if report["plan"]["status"] in ("ready","awaiting_visible_transfer","awaiting_goal"):
                state.inventory = row
                state.holds = row["held_conflicts"]
            elif retry and row["relocations"]:
                remember_progress(row)
            rejected = report["plan"].get("local_rejections",())
            if (retry and not request and report["plan"]["status"]=="awaiting_visible_transfer"
                    and not placement_only and not state.pending and rejected
                    and all(r["color"]=="blue" and r["layer"]==3 and
                            f"Expected one red at {r['site']} layer 1" in r["reason"] for r in rejected)):
                # Never interrupt a different candidate's normal camera retry.
                for name in dict.fromkeys(r["site"] for r in rejected):
                    question = _support_question(scene,geometry,state,name,cutoff,now)
                    if question:
                        state.support_question = report["support_question"] = question
                        report["motion_blocker"] = f"Expected one red at {name} layer 1 | Named support review"
                        retry = False
                        break
            if not retry:
                break
            another_window(report["plan"]["reasons"][0])
    except Inconclusive as exc:
        reason = str(exc) if pending and time.monotonic() < deadline else issue or str(exc)
        if pending and state.holds:
            reason = _elevated_obstacle(layout,geometry,context,proposed,state.holds) or reason
        if issue and time.monotonic() >= deadline:
            reason = "Camera review timed out | " + reason
        failed = report or {}
        failed.update(preflight_passed=False, motion_blocker=reason, review_wait=wait,
                      after_monotonic_s=cutoff, pending_placement=state.pending, held_conflicts=state.holds)
        if bound_first:
            if not wait_for_stability:
                failed["single_step"] = one
            failed.update(support_check=support_check, retry_ready=state.retry_ready)
        if pending:
            failed["pending_until_s"] = pending_until
        write_json(folder/"preflight.json", failed)
        return None, None, reason
    def screen(candidate, path):
        move = candidate["plan"]["moves"][0]
        measured, check = local(move)
        try:
            if not measured or not check.get("valid"):
                raise ValueError(check.get("reason") or "Missing local roles during review")
            cubes,_,_ = current_cubes(layout,base,row,move,check["evidence"],"replan",time.monotonic())
        except (ValueError, Inconclusive) as exc:
            # Nothing has been dispatched. A stale or inconsistent window
            # needs another stopped review, not an inferred clear path.
            report.update(preflight_passed=False,motion_blocker=f"Home evidence rejected | {exc}")
            write_json(folder/"preflight.json",report)
            return None
        prediction = forecast_case(make_case(layout,base,move,path,1,cubes,
                                   home_sample=state.home_joint_sample),layout,
                                   **({"include_preview":True} if preview_sink() else {}))
        candidate.update(home_joint_sample=state.home_joint_sample,local_evidence=check["evidence"],
                         twin_obstacles=cubes,digital_twin=prediction)
        return prediction

    if report["preflight_passed"] and paths:
        prediction = screen(report,paths[0])
        if prediction is None:
            return None,None,report["motion_blocker"]
        # Only the stopped DONE phase may reconsider the first transfer.
        # A RESUME must always review the exact proposal already displayed.
        rejected = []
        if prediction["blocked"] and can_wait and proposed is None and len(report["plan"].get("candidates",[])) > 1:
            from dataclasses import asdict
            from holosync.rizon_stack9_motion import build_transfer
            rejected.append(dict(move=report["plan"]["moves"][0], reason=describe(prediction)))
            end = min(deadline,scene.recent[0]["observed_at_s"]+scene.max_age_s)
            for other in report["plan"]["candidates"][1:]:
                stop()
                if time.monotonic() >= end:
                    report.update(preflight_passed=False,motion_blocker="Exposure expired during review. Recheck with DONE.")
                    report["twin_rejections"] = rejected
                    write_json(folder/"preflight.json",report)
                    return None,None,report["motion_blocker"]
                path=build_transfer(other,layout,*context[0])
                candidate=dict(report,plan=dict(report["plan"],moves=[other]),base_transfers=[asdict(path)])
                trial = screen(candidate,path)
                if trial is None:
                    return None,None,report["motion_blocker"]
                if time.monotonic() >= end:
                    report.update(preflight_passed=False,motion_blocker="Exposure expired during review. Recheck with DONE.")
                    report["twin_rejections"] = rejected
                    write_json(folder/"preflight.json",report)
                    return None,None,report["motion_blocker"]
                if not trial["blocked"]:
                    report,paths,prediction = candidate,[path],trial
                    break
                rejected.append(dict(move=other,reason=describe(trial)))
            report["twin_rejections"] = rejected
        if prediction["blocked"]:
            report.update(preflight_passed=False, motion_blocker=describe(prediction))
            state.assistance = hold_detail(report["plan"]["moves"][0], "replan", prediction, 1)
            record_hold(folder, state.assistance, "NO_ACTIVE_SESSION")
    if wait:
        report["review_wait"] = wait
    if pending and report["preflight_passed"]:
        stop()
        if time.monotonic() >= min(deadline,scene.recent[0]["observed_at_s"]+scene.max_age_s):
            report.update(preflight_passed=False,motion_blocker="Resume review expired before dispatch.")
    write_json(folder/"preflight.json", report)
    if not report["preflight_passed"] or not paths:
        return None, None, report.get("motion_blocker") or " | ".join(report["plan"]["reasons"]) or "No verified first move"
    return report, paths[0], None


@dataclass
class _Decision:
    report: dict | None = None
    issue: str | None = None
    path: object = None
    folder: object = None
    one: bool = False
    cutoff: float | None = None


def _authorize(args, root, feed, layout, geometry, context, state, key, first, attempt,
               inspect, record_hold, log, location, *, named):
    """Both scopes bind the first departure to the task displayed at READY."""
    tol = 1000*min(layout["observation_tolerance_m"].values())
    anchor = first
    move = first["plan"]["moves"][0]
    def support_dispute(issue):
        return ("Persistent red discrepancy" in issue or
                (is_blue_release(move) and not state.holds and
                 f"Placement review at {move['site']} | inconsistent table height | " in issue
                 and " (red) | " in issue)
                or
                (getattr(args,"resume_session",None) is not None
                 and issue.startswith(f"SUPPORT REVIEW | {move['site']} | ")
                 and issue.endswith("Unexplained red outside base band")))
    if named:
        require_stopped()
        print(f"WAIT READY | {move['site']} L{move['layer']} | 等待新的稳定画面，机械臂保持停止。",flush=True)
        preview, _, issue = _review(feed,args,layout,geometry,context,root/f"ready_{attempt:02d}",
            time.monotonic(),key,inspect,record_hold,state,proposed=move,one=True,wait_for_stability=True,
            expected_support=anchor.get("support_review"))
        if issue or preview.get("complete"):
            if issue and support_dispute(issue):
                state.selected = deepcopy(move)
                state.manual_site = move["site"]
            return _Decision(preview,issue)
        if not same_task(anchor,preview,tol):
            return _Decision(issue="Scene or proposed transfer changed before READY")
        first = preview
        move = first["plan"]["moves"][0]
    xyz = [round(1000*x,1) for x in move["source_center_ots_m"]]
    require_stopped()
    green_trial = getattr(args,"green_trial",None)
    if green_trial:
        green_trial.require(layout,move,first["plan"]["site_prefix_layers"])
    if getattr(args,"nominal_policy",None):
        args.nominal_policy.require(layout,move,first["plan"]["site_prefix_layers"])
    limit = min(args.wait_seconds, StackOperator.camera_wait_s)
    print(f"READY | {move['color']} {xyz} mm OTS -> {move['site']} L{move['layer']} | "
          f"Digital Twin passed. Stopped at {location}.",flush=True)
    message = ("RESUME 仅执行 S4 中绿一次，使用原始位置指令，回 Home 后停下。"
               if green_trial else "RESUME 继续剩余任务，每步回 Home 复核。RESUME ONE 仅执行当前一步。")
    print(message+"\n请核对空爪张开、位姿和路径，确认人员已撤离、工位防护及停止装置可用。",flush=True)
    log("WAIT_RESUME", move=move, single_step_only=bool(green_trial), named_review=named, motion_authorized=False)
    if current_operator.get() is not None:
        current_operator.get().ready(move)
    answer = prompt(key, "RESUME")
    one = isinstance(answer,tuple)
    if one and answer[1] != "RESUME ONE":
        raise ValueError("Unknown resume scope")
    cutoff = answer[0] if one else answer
    one = one or bool(green_trial)
    deadline = cutoff + limit if one or named else None
    log("RESUME_REQUEST", cutoff=cutoff, single_step=one, pending_until_s=deadline)
    scope = "ONE" if one else "BATCH"
    if deadline is not None:
        print(f"{scope} PENDING | {move['site']} L{move['layer']} | 首步复核最多等 {limit:g} 秒，通过即执行。"
              "请保持撤离，等待时按 Enter、Esc 或 Ctrl+C 取消。",flush=True)
    new = root/f"resume_{attempt:02d}"
    checked, path, issue = _review(feed,args,layout,geometry,context,new,cutoff,key,inspect,record_hold,
                                   state,proposed=move,one=one,expected_support=anchor.get("support_review"),
                                   pending_until=deadline,expected_epoch=first.get("review_epoch"))
    if not issue and checked.get("complete"):
        return _Decision(checked,cutoff=cutoff)
    if not issue and (not same_task(first,checked,tol) or not same_task(anchor,checked,tol)):
        issue = "Inventory or proposed transfer changed. RESUME discarded."
    drain(key, enter_stops=True)
    require_stopped()
    if not issue and deadline is not None and time.monotonic() >= deadline:
        issue = "Resume review timed out"
    if not issue and checked.get("pending_until_s") != deadline:
        issue = "Resume observation deadline changed. RESUME discarded."
    if issue:
        log("RESUME_DISCARDED",reason=issue,motion_authorized=False)
        if deadline is not None and ("ELEVATED OBSERVATION" in issue or support_dispute(issue)):
            state.selected = deepcopy(move)
            state.manual_site = move["site"]
        print(f"{scope} CANCELLED | 本次请求已取消，不会自动出发。{issue}",flush=True)
        return _Decision(issue=issue,cutoff=cutoff)
    return _Decision(checked,path=path,folder=new,one=one,cutoff=cutoff)


def _restart_scan(feed,state,layout,geometry,cutoff,seconds,key,request=None):
    def stop():
        require_stopped()
        drain(key,enter_stops=True)
    print("RESUME SCAN | 正在用新画面核对历史位置和障碍，保持撤离。",flush=True)
    return collect(feed,state,layout,geometry,cutoff,time.monotonic()+seconds,
                   time.monotonic,stop,request=request)


def _restart_done(feed,args,layout,geometry,context,folder,cutoff,key,inspect,record_hold,state,request):
    scene,row,answer,supports = _restart_scan(feed,state,layout,geometry,cutoff,args.wait_seconds,key,request)
    write_json(folder/"restart-confirmation.json",dict(question=request,answer=answer,done_at_s=cutoff,
               inventory_evidence=row,motion_authorized=False,entry_authorized=False))
    # Only one support can be used for a transfer. Evaluate it using
    # the same support receipt and the ordinary stopped planning gate.
    named = dict(scope="support",items=[supports[0]["prompt"]],epoch=scene.review_epoch) if supports else None
    print("RESUME CHECKED | 已核实断点，正在重新规划。未授权运动。",flush=True)
    return _review(feed,args,layout,geometry,context,folder,cutoff,key,inspect,record_hold,
                   state,wait_for_stability=True,request=named,restored_scene=scene)


def _manual_end(root, feed, state, task, cutoff, key, seconds, geometry, log):
    """One post-action observation only. Never return to the dispatch loop."""
    def stop():
        require_stopped()
        drain(key, enter_stops=True)

    stop()
    result = manual_result(task,state,cutoff)
    write_json(root/"manual-report.json",result)
    try:
        feed.begin_inventory(cutoff)
        scene,_ = feed.review_window(seconds,cutoff,stop,geometry,None,last_seen=None)
        stop()
        result = check_last_blue(scene,state,task,cutoff=cutoff,now=time.monotonic())
    except (Inconclusive,RuntimeError) as exc:
        result["scene_issue"] = str(exc)
    require_stopped()
    write_json(root/"manual-result.json",result)
    site = task["site"]
    log(result["status"], site=site, placement_verified=result["placement_verified"],
        complete=result["complete"], motion_authorized=False, result="manual-result.json")
    if result["complete"]:
        write_json(root/"final-scene.json",dict(complete=True,scene=result["goal"]))
        print("COMPLETE | 人工代放后相机已核实全场。本轮结束。",flush=True)
        return 0
    if result["placement_verified"]:
        print(f"MANUAL_CONFIRMED | {site} 顶蓝已核实，整场仍有未核实观测。请勿重复放置。",flush=True)
    else:
        print(f"MANUAL_REPORTED | 已记录人工反馈，{site} 顶蓝或原取块位未获相机核实。请勿重复放置。",flush=True)
    print("本轮已结束。未授权运动，未判定整场完成。",flush=True)
    return 2


def _finish_whole_task(shared, root, question, task, cutoff, log):
    """Consume only the explicitly displayed terminal question. No camera or motion calls."""
    require_stopped()
    snap = shared.confirm(question,cutoff)
    result = dict(snap["stack9"], complete=snap["complete"], scope=question["scope"],
                  revision=snap["revision"], session_id=snap["color_sort_session_id"],
                  task=task, done_at_s=cutoff, placement_verified=False)
    write_json(root/"manual-result.json",result)
    final = root/"final-scene.json"
    verdict = dict(complete=True,scene=result,verification=result["verification"])
    if final.exists():
        verdict["prior_scene"] = json.loads(final.read_text(encoding="utf8"))
    write_json(final,verdict,replace=True)
    log("COMPLETE", verification=result["verification"], revision=result["revision"],
        scope=question["scope"], motion_authorized=False, result="manual-result.json")
    print("COMPLETE | S1–S4 已由人工验收。保留相机原始记录。本轮结束，未授权运动。",flush=True)
    return 0


def _restart_timeout(exc, shared, root, feed, layout, state, request, cutoff,
                     attempt, key, log, record_card):
    """A failed restart can only end here. Never enter dispatch or reuse its DONE."""
    require_stopped()
    location = review_pose_name()
    log("RECOVERY_TIMEOUT", **exc.details, held_conflicts=state.holds,motion_authorized=False)
    print(f"RECOVERY TIMEOUT | {exc} | 断点未通过，机械臂保持停止。",flush=True)
    if (not shared or set(shared.board.sites)!={"S1","S2","S3","S4"}
            or location not in ("station Home","Home") or state.pending or not request
            or request["scope"]!="resume_inventory"):
        raise exc
    scene = feed.stopped_review_scene()
    now = time.monotonic()
    if (not isinstance(scene,StationaryScene) or scene.layout!=layout
            or scene.review_epoch!=request["epoch"] or scene.continuity_epoch!=request["continuity_epoch"]
            or len(scene.recent)!=7 or not cutoff<scene.recent[0]["observed_at_s"]
            or not scene.last_timestamp<=now<=scene.recent[0]["observed_at_s"]+scene.max_age_s
            or any(r.get("frame_id")!=layout["frame"] or r.get("calibration_id")!=layout["calibration_id"]
                   or any(t.get("visible") is False or t.get("evidence")=="held_obstacle" for t in r["tracks"])
                   for r in scene.recent)):
        raise exc
    task = last_blue_task(scene,state,now=now)
    guidance = manual_guidance(layout,state,task,whole_task=True) if task else final_guidance(layout,state)
    shared.update("HUMAN_TAKEOVER",inventory=state.inventory,holds=state.holds,reason=str(exc))
    question = shared.ask(time.monotonic())
    card = dict(reason=str(exc),attempt=attempt+1,layout=layout,state=state,review_request=question,
                stop_location=location,scene_row=scene.recent[-1])
    record_card(card,guidance)
    print("仅可人工验收或按 Esc 退出。本轮不再恢复机械臂运动。",flush=True)
    for action in guidance["actions"]:
        print("  "+action,flush=True)
    _show_request(question)
    with show_takeover(root,guidance=guidance,**card):
        answer = prompt(key,"DONE")
    log("DONE",cutoff=answer,review_request=question,motion_authorized=False,
        manual_fallback=True,manual_task=task)
    return _finish_whole_task(shared,root,question,task,answer,log)


def supervise(args, root, feed, layout, geometry, context, home, row, report, *,
              batch, inspect, record_hold, checkpoint=None):
    """Only the live twin batch calls this loop. Never replay a previous START."""
    if checkpoint is not None and (report["preflight_passed"] or row is not None):
        raise ValueError("Recovery may only start from an unapproved, stopped Home")
    feed.supervised_review = True
    red_trial = getattr(args,"red_trial",None)
    if red_trial and (not checkpoint or not checkpoint.get("pending") or args.max_moves!=3):
        raise ValueError("Red trial requires the three-move S1 release checkpoint")
    green_trial = getattr(args,"green_trial",None)
    if green_trial and (red_trial or not checkpoint or checkpoint.get("pending") or args.max_moves!=1):
        raise ValueError("S4 green requires a stopped four-base checkpoint and one pick")
    shared = getattr(args,"stack9_shared",None)
    collab = getattr(args,"collaboration",None)
    state = ReviewState(deepcopy(row),home_joint_sample=None if (home.get("mode")=="station-route"
                        and home.get("rdk_link")!=LINK_VERSION)
                        else deepcopy(home.get("home_joint_sample")))
    if report["preflight_passed"] and row:
        try:
            return batch(args, root, feed, layout, geometry, context, row, report, home, supervised=True)
        except StoppedReview as exc:
            reason, used = str(exc), exc.used
            if exc.state is not None:
                state = exc.state
    else:
        reason = (report.get("motion_blocker") or report.get("camera_check",{}).get("reason")
                  or " | ".join(report["plan"]["reasons"]) or "Initial inventory needs review")
        used = 0
    release_to_operator(home, root, context[0][1])
    restoring = checkpoint is not None
    recheck_after_release = False
    rescan_failed = False
    if restoring:
        state = restart_state(checkpoint,state.home_joint_sample)
        if state.pending_turn:
            if not (collab and shared and state.pending and state.pending["color"]=="green"
                    and not checkpoint.get("demo_pause") and review_pose_name()=="station Home"):
                raise ValueError("Release recovery requires a stopped station and a named operator check")
        if checkpoint.get("demo_pause"):
            if not collab or not shared or state.pending:
                raise ValueError("Collaboration recovery requires a stopped demo session")
            state.demo_pause = deepcopy(checkpoint["demo_pause"])
            restoring = False
            reason = "Restored operator step. Check the displayed state without repeating the move."
        if green_trial:
            layout = reviewed_layout(layout,state.inventory["layer_reviews"])
            feed.adopt_reviewed_layout(layout)
        write_json(root/"restart-source.json",checkpoint)
        if state.pending:
            # The old pick position is still occupied in the accounted map.
            # Do not use a completed-column recovery scan for an open release.
            restoring = False
            reason = f"Pending release at {state.pending['site']}. Review current evidence at Home."
    budget = None if args.max_moves is None else args.max_moves - used
    with (root/"takeover.jsonl").open("x", encoding="utf8", buffering=1) as events:
        def log(state, **info):
            print(json.dumps(dict(state=state, monotonic_s=time.monotonic(), remaining_budget=budget,
                                  person_checked=False, entry_authorized=False, **info),
                             allow_nan=False, ensure_ascii=True), file=events)

        def record_card(card,guidance):
            if current_operator.get() is not None:
                current_operator.get().review(card, guidance)
            # A new prompt supersedes the old prompt even when no new frame was
            # acquired. Bind an Esc checkpoint to the actual last displayed card.
            log("HUMAN_TAKEOVER",guidance=guidance,**{k:card.get(k) for k in (
                "attempt","reason","placement_feedback","review_request","assistance",
                "stop_location","selected","hold","conflict")})
            if (not restoring and not state.pending and not state.conflict and not state.external_veto and state.inventory
                    and (root/"images/manifest.json").is_file() and (root/"rdk-link.jsonl").is_file()):
                try:
                    if collab and (is_collaboration(state.demo_pause) or is_collision(state.demo_pause)):
                        from holosync.stack9_collaboration_restart import save_collaboration_checkpoint
                        save_collaboration_checkpoint(root,layout,context[1],state,collab)
                    else:
                        write_checkpoint(root,layout,context[1],state)
                except (OSError,ValueError) as exc:
                    print("Checkpoint unavailable |",exc,flush=True)

        attempt = 0
        cutoff = None
        try:
            while True:
                attempt += 1
                external = state.external_veto
                # The late hit can also arrive while reviewing the last blue
                # or between READY and RESUME, before a station batch exists.
                if (not external and not restoring and not state.pending and not state.conflict
                        and not red_trial and not green_trial and state.inventory
                        and review_pose_name()=="station Home"
                        and (state.demo_pause or {}).get("collaboration") in (None,"last_blue")
                        and not state.assistance):
                    external = _external_obstacle(feed)
                if external:
                    require_stopped()
                    if (review_pose_name()!="station Home" or feed.in_transition or state.pending
                            or state.conflict or restoring or not state.inventory or red_trial or green_trial):
                        raise ValueError("External review needs an idle station Home before dispatch")
                    # A new sighting replaces the displayed question. Never let
                    # an earlier DONE clear a subsequently acquired obstacle.
                    external = state.external_veto = _external_obstacle(feed)
                    if not external:
                        raise ValueError("Lost the external obstacle latch")
                    reason = external["reason"]
                    observation = external_review.question(external)
                    if shared and layout.get("layout_kind")=="surveyed_panels":
                        final = last_blue_card(layout,state.inventory)
                        if final and (not state.holds or state.demo_pause):
                            state.demo_pause = dict(final,external_obstacle=observation)
                        elif state.demo_pause:
                            raise ValueError("Check the external obstruction before a separate relocation review")
                    log("EXTERNAL_HOLD", observation=observation, motion_authorized=False)
                if getattr(args,"nominal_policy",None) and state.inventory:
                    view=reviewed_layout(layout,state.inventory.get("layer_reviews",{}))
                    if view!=layout:
                        layout=view
                        feed.adopt_reviewed_layout(layout)
                if (not external and collab and not state.pending and not state.demo_pause and not state.holds
                        and not state.conflict and not state.assistance and state.inventory):
                    state.demo_pause=collab.card(layout,state.inventory)
                if state.inventory and reviewed_sites(layout) - state.inventory.get("layer_reviews",{}).keys():
                    layout = reviewed_layout(layout,state.inventory.get("layer_reviews",{}))
                    feed.adopt_reviewed_layout(layout)
                if hasattr(feed,"set_operator_support"):
                    feed.set_operator_support(None)
                exhausted = (budget is not None and budget <= 0) or bool(red_trial and len(red_trial.committed)==3)
                if red_trial:
                    require_stopped()
                    if review_pose_name() != "station Home":
                        raise ValueError("Red trial requires a verified station Home stop")
                    if exhausted and not state.pending:
                        # A separate scene or controller problem after the last
                        # automatic placement cannot count as a clean finish.
                        log("RED_TRIAL_HALTED",reason=reason,motion_authorized=False)
                        return 2
                receipt_only = exhausted and state.pending is not None
                if restoring:
                    with console_keys(single_press=True) as key:
                        snapshot,_,request,_ = _restart_scan(feed,state,layout,geometry,time.monotonic(),
                                                            args.wait_seconds,key)
                    if green_trial and (review_pose_name()!="station Home" or request["scope"]!="resume_inventory"
                            or len(request["items"])!=4 or {i["site"] for i in request["items"]}!=green_trial.depths.keys()
                            or any(i["levels"]!=["red"] or i["missing"] for i in request["items"])):
                        raise ValueError("S4 trial requires all four red bases at stopped station Home")
                    log("RESUME_INVENTORY",checkpoint=checkpoint["source"],motion_authorized=False)
                else:
                    snapshot = getattr(feed, "stopped_review_scene", lambda: None)()
                    request = (None if state.demo_pause or external else
                               _offer(snapshot,geometry,state,cutoff,time.monotonic(),
                                       reason=reason,allow_support=not exhausted and not red_trial))
                    if (not request and shared and collab and not exhausted and not external
                            and not state.demo_pause and not state.pending and not state.assistance
                            and not state.conflict and state.inventory and state.holds
                            and review_pose_name()=="station Home"):
                        snapshot,request = _covered_question(feed,snapshot,state,layout,geometry,args.wait_seconds)
                    if not request and state.pending and isinstance(snapshot,StationaryScene):
                        with console_keys(single_press=True) as key:
                            snapshot,request = _release_preview(feed,geometry,state,args.wait_seconds,key)
                    if state.pending_turn and not request:
                        raise ValueError(f"Cannot verify {state.pending['site']} green and empty source. "
                                         "Keep stopped. Check visibility, alignment and clearance before retrying.")
                if red_trial and request and request["scope"]!="measured_layer":
                    raise ValueError("Only a named red placement can be confirmed in this trial")
                if (not external and shared and not request and not exhausted and not restoring and not red_trial
                        and not green_trial and not state.demo_pause and (not collab or len(collab.turns)==3)
                        and review_pose_name() in ("station Home","Home")):
                    state.demo_pause=_ordinary_blue_review(layout,state,reason)
                hint = (manual_corners(layout,geometry,state)
                        if not external and not red_trial and not request and not exhausted and not state.demo_pause else None)
                if not external and not red_trial and not request and not hint and state.assistance and not state.demo_pause:
                    hint = assistance_hint(layout,geometry,context,state,snapshot,time.monotonic(),budget)
                    if hint.get("relocation"):
                        from holosync.stack9_hold import write_notice
                        preview = root/f"staging_{attempt:02d}.html"
                        write_notice(preview,dict(state.assistance,relocation=hint["relocation"],
                                                  controller_status="STOPPED_REVIEW"))
                        hint["notice"] = preview.name
                hold = state.assistance
                state.assistance = None
                feedback = (feed.stopped_placement_feedback(state.pending,cutoff)
                            if state.pending is not None and not request else None)
                require_stopped()
                location = review_pose_name()
                # A named question can use new evidence. A second unscoped
                # scan at the same stopped boundary cannot be requested.
                last_blue = (state.demo_pause or {}).get("collaboration")=="last_blue"
                active_turn = bool(last_blue or collab and (is_collaboration(state.demo_pause) or is_collision(state.demo_pause)))
                base_question = request if request and request["scope"]=="covered_base" else None
                clearance_card = state.demo_pause if active_turn and is_collision(state.demo_pause) else None
                clearance_prior = deepcopy(state.inventory) if clearance_card else None
                demo_question = observation if external else None
                if active_turn:
                    if location not in ("station Home","Home"):
                        raise ValueError("Collaboration needs a stopped Home receipt")
                    if getattr(args,"collision_demo",False) and state.demo_pause["collaboration"]=="move_blues":
                        state.demo_pause["collision_demo"]=True
                    if state.demo_pause.get("retry_after_done"):
                        state.demo_pause["review_sites"] = sorted(state.demo_pause["before"])
                        if is_collision(state.demo_pause):
                            state.demo_pause["check_bases"]=True
                    demo_question = turn_question(state.demo_pause)
                    if collab:
                        collab.event("operator_prompt",card=state.demo_pause)
                manual = not external and rescan_failed and not request and not hint and not hold and not active_turn
                task = None
                if manual and not red_trial and not exhausted and location in ("Home","station Home"):
                    task = last_blue_task(snapshot,state,now=time.monotonic())
                if shared:
                    shared.update("HUMAN_TAKEOVER",inventory=state.inventory,holds=state.holds,
                                  move=None if base_question else state.pending or state.selected,
                                  reason=reason,review=request or demo_question)
                can_finish = bool(not base_question and not external and shared and not red_trial and not restoring and (not active_turn or last_blue) and location in ("Home","station Home")
                                  and set(shared.board.sites)=={"S1","S2","S3","S4"})
                whole = bool(task and can_finish)
                if whole:
                    request = shared.ask(time.monotonic())
                card = dict(reason=reason, attempt=attempt, state=state, review_request=request,
                            assistance=hint, hold=hold, selected=state.selected, placement_feedback=feedback,
                            stop_location=location, layout=layout, conflict=state.conflict,
                            scene_row=snapshot.recent[-1] if isinstance(snapshot,StationaryScene)
                            and snapshot.recent else None)
                if external:
                    diagnosis = external_review.diagnose(feed,external,layout)
                    log("EXTERNAL_EVIDENCE",observation=observation,diagnosis=diagnosis,motion_authorized=False)
                    require_stopped()
                    guidance = external_review.guidance(external,diagnosis,state.demo_pause if last_blue else None)
                else:
                    guidance = (manual_guidance(layout,state,task,whole_task=whole)
                                if manual else takeover_guidance(**card))
                if red_trial:
                    guidance = dict(guidance,
                        actions=["保持全部方块原位，勿代放或扶正。仅核对本轮底红及其原取块位。",
                                 "如现场有误或需要移动方块，请退出试验。", *(
                                 ["核实指定底红和原位已空后输入 DONE。"] if request
                                 else ["未出现点名确认时，DONE 仅申请复查。"])])
                if can_finish and not whole:
                    guidance["allow_all"] = True
                record_card(card,guidance)
                print(f"\nHUMAN TAKEOVER | Controller stop confirmed at {location}. Auto run ended. {reason}\n"
                      "No person tracking. Verify stopped and secure against restart locally before entry.",
                      flush=True)
                print(f"{guidance['category'].upper()} | {guidance['title']}", flush=True)
                for action in guidance["actions"]:
                    print("  " + action, flush=True)
                if feedback:
                    print(feedback["message"],flush=True)
                if receipt_only and not whole:
                    print("MOVE LIMIT | 0 moves left. DONE verifies the last placement only. No RESUME.",flush=True)
                if request:
                    _show_request(request)
                if hint and hint.get("source_mm"):
                    print(f"OTS mm | {hint['color']} {hint['source_mm']} -> {hint['site']} L{hint['layer']}",
                          flush=True)
                    if hint.get("relocation") and guidance["category"] == "manual":
                        print(f"STAGE ONLY | OTS mm {hint['relocation']['center_mm']} | {preview}",flush=True)
                print(guidance["done"] + " DONE 不启动机械臂。",flush=True)
                if can_finish and not whole:
                    print("若四堆都已完成，输入 ALL 打开整场验收。ALL 本身不确认、不启动。",flush=True)
                folder = root/f"review_{attempt:02d}"
                with console_keys(single_press=True) as key:
                    with show_takeover(root, guidance=guidance, **card):
                        if request and request["scope"]=="measured_layer":
                            cutoff = prompt(key,"DONE",allow_all=can_finish,allow_rescan=True)
                        else:
                            cutoff = (prompt(key,"DONE",allow_all=True)
                                      if can_finish and not whole else prompt(key,"DONE"))
                    if isinstance(cutoff,tuple) and cutoff[1]=="RESCAN":
                        require_stopped()
                        cutoff = cutoff[0]
                        log("RESCAN",cutoff=cutoff,review_request=request,motion_authorized=False)
                        continue
                    if can_finish and not whole and isinstance(cutoff,tuple) and cutoff[1]=="ALL":
                        require_stopped()
                        request = shared.ask(time.monotonic())
                        guidance = final_guidance(layout,state)
                        card.update(review_request=request,attempt=attempt+1)
                        log("FINAL_REVIEW",opened_by="ALL",motion_authorized=False)
                        record_card(card,guidance)
                        _show_request(request)
                        with show_takeover(root,guidance=guidance,**card):
                            cutoff = prompt(key,"DONE")
                        whole = True
                    if (root/"checkpoint.json").is_file():
                        invalidate_checkpoint(root)
                    state.selected = state.conflict = None
                    if not active_turn:
                        state.demo_pause = None
                    log("DONE", cutoff=cutoff, review_request=request or demo_question, motion_authorized=False,
                        manual_fallback=manual,manual_task=task)
                    if not whole and not external and last_blue and (new_hit := _external_obstacle(feed)):
                        require_stopped()
                        state.external_veto = new_hit
                        log("EXTERNAL_CHANGED",motion_authorized=False)
                        continue
                    if not whole and not external and not last_blue and hasattr(feed,"stopped_recheck"):
                        require_stopped()
                        feed.stopped_recheck(cutoff)
                    if whole:
                        return _finish_whole_task(shared,root,request,task,cutoff,log)
                    turn_report = None
                    if shared and (request or demo_question):
                        turn_report = shared.report(request or demo_question,cutoff)
                    if base_question:
                        from holosync.stack9_covered_base import apply_answer
                        require_stopped()
                        state.inventory = apply_answer(layout,state.inventory,base_question,turn_report,cutoff)
                        log("HUMAN_CONFIRMED",scope="covered_base",site=base_question["site"],
                            question=base_question,operator_report=turn_report,motion_authorized=False)
                        print(f"CHECK ACCEPTED | {base_question['site']} 底红、中绿已确认。正在复核实时障碍物。",flush=True)
                    if external:
                        require_stopped()
                        if not feed.stopped_recheck(cutoff,expected=external):
                            log("EXTERNAL_CHANGED",motion_authorized=False)
                            continue
                        state.external_veto = None
                        recheck_after_release = True
                        log("EXTERNAL_RESCAN",after=cutoff,motion_authorized=False)
                    if task:
                        code = _manual_end(root,feed,state,task,cutoff,key,args.wait_seconds,geometry,log)
                        if shared:
                            if code==0:
                                shared.verified()
                            else:
                                shared.update("MANUAL_REPORTED",reason="Whole scene unverified")
                        return code
                    previous_pending = state.pending
                    if restoring:
                        try:
                            first,_,issue = _restart_done(feed,args,layout,geometry,context,folder,cutoff,key,
                                                          inspect,record_hold,state,request)
                        except RecoveryTimeout as exc:
                            if green_trial:
                                raise ValueError("S4 trial could not restore four red bases. No motion.") from exc
                            return _restart_timeout(exc,shared,root,feed,layout,state,request,
                                                    cutoff,attempt,key,log,record_card)
                        restoring = False
                        log("RESUME_CONFIRMED",motion_authorized=False,review_folder=folder.name)
                    else:
                        first, _, issue = _review(feed,args,layout,geometry,context,folder,cutoff,key,inspect,record_hold,
                                                  state,wait_for_stability=True,placement_only=receipt_only,
                                                  request=None if base_question else request,terminal_only=exhausted and not receipt_only,
                                                  **({"turn_report":turn_report} if active_turn or
                                                     (request and request["scope"]=="measured_layer") else {}))
                    if demo_question and (first or {}).get("collision_pause"):
                        require_stopped()
                        log("HUMAN_CONFIRMED",scope="collaboration_turn",question=demo_question,
                            review_folder=folder.name,motion_authorized=False)
                        reason = "Digital Twin | " + first["collision_pause"]["status"] + " | move marked blue only"
                        rescan_failed = False
                        continue
                    if active_turn and demo_question and state.demo_pause is None:
                        recheck_after_release = True
                        log("HUMAN_CONFIRMED",scope="collaboration_turn",question=demo_question,
                            review_folder=folder.name,motion_authorized=False)
                    if request and request["scope"]=="measured_layer":
                        item, = request["items"]
                        receipt = state.inventory.get("layer_reviews",{}).get(item["site"])
                        # A failed upper-layer review leaves the existing red
                        # receipt intact. Camera-only receipts have no DONE.
                        accepted = bool(state.pending is None and receipt
                                        and receipt.get("source")=="operator_and_camera"
                                        and receipt.get("done_at_s")==cutoff
                                        and all(receipt.get(k)==item[k] for k in ("site","layer","color")))
                        if accepted:
                            layout = reviewed_layout(layout,state.inventory["layer_reviews"])
                            recheck_after_release = True
                        log("HUMAN_CONFIRMED" if accepted else "LAYER_CHECK_REJECTED",
                            scope="measured_layer",site=item["site"],layer=item["layer"],color=item["color"],
                            review_folder=folder.name,motion_authorized=False)
                    if state.inventory and reviewed_sites(layout) - state.inventory.get("layer_reviews",{}).keys():
                        layout = reviewed_layout(layout,state.inventory.get("layer_reviews",{}))
                    if (first or {}).get("operator_check"):
                        require_stopped()
                        if shared:
                            shared.update("AWAITING_REVIEW",inventory=state.inventory,holds=state.holds)
                        reason = "Check the remaining green and the four stacks. Do not move cubes."
                        rescan_failed = False
                        continue
                    if shared:
                        plan = (first or {}).get("plan") or {}
                        shared.update("AWAITING_REVIEW" if issue else "READY",inventory=state.inventory,
                                      depths=plan.get("site_prefix_layers"),holds=state.holds,
                                      move=next(iter(plan.get("moves",())),None),reason=issue)
                    if request and request["scope"] in ("completed_stack","release_stack"):
                        accepted = [name for name,receipt in state.inventory.get("completed_stacks",{}).items()
                                    if receipt.get("done_at_s")==cutoff]
                        if request["scope"] == "release_stack" and state.pending is None:
                            recheck_after_release = True
                        log("HUMAN_CONFIRMED" if accepted else "STACK_CHECK_REJECTED",
                            scope=request["scope"],sites=accepted,review_folder=folder.name,motion_authorized=False)
                    if issue:
                        if (external or last_blue) and (repeat := _external_obstacle(feed)):
                            state.external_veto = repeat
                            log("EXTERNAL_REPEATED",motion_authorized=False)
                            continue
                        if active_turn and state.demo_pause:
                            if state.demo_pause.get("retry_after_done"):
                                reason = "Collaboration confirmation blocked | " + issue
                                log("COLLABORATION_BLOCKED",reason=reason,motion_authorized=False)
                                if shared:
                                    shared.update("MANUAL_REPORTED",reason=reason)
                                print(reason,flush=True)
                                return 2
                            # A failed observation does not establish whether
                            # the operator has already moved the requested cubes.
                            state.demo_pause["retry_after_done"]=True
                        if green_trial:
                            raise ValueError(f"S4 trial remains stopped at Home. {issue}")
                        if manual:
                            result = manual_result(None,state,cutoff)
                            result["scene_issue"] = issue
                            write_json(root/"manual-result.json",result)
                            log("MANUAL_REPORTED",reason=issue,motion_authorized=False)
                            if shared:
                                shared.update("MANUAL_REPORTED",reason=issue)
                            print(f"MANUAL_REPORTED | 人工核查后仍未通过。本轮结束，未授权运动。{issue}",flush=True)
                            return 2
                        # Compare task progress, not transient track IDs or
                        # changing text such as "extra red" vs "held obstacle".
                        rescan_failed = (not active_turn and not request and not hint and not hold
                                         and not (previous_pending and not state.pending))
                        reason = issue
                        continue
                    rescan_failed = False
                    if manual:
                        recheck_after_release = True
                    if red_trial and first.get("complete"):
                        raise ValueError("Unexpected full-stack verdict in a red-only trial")
                    if green_trial and first.get("complete"):
                        raise ValueError("Unexpected full-stack verdict in S4 trial")
                    if first.get("complete"):
                        if shared:
                            shared.verified(review=first.get("human_review"))
                        source = "Operator + cameras" if first.get("human_review") else "Cameras"
                        log("COMPLETE",verification=source)
                        print(f"COMPLETE | {source} verified all stacks. No resume.", flush=True)
                        return 0
                    if exhausted:
                        if first.get("placement_verified"):
                            if red_trial:
                                require_stopped()
                                log("RED_TRIAL_END",placement_verified=red_trial.finished,motion_authorized=False)
                                return 0 if red_trial.finished else 2
                            if first.get("final_review_available"):
                                log("PLACEMENT_VERIFIED",folder=folder.name,motion_authorized=False)
                                reason = "Last placement verified. Check final stack order separately. No moves left."
                                continue
                            log("MOVE_LIMIT",placement_verified=True,folder=folder.name)
                            print("PLACEMENT VERIFIED | Move limit reached. Test ended. No further commands.",flush=True)
                            return 0
                        log("MOVE_LIMIT")
                        print("Move limit reached. No further commands.", flush=True)
                        return 2
                    move = first["plan"]["moves"][0]
                    if collab:
                        new_turn=collab.card(layout,first["inventory_evidence"])
                        if new_turn:
                            state.inventory=deepcopy(first["inventory_evidence"])
                            state.demo_pause=new_turn
                            reason="Station Home | Operator step due. No motion authorized."
                            continue
                        collab.replanned(move)
                    if red_trial:
                        red_trial.check_depths(first["plan"]["site_prefix_layers"])
                        red_trial.require(move)
                    require_stopped()
                    if first.get("support_review"):
                        receipt = first["support_review"]
                        if not feed.set_operator_support(receipt):
                            reason = "Camera changed before support check completed. DONE needed again."
                            continue
                        log("SUPPORT_CHECKED",support_review=receipt,motion_authorized=False)
                        print(f"SUPPORT CHECKED | {move['site']} 红绿已由人工和相机联合核对。机械臂仍停止。",flush=True)
                    named = bool(checkpoint or recheck_after_release or first.get("support_review")
                                 or request and request["scope"]=="support")
                    decision = _authorize(args,root,feed,layout,geometry,context,state,
                        key,first,attempt,inspect,record_hold,log,location,named=named)
                    if decision.cutoff is not None:
                        cutoff = decision.cutoff
                    if decision.issue:
                        if green_trial:
                            raise ValueError(f"S4 approval discarded. {decision.issue}")
                        reason = decision.issue
                        if clearance_card and decision.cutoff is not None:
                            retry = after_clearance_veto(clearance_card,clearance_prior,state,layout,context[0][0],reason)
                            if retry:
                                require_stopped()
                                state.demo_pause = retry
                                state.selected = state.manual_site = None
                                collab.event("clearance_veto",reason=reason,cleared_mm=retry["cleared_mm"])
                        continue
                    checked, path, new = decision.report, decision.path, decision.folder
                    if green_trial:
                        if checked.get("complete") or not decision.one or len(checked["plan"]["moves"])!=1:
                            raise ValueError("Missing S4 single-transfer confirmation")
                        green_trial.require(layout,checked["plan"]["moves"][0],checked["plan"]["site_prefix_layers"])
                    if red_trial:
                        if checked.get("complete") or not checked["plan"]["moves"]:
                            raise ValueError("Missing next red after stopped review")
                        red_trial.check_depths(checked["plan"]["site_prefix_layers"])
                        red_trial.require(checked["plan"]["moves"][0])
                    if checked.get("complete"):
                        if shared:
                            shared.verified(review=checked.get("human_review"))
                        log("COMPLETE")
                        print("COMPLETE | Goal already verified. No motion.", flush=True)
                        return 0
                next_args = copy(args)
                next_args.enable = False
                next_args.max_moves = 1 if decision.one else budget
                require_stopped()
                log("RESUME_VERIFIED", folder=new.name, single_step=decision.one)
                recheck_after_release = False
                with fresh_resume(new, path, one=decision.one, pending_until=checked.get("pending_until_s")) as grant:
                    try:
                        return batch(next_args,new,feed,layout,geometry,context,checked["inventory_evidence"],
                                     checked,None,supervised=True,resume_key=grant)
                    except StoppedReview as exc:
                        if green_trial:
                            log("S4_TRIAL_STOP",reason=str(exc),motion_authorized=False)
                            print(f"S4 | Stopped. No further movement. {exc}",flush=True)
                            return 2
                        reason = str(exc)
                        if budget is not None:
                            budget -= exc.used
                        if exc.state is not None:
                            state = exc.state
                            if not exc.used and collab and location=="station Home" and clearance_card:
                                check=_remote_check(clearance_card,clearance_prior,state)
                                if check:
                                    require_stopped()
                                    state.demo_pause=check
                                    state.selected=state.manual_site=None
                                    reason="Remote stack review | S4 | RESUME cancelled. Do not move cubes."
                                    log("REMOTE_STACK_REVIEW",reason=reason,holds=state.holds,
                                        motion_authorized=False)
                                    shared.update("AWAITING_REVIEW",inventory=state.inventory,
                                                  holds=state.holds,reason=reason)
        except (KeyboardInterrupt, Exception) as exc:
            if shared and isinstance(exc,KeyboardInterrupt) and not shared.board.snapshot()["complete"]:
                shared.update("CANCELLED",reason="Operator cancelled review")
            log("CANCELLED")
            raise
