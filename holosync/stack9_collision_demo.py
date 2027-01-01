"""Stopped, read-only explanation of interference after rearranging the blues.

The preview can examine a pick eliminated by the early spacing screen. Never
return that transfer, a positive clearance decision or a motion grant.
"""
import math

import numpy as np

from .rizon_stack9_motion import build_transfer
from .stack9_collaboration import _columns_now, _measured_scatter, turn_question
from .stack9_column import ColumnRules
from .stack9_incremental import Inconclusive
from .stack9_nominal import bind_nominal_move
from .stack9_pick_plan import FingerClearance
from .stack9_twin import forecast_case, hold_detail, make_case
from .twin_archive import snapshot_cubes
from .twin_tool import Tool


def is_collision(card):
    return bool(card and card.get("kind") == "collision_demo")


def _trial(layout, rules, source, site, supports):
    """Same support projection and nominal placement as the surveyed planner."""
    anchor = next(s for s in layout["sites"] if s["id"] == site)
    top = np.array(supports[-1])
    surface = top - rules.normal * ((top - 1000*np.array(anchor["surface_center_xyz"])) @ rules.normal)
    return bind_nominal_move(layout, dict(
        site=site, color="blue", layer=3, object_id=source["object_id"],
        source_center_ots_m=(np.array(source["xyz_mm"])/1000).tolist(),
        support_centers_ots_m=(np.array(supports)/1000).tolist(),
        place_center_ots_m=((surface + 2.5*rules.side*rules.normal)/1000).tolist()))


def _preview(layout, motion, inventory, move, home_sample):
    base = motion[0]
    path = build_transfer(move, layout, *motion)
    cubes = snapshot_cubes(layout, base, move, dict(inventory,
                           last_exposure_s=inventory["observed_at_s"]), "collision_demo")
    for cube, track in zip(cubes, inventory["tracks"]):
        cube["visible"] = track.get("visible",True) and track.get("evidence") != "held_obstacle"
        if (not cube["visible"] and cube["layer"] == 1 and track.get("verified_red")
                and cube["id"] in inventory.get("covered_slots", ())
                and cube["site"] in inventory.get("covered_base_observations", {})):
            cube["confirmed_covered_base"] = True
    case = make_case(layout,base,move,path,1,cubes,home_sample=home_sample)
    return forecast_case(case,layout,include_preview=True)


def predict_intervention(layout, geometry, inventory, rows, motion, home_sample):
    columns, depths = _columns_now(layout,inventory)
    if depths != dict(S1=2,S2=2,S3=2,S4=3) or inventory.get("held_conflicts"):
        return None, None
    tracks = {t["object_id"]:t for t in inventory["tracks"]}
    fixed = {k for col in columns.values() for k in col}
    loose = [t for k,t in tracks.items() if k not in fixed and t["color"]=="blue"]
    if len(loose)!=3 or len(rows)!=7 or rows[-1]["observed_at_s"]!=inventory["observed_at_s"]:
        return None, None
    _measured_scatter(rows,[t["xyz_mm"] for t in loose],"blue",inventory["tolerance_mm"])
    rules = ColumnRules(layout)
    screen = FingerClearance(geometry,rules.side,rules.normal)
    tool = Tool()
    # Broad phase for displaying nearby cases only. Live planning still
    # checks the entire scene, including distant and remembered obstacles.
    reach = (tool.opening/2 + tool.thickness + tool.margin)*1000 + rules.side
    pairs = sorted((min(np.linalg.norm(np.cross(np.subtract(t["xyz_mm"],tracks[k]["xyz_mm"]),
                                                 rules.normal)) for k in col), site, i)
                   for site,col in columns.items() for i,t in enumerate(loose))
    fallback = (None,None)
    for distance, site, i in pairs:
        if distance > reach:
            break
        source = loose[i]
        point = list(source["xyz_mm"])
        card = dict(kind="collision_demo",collaboration="clear_blue",stage=2,site=site,
                    color="blue",layer=3,source_mm=point,xyz_mm=point,obstacle_mm=point,
                    loose_mm=[list(t["xyz_mm"]) for t in loose],target_mm=None,
                    before=depths,count=sum(depths.values()),distance_mm=float(distance),
                    entry_authorized=False,motion_authorized=False)
        if fallback[0] is None and distance + 1e-8 < screen.spacing_mm:
            fallback = (dict(card,status="spacing_only"),None)
        for goal in sorted((s for s,d in depths.items() if d==2),key=lambda s:s!=site):
            try:
                move = _trial(layout,rules,source,goal,[tracks[k]["xyz_mm"] for k in columns[goal]])
                result = _preview(layout,motion,inventory,move,home_sample)
            except ValueError:
                continue   # An unverified path cannot supply a contact point.
            hit = result.get("first") or {}
            clip = result.get("twin_preview") or {}
            if (result["status"] not in ("predicted_overlap","review_margin")
                    or not result["blocked"] or not result["arm"]["ik_valid"]
                    or hit.get("phase") not in ("down_to_source","grip","lift_loaded")
                    or hit.get("obstacle") not in columns[site] or hit.get("kind")!="cube"
                    or not clip.get("frames") or clip.get("hit_kind")!="contact_estimate"):
                continue
            candidate = (dict(card,status=result["status"]),hold_detail(move,"collision_demo",result,1))
            if result["status"]=="predicted_overlap":
                return candidate
            if fallback[1] is None:
                fallback = candidate
            break
    return fallback


def verify_remote_holds(card,layout,base,row,rows,report,cutoff):
    """An extra red may be retired only after a separate, named clearance check.

    The original frame still fails. No candidate for the current motion or
    nearby observation may be excluded by the operator's report alone.
    """
    if not (is_collision(card) and card.get("check_bases") and report and row["held_conflicts"]
            and row.get("collaboration_review",{}).get("report")==report
            and report.get("question",{}).get("collaboration_turn")==turn_question(card)
            and report["question"].get("session_id") and report["question"].get("revision")
            and report.get("reporters") and report["evidence"]>=report["threshold"]
            and report["motion_authorized"] is False and report["entry_authorized"] is False
            and report["done_at_s"]==cutoff and len(rows)==7
            and cutoff<rows[0]["observed_at_s"] and rows[-1]["observed_at_s"]==row["observed_at_s"]):
        return []
    measured=row.get("covered_base_observations",{})
    stamps=[r["observed_at_s"] for r in rows]
    if (set(measured)!={"S1","S2","S3","S4"} or any(a>=b for a,b in zip(stamps,stamps[1:]))
            or any([s["observed_at_s"] for s in points]!=stamps for points in measured.values())
            or any(sum(t["color"]=="red" for t in r["tracks"])!=4 for r in rows)):
        return []
    from .stack9_observation_scope import ObservationScope
    scope=ObservationScope(layout)
    if (not scope.active or scope.envelope.base!=base
            or any(r.get("obstacle_conflicts") for r in rows)):
        return []
    other=scope.classify(row["held_conflicts"])
    pending,proofs=[],[]
    for i,item in enumerate(row["held_conflicts"]):
        proof=None
        if (item["region"]=="unbound" and item["color"]=="red" and item["observed_at_s"]<stamps[0]
                and i in other and not other[i]["blocked"]
                and not any(math.dist(item["xyz_mm"],t["xyz_mm"])<=2*row["tolerance_mm"]
                            for r in rows for t in [*r["tracks"],*r.get("non_task_observations",())])):
            proof=other[i]["separation"]
        if proof:
            proofs.append(dict(observation=item,geometry=proof))
        else:
            pending.append(item)
    row["held_conflicts"]=pending
    return proofs


def after_clearance_veto(card,prior,state,layout,base,issue):
    """Offer one new stopped check after a remote positive cancels RESUME.

    The accepted relocation stays in the obstacle map. Do not reuse the
    discarded request or count a second clearance as another physical move.
    """
    if (not is_collision(card) or "cleared_mm" in card or not prior or not state.holds
            or state.pending or state.conflict or state.demo_pause or state.assistance
            or not issue.startswith("ELEVATED OBSERVATION | red | unbound | ")):
        return None
    from .stack9_remote_evidence import remote_cube_proof
    high=max((h for h in state.holds if h["region"]=="unbound"),
             key=lambda h: np.dot(h["xyz_mm"],layout["table_normal_xyz"]),default=None)
    if not high or high["color"]!="red" or not remote_cube_proof(layout,base,high["xyz_mm"]):
        return None
    before=[t for t in prior["tracks"] if t["color"]=="blue" and t["xyz_mm"]==card["source_mm"]]
    if len(before)!=1:
        return None
    after=[t["xyz_mm"] for t in state.inventory["tracks"] if t["color"]=="blue"
           and t["object_id"]==before[0]["object_id"]]
    if len(after)!=1 or math.dist(after[0],card["source_mm"])<=state.inventory["tolerance_mm"]:
        return None
    return dict(card,cleared_mm=list(after[0]),retry_after_done=True,
                check_bases=True,review_sites=sorted(card["before"]))


def accept_intervention(card,layout,geometry,previous,row,change,rows,cutoff,now):
    """Only a measured relocation of the named loose blue can close this card."""
    before, depths = _columns_now(layout,previous)
    after, current = _columns_now(layout,row)
    events = change.events if change else []
    if row["held_conflicts"]:
        item=row["held_conflicts"][0]
        raise Inconclusive(f"Still checking an extra {item['color']} observation at OTS mm "
                           f"{np.round(item['xyz_mm'],1).tolist()}. Keep stacks unchanged")
    if (not is_collision(card) or card["before"]!=depths or depths!=current or before!=after
            or len(rows)!=7 or not cutoff<rows[0]["observed_at_s"]<=rows[-1]["observed_at_s"]<=now
            or row["observed_at_s"]!=rows[-1]["observed_at_s"]):
        raise Inconclusive("Need one moved loose blue and unchanged stacks after DONE")
    old = card["source_mm"]
    tol = row["tolerance_mm"]
    if "cleared_mm" in card:
        fixed={slot for col in after.values() for slot in col}
        matches=[t for t in row["tracks"] if t["color"]=="blue" and t["object_id"] not in fixed
                 and math.dist(t["xyz_mm"],card["cleared_mm"])<=tol]
        if (events or row["relocations"] or not card.get("check_bases") or len(matches)!=1
                or not row.get("collaboration_review") or not card.get("retry_after_done")):
            raise Inconclusive("Clearance changed after veto. Do not move cubes")
        slot=matches[0]["object_id"]
        point=np.array(matches[0]["xyz_mm"])
    else:
        if len(row["relocations"])!=1 or len(events)!=1:
            raise Inconclusive("Need one moved loose blue and unchanged stacks after DONE")
        event=events[0]
        if (event["kind"]!="source_moved" or event["color"]!="blue"
                or event["destination_site"] is not None or math.dist(event["before_mm"],old)>tol):
            raise Inconclusive("Only move the marked loose blue. Keep the stack intact")
        slot=event["slot"]
        point=np.array(event["after_mm"])
    if any(math.dist(t["xyz_mm"],old)<=tol for frame in rows for t in frame["tracks"]):
        raise Inconclusive("Only move the marked loose blue. Keep the stack intact")
    rules = ColumnRules(layout)
    screen = FingerClearance(geometry,rules.side,rules.normal)
    if any(screen.blocks(point,np.array(t["xyz_mm"])) for t in row["tracks"]
           if t["object_id"]!=slot):
        raise Inconclusive("New blue location lacks finger clearance")
    if layout.get("layout_kind")=="surveyed_panels":
        from .stack9_station_profile import footprint_info, survey_for
        if footprint_info(layout,survey_for(layout),point*.001)["issue"]:
            raise Inconclusive("Blue must be on the usable work surface")
    points=[t["xyz_mm"] for t in row["tracks"] if t["color"]=="blue"]
    scatter=_measured_scatter(rows,points,"blue",tol)
    return dict(site=card["site"],source_mm=old,after_mm=point.tolist(),
                scatter_p95_mm=scatter,done_s=cutoff,observed_at_s=row["observed_at_s"])
