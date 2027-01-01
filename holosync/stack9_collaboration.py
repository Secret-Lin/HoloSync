"""Three state-triggered operator turns at verified Home boundaries. No robot IO."""
from copy import deepcopy
import json
import math
from pathlib import Path
import time

import numpy as np

from .stack9_column import ColumnRules
from .stack9_disturbance import _columns
from .stack9_incremental import Inconclusive
from .station_init import write_json


def is_collaboration(card):
    return bool(card and card.get("kind") == "collaboration_demo")


def turn_question(card):
    """Bind DONE to exactly what was on the stopped operator's display."""
    if card and card.get("kind")=="collision_demo":
        check=bool(card.get("check_bases"))
        sites=sorted(card["before"])
        if check and (not card.get("retry_after_done") or card.get("review_sites")!=sites):
            raise ValueError("Missing clearance inventory question")
        return dict(scope="collaboration_turn",stage=2,action="clear_blue",site=card["site"],
                    source_mm=deepcopy(card["source_mm"]),before=deepcopy(card["before"]),
                    status=card["status"],retry_after_done=bool(card.get("retry_after_done")),
                    items=[dict(site=s) for s in (sites if check else [card["site"]])],check_bases=check,
                    **({"check_no_extra_red":True} if check else {}),
                    **({"cleared_mm":deepcopy(card["cleared_mm"])} if "cleared_mm" in card else {}),
                    motion_authorized=False,entry_authorized=False)
    if not is_collaboration(card):
        return None
    sites = sorted(card["before"])
    check = bool(card.get("retry_after_done"))
    if check and card.get("review_sites") != sites:
        raise ValueError("Missing named base review")
    return dict(scope="collaboration_turn", stage=card["stage"],
                **({"external_obstacle":deepcopy(card["external_obstacle"])}
                   if card.get("external_obstacle") else {}),
                action=card["collaboration"], site=card["site"],
                source_mm=deepcopy(card["source_mm"]), target_mm=deepcopy(card["target_mm"]),
                loose_mm=deepcopy(card["loose_mm"]), before=deepcopy(card["before"]),
                items=[dict(site=s) for s in (sites if check else [card["site"]] if card["site"] else [])],
                check_bases=check, motion_authorized=False, entry_authorized=False)


def reviewed_inventory(card, layout, inventory, report, cutoff):
    """A scoped answer may explain a *covered* base, never a source or an obstacle."""
    from .stack9_shared import require_named_report, ColorSortError
    question = turn_question(card)
    try:
        require_named_report(question,report,cutoff)
    except ColorSortError as exc:
        raise Inconclusive("No matching operator answer for this collaboration step") from exc
    if not question["check_bases"]:
        return inventory
    columns, levels = _columns_now(layout, inventory)
    if levels != card["before"] or set(levels)!={"S1","S2","S3","S4"}:
        raise Inconclusive("The displayed stack progress has changed")
    tracks = {t["object_id"]:t for t in inventory["tracks"]}
    bases = {}
    for site, col in columns.items():
        t = tracks[col[0]]
        verified = t.get("verified_red")
        if (t["color"]!="red" or not verified or verified["xyz_mm"]!=t["xyz_mm"]
                or not verified["observed_at_s"]<cutoff):
            raise Inconclusive(f"{site} needs its original measured red base")
        bases[site] = dict(slot=col[0], **deepcopy(verified))
    from .stack9_completion import stack_binding
    receipt=dict(bases=bases,report=deepcopy(report))
    stacks={}
    for site,depth in levels.items():
        if depth!=3 or (card["collaboration"]=="remove_blue" and card["site"]==site):
            continue
        anchor=stack_binding(layout,inventory,site)
        if anchor:
            stacks[site]=anchor
    if stacks:
        receipt["stacks"]=stacks
    result = dict(inventory,collaboration_review=receipt)
    # A later, separately named all-base CHECK supersedes the narrower
    # receipt. Never let two different reports own the same raw observation.
    result.pop("base_reviews",None)
    return result


def _columns_now(layout, inventory):
    columns = _columns(layout, inventory, ColumnRules(layout))
    return columns, {s:len(indices) for s,indices in columns.items()}


def pending_green_check(demo, layout, inventory, rows, *, restoring=False):
    """Keep the last loose green slot until its separate, named DONE.

    Seeing a green already on its destination calls for CHECK, never a
    second MOVE. This decision cannot claim a placement or clear a hold.
    """
    if not demo or demo.turns or len(demo.releases) != 7:
        if restoring:
            raise Inconclusive("Missing progress for the last green review")
        return None
    card = demo.card(layout, inventory)
    if not card or card["collaboration"] != "place_green":
        if restoring:
            raise Inconclusive("No unique remaining green and destination")
        return None
    rules = ColumnRules(layout)
    source, target = card["source_mm"], card["target_mm"]
    # A live placement can reach its destination before the controller has
    # finished handing over. Do not silently consume that change in reconcile.
    if not restoring and not any(
            t["color"] == "green" and rules.within(np.subtract(t["xyz_mm"],target))
            for row in rows for t in row["tracks"]):
        return None
    if math.dist(source,target) <= 2*min(rules.height,rules.planar):
        raise Inconclusive("Cannot separate last green source from destination")
    return dict(card, retry_after_done=True, review_sites=sorted(card["before"]))


def last_blue_card(layout, inventory):
    """Name all four columns and the sole remaining source, never infer a transfer."""
    if not inventory or len(inventory.get("tracks",()))!=12:
        return None
    columns,levels=_columns_now(layout,inventory)
    if set(levels)!={"S1","S2","S3","S4"} or sorted(levels.values())!=[2,3,3,3]:
        return None
    site, = [s for s,n in levels.items() if n==2]
    occupied={slot for col in columns.values() for slot in col}
    tracks={t["object_id"]:t for t in inventory["tracks"]}
    loose=set(tracks)-occupied
    if len(tracks)!=12 or len(loose)!=1:
        return None
    source=tracks[loose.pop()]
    if source["color"]!="blue":
        return None
    point=source["xyz_mm"]
    from .stack9_station_profile import footprint_info, survey_for
    survey=survey_for(layout)
    issue=footprint_info(layout,survey,np.asarray(point)*.001)["issue"]
    top=tracks[columns[site][1]]["xyz_mm"]
    target=(top+np.asarray(layout["table_normal_xyz"])*layout["cube_side_m"]*1000).tolist()
    return deepcopy(dict(kind="collaboration_demo",collaboration="last_blue",stage=3,
                         site=site,layer=3,color="blue",source_mm=point,target_mm=target,
                         xyz_mm=point,loose_mm=[],count=11,before=levels,
                         retry_after_done=True,check_bases=True,review_sites=sorted(levels),pick_issue=issue,
                         motion_authorized=False,entry_authorized=False))


def _measured_scatter(rows, points, color, tolerance):
    """Same-location consistency within this window, not absolute ground truth."""
    distances = []
    for p in points:
        samples = []
        for row in rows:
            hits = [t for t in row["tracks"] if t["color"]==color and
                    math.dist(t["xyz_mm"],p)<=tolerance and t.get("visible") is not False
                    and t.get("evidence")!="held_obstacle"]
            if len(hits)!=1:
                raise Inconclusive("Need a unique live measurement in all seven exposures")
            samples.append(hits[0]["xyz_mm"])
        distances.extend(np.linalg.norm(np.subtract(samples,np.median(samples,axis=0)),axis=1))
    return float(np.percentile(distances,95))


def confirm_last_blue(card, layout, previous, row, change, exposures, cutoff, now, report):
    """Ordinary stopped review. Confirm a map, never a fourth operator turn."""
    from .stack9_station_profile import footprint_info, survey_for
    expected=last_blue_card(layout,previous)
    if (not expected or any(card.get(k)!=v for k,v in expected.items())
            or len(exposures)!=7 or not cutoff<exposures[0]["observed_at_s"]
            or not exposures[-1]["observed_at_s"]==row["observed_at_s"]<=now
            or exposures[0]["observed_at_s"]!=row["first_exposure_s"]):
        raise Inconclusive("Last blue review does not match this stopped scene")
    reviewed=reviewed_inventory(card,layout,previous,report,cutoff)
    receipt=reviewed["collaboration_review"]
    site=card["site"]
    finished=set(card["before"])-{site}
    if (row.get("collaboration_review")!=receipt or set(receipt.get("stacks",{}))!=finished
            or set(row.get("covered_middle_observations",{}))!=finished
            or set(row.get("covered_base_observations",{}))!=set(card["before"])):
        raise Inconclusive("Need three verified top blues and the remaining red-green support")
    columns,depths=_columns_now(layout,row)
    if depths!=card["before"] or columns!=_columns_now(layout,previous)[0]:
        raise Inconclusive("Stack membership changed since the last blue question")
    by_id={t["object_id"]:t for t in row["tracks"]}
    used={slot for col in columns.values() for slot in col}
    source, = [t for slot,t in by_id.items() if slot not in used]
    events=change.events if change else []
    if (source["color"]!="blue" or len(events)!=len(row["relocations"]) or len(events)>1
            or any(e["kind"]!="source_moved" or e["slot"]!=source["object_id"]
                   or e["color"]!="blue" or e["before_mm"]!=card["source_mm"]
                   or e["after_mm"]!=source["xyz_mm"] or e.get("destination_site") for e in events)):
        raise Inconclusive("Only the single loose blue may change its table position")
    tol=row["tolerance_mm"]
    point=source["xyz_mm"]
    _measured_scatter(exposures,[by_id[columns[site][1]]["xyz_mm"]],"green",tol)
    scatter=_measured_scatter(exposures,[point],"blue",tol)
    survey=survey_for(layout)
    # A marginal point can drift over a panel edge for one frame. Test
    # the original footprint against every fresh position in the window.
    for exposure in exposures:
        p, = [t["xyz_mm"] for t in exposure["tracks"]
              if t["color"]=="blue" and math.dist(t["xyz_mm"],point)<=tol]
        issue=footprint_info(layout,survey,np.asarray(p)*.001)["issue"]
        if issue:
            raise Inconclusive(f"Last loose blue | {issue} | OTS mm {np.round(p,1).tolist()}")
    if expected["pick_issue"] and not events:
        raise Inconclusive("A fresh relocation of the loose blue away from the blocked area is required")
    if row["held_conflicts"]:
        h=row["held_conflicts"][0]
        raise Inconclusive(f"Unresolved {h['color']} observation at OTS mm {np.round(h['xyz_mm'],1).tolist()}")
    return dict(site=site,operator_report=report,after=depths,source_mm=point,
                first_exposure_s=row["first_exposure_s"],observed_at_s=row["observed_at_s"],
                done_s=cutoff,scatter_p95_mm=scatter,events=events)


class CollaborationDemo:
    """The shared map decides what is actually left to do. Cards do not issue moves."""
    def __init__(self, folder):
        self.root=Path(folder)
        self.turns=[]
        self.releases=[]
        self.recovery=None
        self.pending_replan=None

    def event(self, name, **fields):
        record=dict(event=name,monotonic_s=time.monotonic(),motion_authorized=False,
                    entry_authorized=False,**fields)
        with (self.root/"collaboration.jsonl").open("a",encoding="utf8") as stream:
            print(json.dumps(record,ensure_ascii=False,allow_nan=False),file=stream)
        return record

    def card(self, layout, inventory):
        if not inventory or len(self.turns)>=3:
            return None
        columns,levels=_columns_now(layout,inventory)
        tracks={t["object_id"]:t for t in inventory["tracks"]}
        stage=len(self.turns)+1
        if sorted(levels.values()) != ([1,2,2,2],[2,2,2,3],[2,2,3,3])[stage-1]:
            return None
        if stage>=2 and levels["S4"]!=3:
            return None
        occupied={slot for col in columns.values() for slot in col}
        color="green" if stage==1 else "blue"
        loose=[t["xyz_mm"] for k,t in tracks.items() if k not in occupied and t["color"]==color]
        if len(loose)!=(1,3,2)[stage-1]:
            raise Inconclusive("Account for the loose cubes before the demo")
        if stage==1:
            site,= [s for s,n in levels.items() if n==1]
            source=loose[0]
            support=tracks[columns[site][0]]["xyz_mm"]
            target=(support+np.asarray(layout["table_normal_xyz"])*layout["cube_side_m"]*1000).tolist()
        elif stage==2:
            site=source=target=None
        else:
            site="S4"
            source=tracks[columns[site][2]]["xyz_mm"]
            target=None
        return deepcopy(dict(kind="collaboration_demo",stage=stage,
                    collaboration=("place_green","move_blues","remove_blue")[stage-1],
                    site=site,layer=2 if stage==1 else 3,color=color,
                    source_mm=source,target_mm=target,loose_mm=loose if stage==2 else [],
                    xyz_mm=source if source is not None else loose[0],
                    count=sum(levels.values()),before=levels,entry_authorized=False,
                    motion_authorized=False))

    def accept(self, card, layout, previous, row, change, exposures, cutoff, now, *, report=None):
        """Consume a named turn only with fresh, corroborated evidence after DONE."""
        if card.get("collaboration")=="last_blue":
            if len(self.turns)!=3:
                raise Inconclusive("Missing operator history for the last blue")
            verified=confirm_last_blue(card,layout,previous,row,change,exposures,cutoff,now,report)
            return self.event("last_blue_confirmed",**verified)
        expected=self.card(layout,previous)
        if (not expected or any(card.get(k)!=v for k,v in expected.items())
                or row["held_conflicts"] or len(exposures)!=7
                or not cutoff<exposures[0]["observed_at_s"]<=exposures[-1]["observed_at_s"]<=now):
            raise Inconclusive("Demo evidence changed or an obstacle is unresolved")
        what=card["collaboration"]
        if report is not None:
            reviewed = reviewed_inventory(card,layout,previous,report,cutoff)
            if card.get("retry_after_done") and row.get("collaboration_review") != reviewed["collaboration_review"]:
                raise Inconclusive("Review does not belong to this window")
        elif card.get("review_sites"):
            raise Inconclusive("No shared confirmation of these bases")
        _,actual=_columns_now(layout,row)
        target=card["before"].copy()
        moves=row["relocations"]
        events=change.events if change else []
        tol=row["tolerance_mm"]
        if what=="place_green":
            target[card["site"]]=2
            if (actual!=target or len(moves)!=1 or moves[0]["color"]!="green"
                    or math.dist(moves[0]["before_mm"],card["source_mm"])>tol):
                raise Inconclusive("Check the last green above the indicated red and clear its old position")
            new=[moves[0]["after_mm"]]
            if any(any(math.dist(t["xyz_mm"],card["source_mm"])<=tol
                       for t in e["tracks"]) for e in exposures):
                raise Inconclusive("Original green position remains occupied")
            # Use a historical base only after the separate CHECK, with
            # all seven current green positions corroborating that base.
            reviewed_base = (row.get("collaboration_review",{}).get("bases",{}).get(card["site"])
                             if report and card.get("retry_after_done") else None)
            rules=ColumnRules(layout)
            anchor=next(np.asarray(s["surface_center_xyz"])*1000 for s in layout["sites"] if s["id"]==card["site"])
            if reviewed_base:
                from .stack9_covered_base import witnessed_pair
                if not witnessed_pair(rules,card["site"],anchor,reviewed_base["xyz_mm"],
                                      new[0],exposures,tol,need_red=False):
                    raise Inconclusive("Check the named red base and measured green together")
            for exposure in exposures:
                pair=[]
                for level,color in enumerate(("red","green")):
                    if (level==0 and reviewed_base and reviewed_base["slot"] in row["covered_slots"]
                            and card["site"] in row.get("covered_base_observations",{})):
                        pair.append(reviewed_base["xyz_mm"])
                        continue
                    hits=[t for t in exposure["tracks"] if rules.candidate(
                        np.subtract(t["xyz_mm"],anchor),level,card["site"])]
                    if (len(hits)!=1 or hits[0]["color"]!=color or hits[0].get("visible") is False
                            or hits[0].get("evidence")=="held_obstacle"):
                        raise Inconclusive("Show the red and green pair together for the placement review")
                    pair.append(hits[0]["xyz_mm"])
                if not rules.chain(pair) or math.dist(pair[1],new[0])>tol:
                    raise Inconclusive("Green not aligned with the measured red")
        elif what=="move_blues":
            if (actual!=target or len(events)!=1 or events[0]["kind"]!="source_set_moved"
                    or events[0]["count"]!=3 or events[0]["color"]!="blue" or len(moves)!=3):
                raise Inconclusive("Need all three loose blues at new positions and unchanged S4")
            new=events[0]["after_set_mm"]
        else:
            target["S4"]=2
            if (actual!=target or len(moves)!=1 or len(events)!=1 or events[0]["kind"]!="stack_disturbed"
                    or events[0]["site"]!="S4" or events[0]["color"]!="blue"
                    or events[0]["from_depth"]!=3 or events[0]["to_depth"]!=2
                    or events[0]["destination_site"] is not None):
                raise Inconclusive("Check S4 red and green, and the removed blue on the table")
            # The exposed green is now the next physical support. It always
            # needs real measurements even when a separate tower was reviewed.
            slots,_=_columns_now(layout,row)
            green=next(t for t in row["tracks"] if t["object_id"]==slots["S4"][1])
            _measured_scatter(exposures,[green["xyz_mm"]],"green",tol)
            if any(math.dist(t["xyz_mm"],card["source_mm"])<=tol
                   for r in exposures for t in r["tracks"]):
                raise Inconclusive("The old S4 top is still occupied")
            new=[events[0]["after_mm"]]
        p95=_measured_scatter(exposures,new,card["color"],tol)
        stamp=exposures[-1]["observed_at_s"]
        record=self.event("turn_observed",turn=what,site=card["site"],stage=card["stage"],
                       operator_report=report, covered_bases=sorted(row.get("covered_base_observations",{})),
                       before=card["before"],after=actual,done_s=cutoff,observed_at_s=stamp,
                       first_exposure_s=exposures[0]["observed_at_s"],positions_mm=new,
                       done_to_evidence_ms=1000*(now-cutoff),last_exposure_age_ms=1000*(now-stamp),
                       scatter_p95_mm=p95,events=events)
        self.turns.append(record)
        self.pending_replan=record
        return record

    def replanned(self, move):
        if self.pending_replan:
            rec=self.pending_replan
            self.event("plan_ready",turn=rec["turn"],site=move["site"],color=move["color"],
                       source_mm=(np.array(move["source_center_ots_m"])*1000).tolist(),
                       replan_ms=1000*(time.monotonic()-rec["monotonic_s"]))
            self.pending_replan=None

    def placed(self,move,stamp,source):
        rec=self.event("placement_verified",site=move["site"],color=move["color"],
                       observed_at_s=stamp,source=source)
        self.releases.append(rec)
        if (len(self.turns)==3 and self.recovery is None and move["site"]=="S4" and move["color"]=="blue"):
            self.recovery=self.event("s4_rebuilt",elapsed_s=rec["monotonic_s"]-self.turns[2]["monotonic_s"])

    def finish(self,complete):
        result=dict(task_complete=complete,demonstrated=bool(complete and self.recovery and len(self.turns)==3),
                    operator_turns=self.turns,verified_placements=self.releases,recovery=self.recovery,
                    motion_authorized=False,entry_authorized=False,
                    notes="Scatter is within-window repeatability, not ground-truth error. Recovery time includes authorization.")
        write_json(self.root/"collaboration-result.json",result,replace=True)
        return result
