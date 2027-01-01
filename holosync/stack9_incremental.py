"""Update a *previously initialized* Stack9 obstacle map. No robot I/O.

Slots stand for occupied locations, not physical identities. A held slot can
block a path. Only the raw camera window can qualify a pick or a support.
"""
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass, field
import math

import numpy as np

from .rgb_stack9 import COLORS, cube_count, site_count
from .stack9_column import ColumnRules
from .stack9_completion import valid_receipts, reviewed_columns, remote_obstacle_columns, stack_binding
from .stack9_human_review import review_conflict
from .stack9_scene import match_observed_positions


class Inconclusive(ValueError):
    """Keep the stopped session closed. Another observation may resolve this."""


@dataclass
class ReviewState:
    inventory: dict
    pending: dict | None = None
    holds: list = field(default_factory=list)
    assistance: dict | None = None
    home_joint_sample: dict | None = None
    selected: dict | None = None
    conflict: dict | None = None
    support_question: dict | None = None
    retry_ready: bool = False
    manual_site: str | None = None
    completion_question: dict | None = None
    release_question: dict | None = None
    demo_pause: dict | None = None
    external_veto: dict | None = None
    pending_turn: bool = False


def retain_conflict(holds, item, tolerance):
    """Deduplicate repeated observations without conflating nearby blockers."""
    for i,old in enumerate(holds):
        if (old["color"] == item["color"] and old["region"] == item["region"]
                and old.get("site") == item.get("site")
                and math.dist(old["xyz_mm"],item["xyz_mm"]) <= tolerance):
            if item["observed_at_s"] >= old["observed_at_s"]:
                holds[i] = item
            return
    holds.append(item)


def remember_unbound(state, rows, tolerance):
    """Keep unexpected positives even when a subsequent frame loses the obstacle."""
    for row in rows:
        if match_observed_positions(state.inventory,row,tolerance) is not None:
            continue
        used = set()
        for t in row["tracks"]:
            slots = [i for i,a in enumerate(state.inventory["tracks"]) if t["color"] == a["color"]
                     and math.dist(t["xyz_mm"],a["xyz_mm"]) <= tolerance]
            if len(slots) == 1 and slots[0] not in used:
                used.add(slots[0])
                continue
            retain_conflict(state.holds,dict(region="unbound", color=t["color"], xyz_mm=t["xyz_mm"],
                observed_at_s=row["observed_at_s"]),tolerance)


def record_placed(inventory, move, measured, stamp, tolerance):
    """Move exactly one accounted source after a successful *local* placement check."""
    source = [1000*x for x in move["source_center_ots_m"]]
    found = [t for t in inventory["tracks"] if t["color"] == move["color"]
             and math.dist(t["xyz_mm"], source) <= tolerance]
    if len(found) != 1 or measured["color"] != move["color"]:
        raise Inconclusive("Placed source no longer has one accounted location")
    found[0].update(xyz_mm=list(measured["xyz_mm"]), measured_at_s=stamp,
                    measured_handle=measured["object_id"], visible=True, evidence="placement")
    # The old two-layer question cannot describe a just-modified stack.
    inventory.get("base_reviews",{}).pop(move["site"],None)
    for site,receipt in list(inventory.get("completed_stacks",{}).items()):
        if site==move["site"] or found[0]["object_id"] in receipt["slot_ids"].values():
            del inventory["completed_stacks"][site]
    if move["color"] == "red" and move["layer"] == 1:
        # Called only after the existing seven-exposure placement check.
        found[0]["verified_red"] = dict(xyz_mm=list(measured["xyz_mm"]), observed_at_s=stamp)


def _supported_slots(layout, tracks, seen, window):
    """A previously stacked, now hidden lower layer has a live layer above it.

    This identifies which *other* same-colour slot was displaced. It does
    not establish a new support or substitute for a measured top layer.
    """
    rules = ColumnRules(layout)
    anchored = set()
    for site in layout["sites"]:
        surface = np.asarray(site["surface_center_xyz"])*1000
        column = []
        for level, color in enumerate(COLORS):
            matches = [i for i,t in enumerate(tracks)
                       if rules.candidate(np.asarray(t["xyz_mm"])-surface,level,site["id"])]
            if len(matches) != 1 or tracks[matches[0]]["color"] != color:
                break
            i, = matches
            if not rules.chain([tracks[j]["xyz_mm"] for j in column+[i]]):
                break
            if len(seen.get(i, ())) == window:
                anchored.update(column)
            column.append(i)
    return anchored


def _covered_layers(layout, previous, rows, *, transfer_site=None, stopped_mapping=False):
    """Recognise an already reviewed base under seven aligned upper observations.

    Separate task identity from current obstacle geometry. Never change the
    live scene, local pick checks, object handles, or the original samples.
    """
    receipt = previous.get("collaboration_review")
    towers=reviewed_columns(layout,previous,rows)
    if not receipt and not towers and not previous.get("base_reviews"):
        return rows, {}, {}
    rules = ColumnRules(layout)
    known = {t["object_id"]:t for t in previous["tracks"]}
    sites = {s["id"]:1000*np.asarray(s["surface_center_xyz"]) for s in layout["sites"]}
    anchors = {}
    if previous.get("base_reviews"):
        from .stack9_covered_base import reviewed_anchors
        anchors.update(reviewed_anchors(layout, previous, rows, rules))
    for site,base in (receipt or {}).get("bases",{}).items():
        p = np.asarray(base["xyz_mm"])
        t = known.get(base["slot"])
        if (not t or t["color"]!="red" or t["xyz_mm"]!=base["xyz_mm"]
                or not rules.candidate(p-sites[site],0,site)):
            continue
        def corroborated(r):
            upper = [v for v in r["tracks"] if rules.candidate(
                np.subtract(v["xyz_mm"],sites[site]),1,site)]
            return (len(upper)==1 and upper[0]["color"]=="green"
                    and upper[0].get("visible") is not False and upper[0].get("evidence")!="held_obstacle"
                    and rules.aligned(p,upper[0]["xyz_mm"]))
        if all(corroborated(r) for r in rows):
            anchors[site] = p
    if receipt:
        towers.update(remote_obstacle_columns(layout,previous,rows,towers.keys() | anchors.keys(),
                                              transfer_site=transfer_site,stopped_mapping=stopped_mapping))
    if not anchors and not towers:
        return rows, {}, {}
    observations = {s:[] for s in anchors}
    middles={}
    protected={}
    for site,proof in towers.items():
        observations[site]=proof["red"]
        middles[site]=proof["green"]
        anchors.pop(site,None)
        for color in ("red","green"):
            for p in proof[color]:
                key=(p["observed_at_s"],p["object_id"])
                if key in protected:
                    raise Inconclusive("Same observation claimed by multiple reviewed columns")
                protected[key]=site
    logical = []
    for r in rows:
        remaining, ids, seen = [], set(), set()
        for t in r["tracks"]:
            if t["object_id"] in ids:
                raise Inconclusive("Duplicate camera observation")
            ids.add(t["object_id"])
            if (r["observed_at_s"],t["object_id"]) in protected:
                continue
            matches = [s for s,p in anchors.items() if t["color"]=="red"
                       and math.dist(p,t["xyz_mm"]) <= rules.side/2
                       and abs(np.subtract(t["xyz_mm"],p) @ rules.normal) <= rules.height]
            if not matches:
                remaining.append(t)
                continue
            if (len(matches)!=1 or matches[0] in seen or t.get("visible") is False
                    or t.get("evidence")=="held_obstacle"):
                raise Inconclusive("Duplicate or invalid red observation under reviewed stack")
            site, = matches
            seen.add(site)
            observations[site].append(dict(observed_at_s=r["observed_at_s"],
                                           object_id=t["object_id"],xyz_mm=list(t["xyz_mm"])))
        logical.append(dict(r,tracks=remaining))
    return logical, observations, middles


def _covered_bases(layout,previous,rows):
    return _covered_layers(layout,previous,rows)[:2]


def has_named_review(inventory):
    return any(inventory.get(key) for key in ("collaboration_review","completed_stacks","human_reviews","base_reviews"))


def collaboration_roles(layout, geometry, inventory, move, rows, *, placed):
    """Two views of one window. No synthetic measurement is ever introduced.

    A named base can explain only its own buried red. Every raw point must
    still clear the source, other columns and the independent twin sweeps.
    """
    from .stack9_local import ConfirmedSupport
    from .stack9_scope import TransferScope
    from .stack9_nominal import validate_nominal_move
    review = inventory.get("collaboration_review",{})
    report = review.get("report")
    unchanged = rows, {}, {}, None
    if len(rows)!=7 or (review and (not report["question"]["collaboration_turn"]["check_bases"]
            or not report["done_at_s"] < rows[0]["observed_at_s"]
            or report["evidence"]<report["threshold"])):
        return unchanged
    try:
        logical, obstacles, middles = _covered_layers(layout,inventory,rows,
            transfer_site=move["site"] if move["color"]=="blue" and move["layer"]==3 else None)
    except Inconclusive:
        return unchanged
    if not obstacles:
        return unchanged
    scope = TransferScope(layout,geometry,move)
    rules = ColumnRules(layout)
    site = move["site"]
    support = None
    for name,samples in obstacles.items():
        if name in inventory.get("base_reviews",{}):
            base = inventory["base_reviews"][name]
            if (name==site or len(samples)!=7 or scope.region(base["xyz_mm"])
                    or any(scope.region(p["xyz_mm"]) for p in samples)):
                return unchanged
            continue
        if name in middles:
            # A reviewed full tower is never an active support or a pick.
            # Both remembered and measured obstacles must be outside the
            # tool corridor. The independent whole-arm check still sees all.
            tower=stack_binding(layout,inventory,name)
            if (name==site or not tower or any(scope.region(p) for p in tower["centers_mm"].values())
                    or any(scope.region(p["xyz_mm"]) for p in samples+middles[name])):
                return unchanged
            continue
        base = review["bases"][name]
        region = "place" if name==site else None
        if (scope.region(base["xyz_mm"])!=region or
                any(scope.region(p["xyz_mm"])!=region for p in samples)):
            return unchanged
        if name!=site:
            continue
        red,green = np.asarray(move["support_centers_ots_m"])*1000
        predicted = 1000*validate_nominal_move(layout,move)
        if (math.dist(red,base["xyz_mm"])>scope.tol or not rules.aligned(red,green)
                or any(not rules.bounded(p["xyz_mm"],predicted) for p in samples)
                or (len(samples)==7 and not any(rules.aligned(p["xyz_mm"],green) for p in samples))):
            return unchanged
        start,end = rows[0]["observed_at_s"], rows[-1]["observed_at_s"]
        proof = dict(scope="collaboration_turn",items=[dict(site=name,
                     historical_observed_at_s=base["observed_at_s"])],report=report,
                     motion_authorized=False,entry_authorized=False)
        support = ConfirmedSupport(name,start,end,tuple(red),tuple(green),end,operator_review=proof)
    return logical,obstacles,middles,support


def last_blue_window(layout,inventory,rows,move):
    """Classify an authorized last-blue window. WAIT never qualifies motion.

    Only bounded ambiguity under a measured top may wait for another
    independent window. Neither an old target nor a moved source can wait.
    """
    review=inventory.get("collaboration_review",{})
    turn=review.get("report",{}).get("question",{}).get("collaboration_turn",{})
    if turn.get("action")!="last_blue":
        return None
    site=turn["site"]
    built={s for s,n in turn["before"].items() if n==3}
    if (len(rows)!=7 or move.get("site")!=site or move.get("color")!="blue"
            or move.get("layer")!=3 or len(built)!=3 or set(review["stacks"])!=built):
        return "changed"
    _,reds,greens=_covered_layers(layout,inventory,rows)
    if set(reds)==built|{site} and set(greens)==built:
        return "review"
    # Do not interpret a rejected column as a different loose track.
    # Compare to the same fixed slots that the operator actually checked.
    rules=ColumnRules(layout)
    tol=inventory["tolerance_mm"]
    expected=[(c,p,c!="blue") for col in review["stacks"].values()
              for c,p in col["centers_mm"].items()]
    completed_slots=len(expected)
    red,green=np.asarray(move["support_centers_ots_m"])*1000
    source=np.asarray(move["source_center_ots_m"])*1000
    expected.extend([("red",red,True),("green",green,False),("blue",source,False)])
    # The half-side bound identifies a possible covered slot for *waiting*
    # only. An independent window must pass the original 3D, height,
    # visibility, evidence and collision tests to qualify for dispatch.
    for row in rows:
        if (row.get("obstacle_conflicts") or row.get("status") in
                ("frame_mismatch","no_fresh_scene","external_obstacle")
                or row.get("frame_id",layout["frame"])!=layout["frame"]
                or row.get("calibration_id",layout["calibration_id"])!=layout["calibration_id"]
                or len(row["tracks"])!=len(expected)
                or len({t["object_id"] for t in row["tracks"]})!=len(expected)):
            return "changed"
        seen=set()
        for t in row["tracks"]:
            p=t["xyz_mm"]
            hits=[i for i,(c,anchor,hidden) in enumerate(expected) if c==t["color"]
                  and math.dist(p,anchor)<=(rules.side/2 if hidden else tol)
                  and (abs(np.subtract(p,anchor)@rules.normal)<=rules.height
                       or (i<completed_slots and c=="red" and t.get("measurement_source")=="single_rgbd"
                           and len(t.get("sensors",()))==1
                           and np.subtract(p,anchor)@rules.normal<0))]
            if (len(hits)!=1 or hits[0] in seen or not t["object_id"]
                    or t.get("visible") is False or t.get("evidence")=="held_obstacle"):
                return "changed"
            seen.add(hits[0])
    return "wait"


def transient_base_window(layout,inventory,rows,move):
    """Allow waiting, never acceptance, for isolated single-view bottom jitter."""
    if not inventory.get("collaboration_review") or move["layer"]!=3 or move["color"]!="blue":
        return False
    try:
        logical, covered = _covered_bases(layout, inventory, rows)
    except Inconclusive:
        return False
    bases = inventory["collaboration_review"]["bases"]
    tol = inventory["tolerance_mm"]
    disputed = False
    for row in logical:
        kept = []
        for t in row["tracks"]:
            if t["color"]!="red":
                kept.append(t)
                continue
            hits = [s for s in covered if math.dist(t["xyz_mm"],bases[s]["xyz_mm"])<=2*tol]
            if (len(hits)!=1 or t.get("measurement_source")!="single_rgbd"
                    or len(covered[hits[0]])<4 or any(p["observed_at_s"]==row["observed_at_s"]
                                  for p in covered[hits[0]])):
                return False
            disputed = True
        if (match_observed_positions(inventory,dict(row,tracks=kept),tol) is None
                or sum(t["color"]=="blue" and math.dist(t["xyz_mm"],
                       np.asarray(move["source_center_ots_m"])*1000)<=tol for t in kept)!=1):
            return False
    return disputed


class StoppedBaseReview:
    """Quarantine single-camera base jitter only while still at Home.

    A rejected sample never counts towards a fresh proof. The station loop
    owns the original RESUME deadline. This helper can wait or veto, never
    return a positive motion check.
    """
    def __init__(self,deadline):
        self.deadline=deadline
        self.fence=None
        self.held=[]
        self.remote=[]
        self.remote_after=None

    def inspect_transfer(self,layout,inventory,move,check,now):
        """A remote association failure can happen *after* local support passed.

        Retain it while still at Home. Only a disjoint, independently
        reconciled window can end the wait, and all remaining gates still run.
        """
        ev=check.get("evidence") or {}
        review=ev.get("transfer_review") or {}
        conflicts=review.get("conflicts",[])
        if not conflicts and not self.remote:
            return None
        stacks=inventory.get("collaboration_review",{}).get("stacks",{})
        rows=ev.get("window_observations",[])
        if (self.held or not stacks or move.get("color")!="blue" or move.get("layer")!=3
                or not check.get("valid") or len(rows)!=7
                or any(r.get("obstacle_conflicts") for r in rows)):
            return None
        stamps=[r["observed_at_s"] for r in rows]
        if (not all(a<b for a,b in zip(stamps,stamps[1:]))
                or not stamps[-1]<=now<=stamps[0]+ev["max_age_ms"]*.001):
            return None
        if conflicts or review.get("deferred_count"):
            rules=ColumnRules(layout)
            held=[]
            if any(h["region"]!="unaccounted_red" or h["color"]!="red" for h in conflicts):
                return None
            # Account for every unmatched point, including deferred ones.
            # Never wait away an unrelated object or an ambiguous handle.
            for row in ev.get("role_observations",rows):
                seen=set()
                for t in row["tracks"]:
                    if t["color"]!="red":
                        continue
                    matches=[name for name,binding in stacks.items()
                             if math.dist(t["xyz_mm"],binding["centers_mm"]["red"])<=rules.side/2]
                    if (len(matches)!=1 or matches[0]==move["site"] or matches[0] in seen
                            or t.get("visible") is False or t.get("evidence")=="held_obstacle"):
                        return None
                    seen.add(matches[0])
                    if math.dist(t["xyz_mm"],stacks[matches[0]]["centers_mm"]["red"])<=inventory["tolerance_mm"]:
                        continue
                    held.append(dict(observed_at_s=row["observed_at_s"],remote_site=matches[0],
                                     color="red",object_id=t["object_id"],region="unbound",
                                     xyz_mm=list(t["xyz_mm"])))
                other=[t for t in row["tracks"] if t["color"]!="red"]
                if match_observed_positions(inventory,dict(tracks=other),inventory["tolerance_mm"]) is None:
                    return None
            if not held or any(not any(h["observed_at_s"]==c["observed_at_s"] and
                    h["object_id"]==c["object_id"] and h["xyz_mm"]==c["xyz_mm"]
                    for h in held) for c in conflicts):
                return None
            for hit in held:
                retain_conflict(self.remote,hit,inventory["tolerance_mm"])
            self.remote_after=max(h["observed_at_s"] for h in self.remote)
        elif stamps[0]>self.remote_after:
            try:
                fresh=reconcile(layout,inventory,rows,after=self.remote_after,now=now,
                                max_age_s=ev["max_age_ms"]*.001)
            except Inconclusive:
                fresh=None
            if (fresh and now<self.deadline and not fresh["relocations"]
                    and all(conflict_resolved(h,fresh) for h in self.remote)):
                self.remote.clear()
                self.remote_after=None
                return None
        return self._remote_wait(check,now)

    def _remote_wait(self,check,now):
        names=", ".join(sorted({h["remote_site"] for h in self.remote}))
        return dict(check,valid=False,retry=now<self.deadline,
                    reason=f"CHECK ONLY | Verify {names} red under green and blue. Do not move cubes.",
                    base_recheck=dict(after_s=self.remote_after,until_s=self.deadline,
                                      held=deepcopy(self.remote),remote=True))

    def inspect(self,layout,inventory,move,check,now):
        if not inventory.get("collaboration_review") or move.get("layer")!=3:
            return None
        ev=check.get("evidence") or {}
        rows=ev.get("window_observations",[])
        def refuse(reason,wait=False):
            return dict(check,valid=False,retry=wait,reason=reason,
                        base_recheck=dict(after_s=self.fence,until_s=self.deadline,held=deepcopy(self.held)))
        if now>=self.deadline:
            if self.remote and not self.held:
                return self._remote_wait(check,now)
            return refuse("RESUME expired before base recheck")
        times=[r["observed_at_s"] for r in rows]
        fresh=(len(times)==7 and all(b>a for a,b in zip(times,times[1:]))
               and 0<=now-times[-1] and now-times[0]<=ev.get("max_age_ms",0)*.001)
        if not fresh or any(r.get("obstacle_conflicts") for r in rows):
            return refuse("Missing fresh base evidence") if self.held else None
        if not check["valid"]:
            if not (check.get("retry") and check["reason"].endswith(
                    "Current observations contradict the confirmed red base")
                    and transient_base_window(layout,inventory,rows,move)):
                return None
            logical,_=_covered_bases(layout,inventory,rows)
            for row in logical:
                for t in row["tracks"]:
                    if t["color"]=="red":
                        if len(t.get("sensors",()))!=1:
                            return refuse("Unconfirmed depth source")
                        retain_conflict(self.held,dict(region="unbound",color="red",xyz_mm=t["xyz_mm"],
                                        observed_at_s=row["observed_at_s"]),inventory["tolerance_mm"])
            self.fence=max(t["observed_at_s"] for t in self.held)
            return refuse("Waiting for seven fresh exposures after a single-camera base dispute",True)
        if not self.held:
            return None
        if times[0]<=self.fence:
            return refuse("Waiting for a non-overlapping base window",True)
        try:
            current=reconcile(layout,inventory,rows,after=self.fence,now=now,max_age_s=ev["max_age_ms"]*.001)
        except Inconclusive as exc:
            return refuse(str(exc))
        if current["relocations"] or not all(conflict_resolved(h,current) for h in self.held):
            return refuse("Unresolved base observations at departure")
        return None


def reconcile(layout, previous, rows, *, after, now, max_age_s, loose_set_color=None):
    """Merge seven independent exposures into the remembered positions.

    Visible old positions bind by colour and distance. New positions must
    persist across the entire window. Replace only a uniquely determined
    set of vacated locations; never choose among several missing cubes by ID.
    """
    if loose_set_color not in (None, "blue"):
        raise Inconclusive("Unknown loose-set review")
    rows = list(rows)
    stamps = [r["observed_at_s"] for r in rows]
    if (len(rows) != 7 or not after < stamps[0] <= stamps[-1] <= now
            or now-stamps[0] > max_age_s or not all(a < b for a,b in zip(stamps, stamps[1:]))
            or any(r.get("status") in ("frame_mismatch","no_fresh_scene") for r in rows)):
        raise Inconclusive("Need seven fresh exposures after confirmation")
    issue = review_conflict(layout,previous,rows)
    if issue:
        raise Inconclusive(issue)
    raw = rows
    rows, covered, middles = _covered_layers(layout,previous,raw,stopped_mapping=True)
    tracks = deepcopy(previous["tracks"])
    tol = 1000*min(layout["observation_tolerance_m"].values())
    if (Counter(t["color"] for t in tracks) != Counter({c:site_count(layout) for c in COLORS})
            or len({t["object_id"] for t in tracks}) != cube_count(layout)):
        raise Inconclusive(f"No initialized {cube_count(layout)}-cube map")
    seen = defaultdict(list)
    anchors = [(t["color"],t["xyz_mm"]) for t in tracks]
    for row in rows:
        ids, assigned = set(), set()
        for t in row["tracks"]:
            point, color = t["xyz_mm"], t["color"]
            if (color not in COLORS or len(point) != 3 or not all(map(math.isfinite, point))
                    or t["object_id"] in ids):
                raise Inconclusive("Invalid or duplicate camera observation")
            ids.add(t["object_id"])
            choices = [i for i,(c,xyz) in enumerate(anchors) if c == color and math.dist(point,xyz) <= tol]
            if not choices:
                choices = [len(anchors)]
                anchors.append((color,point))
            if len(choices) != 1 or choices[0] in assigned:
                raise Inconclusive("Ambiguous or duplicate " + color + " location")
            index, = choices
            assigned.add(index)
            seen[index].append((row["observed_at_s"],t))

    # Check both the previous column and its *observed* upper layer. A
    # shifted top must never identify a hidden support by its old location.
    supported = _supported_slots(layout,tracks,seen,len(rows))
    measured_columns = [dict(t,xyz_mm=seen[i][-1][1]["xyz_mm"]) if seen.get(i) else t
                        for i,t in enumerate(tracks)]
    supported &= _supported_slots(layout,measured_columns,seen,len(rows))
    # A newly placed green was still loose in the old map. The explicit
    # seven-frame witness above also covers this first handoff.
    if covered:
        bases={**previous.get("collaboration_review",{}).get("bases",{}),**previous.get("base_reviews",{})}
        slots = {bases[s]["slot"] for s in covered if s in bases}
        supported.update(i for i,t in enumerate(tracks) if t["object_id"] in slots)
    moved = []
    old_ids = {t["object_id"] for t in tracks}
    for color in COLORS:
        new = [i for i in range(len(tracks),len(anchors)) if anchors[i][0] == color]
        if not new:
            continue
        missing = [i for i,t in enumerate(tracks) if t["color"] == color and i not in seen]
        # When a formerly covered layer itself reappears elsewhere, a
        # visible upper layer contradicts that removal. Do not infer a gap.
        missing = [i for i in missing if i not in supported]
        if len(missing) != len(new) or any(len(seen[j]) != len(rows) for j in new):
            raise Inconclusive(f"Unresolved {color} relocation or extra observation. Check that colour.")
        if loose_set_color is not None:
            if color != loose_set_color or len(missing) != 3:
                raise Inconclusive("Move only the three loose blue cubes to three new positions")
            # A new set has no correspondence with the retired set. Replace
            # the storage slots, including their keys and all stale metadata.
            # Use spatial ordering, independent of per-frame camera handles.
            for index, j in enumerate(sorted(new,key=lambda j: tuple(seen[j][-1][1]["xyz_mm"]))):
                i = missing[index]
                seen[i] = seen.pop(j)
                slot = f"scatter-blue-{float(stamps[-1]).hex()}-{index+1}"
                if slot in old_ids:
                    raise Inconclusive("Loose-set epoch already used")
                point = list(seen[i][-1][1]["xyz_mm"])
                tracks[i] = dict(color=color,object_id=slot,xyz_mm=point)
                moved.append(dict(kind="source_set_member",slot=slot,color=color,after_mm=point))
            continue
        for i,j in zip(missing,new):
            seen[i] = seen.pop(j)
            moved.append(dict(slot=tracks[i]["object_id"], color=color, before_mm=tracks[i]["xyz_mm"],
                              after_mm=seen[i][-1][1]["xyz_mm"]))
    held, counts = [], []
    for i,track in enumerate(tracks):
        hits = seen.get(i, ())
        if track["color"] == "red":
            old_counts = previous.get("observations_per_position", ())
            if (i < len(old_counts) and old_counts[i] == 7 and track.get("visible",True)
                    and track.get("evidence") != "held_obstacle"):
                track["verified_red"] = dict(xyz_mm=list(track["xyz_mm"]),
                    observed_at_s=track.get("measured_at_s",previous["observed_at_s"]))
            if len(hits) == 7:
                track["verified_red"] = dict(xyz_mm=list(hits[-1][1]["xyz_mm"]),observed_at_s=stamps[-1])
            elif any(math.dist(t["xyz_mm"],track["verified_red"]["xyz_mm"]) > tol for _,t in hits
                     if "verified_red" in track):
                track.pop("verified_red")
        counts.append(len(hits))
        track["visible"] = bool(hits and hits[-1][0] == stamps[-1])
        if not hits:
            track.setdefault("measured_at_s", previous["observed_at_s"])
            track["evidence"] = "held_obstacle"
            held.append(track["object_id"])
            continue
        stamp, measured = hits[-1]
        if any(math.dist(t["xyz_mm"], measured["xyz_mm"]) > tol for _,t in hits):
            raise Inconclusive("Position changed inside the observation window")
        track.update(xyz_mm=list(measured["xyz_mm"]), measured_at_s=stamp,
                     measured_handle=measured["object_id"], evidence="measured")
    if any(math.dist(a["xyz_mm"],b["xyz_mm"]) <= 2*tol
           for i,a in enumerate(tracks) for b in tracks[:i]):
        raise Inconclusive("Observed and remembered positions overlap")
    # Live conflict checks pass compact exposures (timestamp and tracks).
    # Count only the final exposure, never the remembered obstacle slots.
    visible = Counter(t["color"] for t in raw[-1]["tracks"])
    result = dict(scope="incremental_obstacle_map",status="in_progress",tracks=tracks,
                  observed_at_s=stamps[-1],first_exposure_s=stamps[0],observations_per_position=counts,
                  counts={c: visible[c] for c in COLORS},held_slots=held,relocations=moved,tolerance_mm=tol,
                  covered_slots=[tracks[i]["object_id"] for i in sorted(supported) if counts[i] < len(rows)])
    if any(match_observed_positions(result,row,tol) is None for row in rows):
        raise Inconclusive("Unexplained camera observation after update")
    if covered:
        result["covered_base_observations"]=covered
        if previous.get("base_reviews"):
            result["base_reviews"]=deepcopy(previous["base_reviews"])
        if middles:
            result["covered_middle_observations"]=middles
            # A buried-layer or whole-stack receipt has no collaboration
            # turn. Keep the same physical reference for old positives
            # whichever review supplied the binding, even on zero hits.
            result["covered_column_centers_mm"]={
                site:stack_binding(layout,previous,site)["centers_mm"] for site in middles}
        if previous.get("collaboration_review"):
            # Preserve the exact named answer. Membership of each fresh
            # evidence window is tracked separately, never in the receipt.
            result["collaboration_review"]=deepcopy(previous["collaboration_review"])
    if previous.get("layer_reviews"):
        # Session-local anchor history. This is neither camera evidence nor
        # an assertion that a reviewed layer is still present.
        result["layer_reviews"] = deepcopy(previous["layer_reviews"])
    if previous.get("completed_stacks"):
        candidate = dict(result,completed_stacks=previous["completed_stacks"])
        result["completed_stacks"] = deepcopy(valid_receipts(layout,candidate,raw))
    for site,receipt in previous.get("human_reviews",{}).items():
        # A full fresh remeasurement supersedes the semantic receipt. Keep
        # the audit in placement.json; never refresh an unseen XYZ or time.
        item, = receipt["items"]
        if not any(counts[i] == len(rows) and t["color"] == item["missing_color"]
                   and math.dist(t["xyz_mm"],item["historical_xyz_mm"]) <= tol
                   for i,t in enumerate(tracks)):
            result.setdefault("human_reviews",{})[site] = deepcopy(receipt)
    return result


def conflict_resolved(item, inventory):
    """A lost positive obstacle alone is not proof of clearance."""
    if inventory["first_exposure_s"] <= item["observed_at_s"]:
        return False
    if item["color"]=="red" and inventory.get("base_reviews"):
        for site,base in inventory["base_reviews"].items():
            if math.dist(base["xyz_mm"],item["xyz_mm"]) <= 2*inventory["tolerance_mm"]:
                points = inventory.get("covered_base_observations",{}).get(site,())
                return (item["region"]=="unbound" and len(points)==7
                        and any(math.dist(p["xyz_mm"],item["xyz_mm"]) <= inventory["tolerance_mm"]
                                for p in points))
    if item["color"]=="red" and inventory.get("collaboration_review"):
        # A previous unexplained red cannot disappear from the collision map
        # merely because an operator has acknowledged four stacks.
        proof = inventory["collaboration_review"]["bases"]
        for site,base in proof.items():
            if math.dist(base["xyz_mm"], item["xyz_mm"]) <= 2*inventory["tolerance_mm"]:
                return (item["region"]=="unbound" and
                        len(inventory["covered_base_observations"].get(site,()))==7)
        return False
    if item["color"] in ("green","red") and inventory.get("covered_middle_observations"):
        field="covered_middle_observations" if item["color"]=="green" else "covered_base_observations"
        for site in inventory["covered_middle_observations"]:
            centers=inventory.get("covered_column_centers_mm",{}).get(site)
            if not centers:
                return False
            points=inventory[field][site]
            if math.dist(centers[item["color"]],item["xyz_mm"])<=2*inventory["tolerance_mm"]:
                return (item["region"]=="unbound" and len(points)==7
                        and any(math.dist(p["xyz_mm"],item["xyz_mm"])<=inventory["tolerance_mm"] for p in points))
    # A newly bound positive stays in the collision map as a measured
    # obstacle. This only removes the *unexplained* status.
    if item["region"] == "unbound" and any(
            count == 7 and track["color"] == item["color"]
            and math.dist(track["xyz_mm"],item["xyz_mm"]) <= inventory["tolerance_mm"]
            for track,count in zip(inventory["tracks"],inventory["observations_per_position"])):
        return True
    return all(count >= 4 or track["object_id"] in inventory["covered_slots"]
               for track,count in zip(inventory["tracks"],inventory["observations_per_position"])
               if track["color"] == item["color"])


def retain_review_progress(state, row):
    """Keep proven slot changes while stopped, even if another observation blocks planning.

    Called only after reconcile() accepted the entire exposure window. Do not
    adopt other noisy positions, refresh hidden measurements, or create a
    ConfirmedSupport. Each unresolved positive keeps its own time fence.
    """
    moved = {m["slot"] for m in row["relocations"]}
    updates = {t["object_id"]: t for t,n in zip(row["tracks"],row["observations_per_position"])
               if t["object_id"] in moved and n == 7}
    if moved:
        tracks = [updates.get(t["object_id"], t) for t in state.inventory["tracks"]]
        if set(updates) != moved or any(math.dist(a["xyz_mm"], b["xyz_mm"]) <= 2*row["tolerance_mm"]
                                        for i,a in enumerate(tracks) for b in tracks[:i]):
            return None
        state.inventory = dict(state.inventory,tracks=deepcopy(tracks))
        for site,receipt in list(state.inventory.get("completed_stacks",{}).items()):
            if moved.intersection(receipt["slot_ids"].values()):
                del state.inventory["completed_stacks"][site]
    # Only unexplained positives can be retired here. Local clearance and
    # placement holds still require their normal review, including RESUME.
    resolved = [item for item in state.holds if item["region"] == "unbound"
                and conflict_resolved(item,row)]
    if not resolved and not moved:
        return None
    state.holds = [item for item in state.holds if item not in resolved]
    return dict(first_exposure_s=row["first_exposure_s"], last_exposure_s=row["observed_at_s"],
                relocations=row["relocations"], resolved=resolved, remaining=len(state.holds),
                motion_authorized=False)
