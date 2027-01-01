"""Session-local Stack9 task receipts. They never supply measured poses or grants."""
from collections import Counter
from copy import deepcopy
import math

import numpy as np

from .rgb_stack9 import COLORS
from .stack9_column import ColumnRules
from .stack9_reviewed_layout import registered_layout


def _mm(x):
    p = np.asarray(x, dtype=float)
    if p.shape != (3,) or not np.isfinite(p).all():
        raise ValueError("Invalid stack point")
    return p


def _station(layout):
    # Another site's measured offset does not change this station binding.
    layout = registered_layout(layout)
    return dict(frame=layout["frame"],calibration_id=layout["calibration_id"],
                sites={s["id"]:list(s["surface_center_xyz"]) for s in layout["sites"]},
                side_m=layout["cube_side_m"],normal=list(layout["table_normal_xyz"]),
                tolerance_m=dict(layout["observation_tolerance_m"]))


def _window(scene, inventory, after, now):
    layout = scene.layout
    rows = list(scene.recent)
    stamps = [r["observed_at_s"] for r in rows]
    if (len(stamps)!=7 or not all(map(math.isfinite,[*stamps,now,scene.max_age_s]))
            or not stamps[-1] <= now <= stamps[0]+scene.max_age_s
            or (after is not None and not after < stamps[0])
            or any(a >= b for a,b in zip(stamps,stamps[1:]))
            or tuple(layout["layers_bottom_to_top"]) != COLORS):
        return None
    n = len(layout["sites"])
    for row in [inventory,*rows]:
        tracks = row["tracks"]
        counts = Counter(t["color"] for t in tracks)
        if (row.get("status") in ("frame_mismatch","no_fresh_scene")
                or row.get("frame_id",layout["frame"])!=layout["frame"]
                or row.get("calibration_id",layout["calibration_id"])!=layout["calibration_id"]
                or len({t["object_id"] for t in tracks})!=len(tracks)
                or any(not t["object_id"] for t in tracks)
                or any(c not in COLORS or k>n for c,k in counts.items())):
            return None
        if row is inventory:
            if counts != Counter({c:n for c in COLORS}):
                return None
        elif any(t.get("visible") is False or t.get("evidence")=="held_obstacle" for t in tracks):
            return None
    return rows


def _slot_map(layout,inventory,site):
    """Name physical slots for a person to inspect, never qualify a pick.

    Use the registered footprint and nearest layer for the question only.
    A height outside the automatic band must be explicitly reviewed. Do not
    change the XYZ, the planner's geometry checks or the camera verdict.
    """
    rules = ColumnRules(layout)
    origin, = [1000*_mm(s["surface_center_xyz"]) for s in layout["sites"] if s["id"]==site]
    slots = {}
    for t in inventory["tracks"]:
        d = _mm(t["xyz_mm"])-origin
        if rules.lateral(d) > rules.limit:
            continue
        level = COLORS.index(t["color"])
        if (rules.lateral(d) > rules.radius(level) or t["color"] in slots
                or not rules.inside_registered(site,t["xyz_mm"],level)
                or (level==2 and not rules.candidate(d,2))
                or not level*rules.side < d @ rules.normal < (level+1)*rules.side):
            return None
        slots[t["color"]] = t
    if set(slots)!=set(COLORS):
        return None
    points = [_mm(slots[c]["xyz_mm"]) for c in COLORS]
    if any(rules.lateral(a-b)>rules.planar for a,b in zip(points,points[1:])):
        return None
    return dict(site=site,slot_ids={c:slots[c]["object_id"] for c in COLORS},
                centers_mm={c:points[i].tolist() for i,c in enumerate(COLORS)})


def _same(a,b,tol):
    return (a["site"]==b["site"] and a["slot_ids"]==b["slot_ids"]
            and all(math.dist(a["centers_mm"][c],b["centers_mm"][c])<=tol for c in COLORS))


def stack_binding(layout, inventory, site):
    """Unambiguous historical RGB slots, never new observations or permission."""
    item = _slot_map(layout, inventory, site)
    if not item:
        return None
    rules = ColumnRules(layout)
    if not rules.chain([item["centers_mm"][c] for c in COLORS]):
        return None
    return item


def covered_column(layout, inventory, rows, binding, *, reviewed_base=False):
    """Common evidence for a named, already built tower with a measured top.

    Raw positions remain obstacles. A weak depth return underneath the top
    may describe the same covered slot, never a support or a pick target.
    The half-side bound is the existing obstacle association radius.
    """
    return _column_samples(layout,inventory,rows,binding,reviewed_base=reviewed_base,
                           remote_obstacle=False)


def _column_samples(layout, inventory, rows, binding, *, reviewed_base, remote_obstacle):
    if len(rows)!=7 or not binding:
        return None
    site=binding["site"]
    rules=ColumnRules(layout)
    tol=min(rules.planar,rules.height)
    slot=stack_binding(layout,inventory,site)
    if not slot or not _same(slot,binding,tol):
        return None
    centers=slot["centers_mm"]
    origin=next(_mm(s["surface_center_xyz"])*1000 for s in layout["sites"] if s["id"]==site)
    samples={c:[] for c in COLORS}
    strict_tops = []
    last=-math.inf
    for row in rows:
        ts=row["observed_at_s"]
        if (not math.isfinite(ts) or ts<=last or row.get("obstacle_conflicts")
                or row.get("status") in ("frame_mismatch","no_fresh_scene","external_obstacle")
                or row.get("frame_id",layout["frame"])!=layout["frame"]
                or row.get("calibration_id",layout["calibration_id"])!=layout["calibration_id"]):
            return None
        last=ts
        seen=set()
        handles=set()
        counts=Counter(t["color"] for t in row["tracks"])
        if any(c not in COLORS or n>len(layout["sites"]) for c,n in counts.items()):
            return None
        for t in row["tracks"]:
            c=t["color"]
            p=_mm(t["xyz_mm"])
            if (not t["object_id"] or t["object_id"] in handles or t.get("visible") is False
                    or t.get("evidence")=="held_obstacle"):
                return None
            handles.add(t["object_id"])
            delta=p-centers[c]
            dist=math.dist(p,centers[c])
            if dist>rules.side/2:
                if rules.lateral(p-origin)<=rules.limit:
                    return None
                continue
            if (c in seen or abs(delta@rules.normal)>rules.height or
                    sum(a["color"]==c and math.dist(a["xyz_mm"],p)<=rules.side/2
                        for a in inventory["tracks"])!=1):
                return None
            seen.add(c)
            if c=="blue":
                strict_tops.append(rules.candidate(p-origin,2,site))
                if (dist>tol or math.dist(p,binding["centers_mm"][c])>tol
                        or not rules.chain([centers["red"],centers["green"],p])
                        or any(math.dist(p,a["xyz_mm"])>tol for a in samples[c])):
                    return None
                if not strict_tops[-1]:
                    # Only historical obstacle association may consider a
                    # transient lateral excursion at the nominal circle. Keep
                    # both height limits and the measured stack footprint.
                    if (not remote_obstacle or site not in rules.reviewed
                            or not rules.candidate(p-origin,2)
                            or abs((p-rules.original[site]) @ rules.normal-2.5*rules.side)>rules.height):
                        return None
            elif (c=="green" or not reviewed_base) and dist>tol and not (
                    t.get("measurement_source")=="single_rgbd" and len(t.get("sensors",()))==1):
                return None
            samples[c].append(dict(observed_at_s=ts,object_id=t["object_id"],xyz_mm=list(t["xyz_mm"])))
        if "blue" not in seen or any(c not in seen and counts[c]>=len(layout["sites"]) for c in COLORS):
            return None
    # Keep the latest result and the median lateral error within the
    # registered footprint. Never substitute a median for the latest pose.
    if not strict_tops[-1] or sum(strict_tops)<=len(strict_tops)//2:
        return None
    # A consistent new position must stay a possible disturbance. Require
    # an in-band reading before associating noisy returns with a hidden green.
    for c in (("green",) if reviewed_base else ("red","green")):
        if samples[c] and not any(math.dist(p["xyz_mm"],centers[c])<=tol for p in samples[c]):
            return None
    return samples


def remote_obstacle_columns(layout, inventory, rows, already_bound, *, transfer_site=None,
                            stopped_mapping=False):
    """Recover only unmatched, previously named complete towers outside the task.

    Never used for goal/placement acceptance, reassigning a moved top, or
    supplying pick/support coordinates. The caller retains all raw obstacles.
    """
    review=inventory.get("collaboration_review") or {}
    stacks=review.get("stacks") or {}
    if not stacks or len(rows)!=7 or not (stopped_mapping or transfer_site):
        return {}
    report=review.get("report") or {}
    turn=(report.get("question") or {}).get("collaboration_turn") or {}
    sites={s["id"] for s in layout["sites"]}
    if (turn.get("scope")!="collaboration_turn" or not turn.get("check_bases")
            or turn.get("motion_authorized") is not False or turn.get("entry_authorized") is not False
            or set(turn.get("before",{}))!=sites
            or not any(n<3 for n in turn["before"].values())
            or (transfer_site is not None and transfer_site not in sites)
            or turn.get("action") not in ("move_blues","clear_blue","remove_blue","last_blue")
            or not report.get("done_at_s",math.inf)<rows[0]["observed_at_s"]):
        return {}
    from .stack9_shared import require_named_report, ColorSortError
    try:
        require_named_report(turn,report,report["done_at_s"])
    except ColorSortError:
        return {}
    named={item["site"] for item in turn.get("items",())}
    if named!=sites or len(turn["items"])!=len(sites):
        return {}
    recovered={}
    for site,binding in stacks.items():
        if (site in already_bound or site not in named
                or site==transfer_site or site==turn.get("site")
                or site!=binding["site"] or turn["before"][site]!=3
                or site in inventory.get("human_reviews",{})
                or site in inventory.get("completed_stacks",{})):
            continue
        base=review.get("bases",{}).get(site)
        if (not base or base["slot"]!=binding["slot_ids"]["red"]
                or not base.get("observed_at_s",math.inf)<report["done_at_s"]
                or base["xyz_mm"]!=binding["centers_mm"]["red"]):
            continue
        proof=_column_samples(layout,inventory,rows,binding,reviewed_base=True,remote_obstacle=True)
        if proof:
            recovered[site]=proof
    return recovered


def reviewed_columns(layout, inventory, rows):
    """Apply the same role binding to task, release and buried-layer reviews."""
    review=inventory.get("collaboration_review",{})
    result={}
    single={}
    report=review.get("report",{})
    turn=report.get("question",{}).get("collaboration_turn",{})
    if (len(rows)==7 and turn.get("check_bases") and report.get("motion_authorized") is False
            and report.get("entry_authorized") is False and report.get("reporters")
            and report.get("evidence",0)>=report.get("threshold",math.inf)
            and report["done_at_s"]<rows[0]["observed_at_s"]):
        for site,item in review.get("stacks",{}).items():
            if (turn["before"].get(site)==3 and site==item["site"]
                    and not (turn["action"]=="remove_blue" and turn["site"]==site)):
                result[site]=item
    for site,receipt in valid_receipts(layout,inventory).items():
        if len(rows)==7 and receipt["done_at_s"]<rows[0]["observed_at_s"]:
            result[site]=receipt
    for site,receipt in inventory.get("human_reviews",{}).items():
        if (len(rows)!=7 or receipt.get("source")!="operator_and_camera"
                or receipt.get("motion_authorized") is not False or receipt.get("entry_authorized") is not False
                or not receipt.get("done_at_s",math.inf)<rows[0]["observed_at_s"]):
            continue
        item,=receipt["items"]
        binding=stack_binding(layout,inventory,site)
        if (binding and item["site"]==site and item["missing_color"] in ("red","green")
                and item["historical_xyz_mm"]==binding["centers_mm"][item["missing_color"]]):
            result[site]=binding
            single[site]=item["missing_color"]
    proofs={}
    for site,item in result.items():
        proof=covered_column(layout,inventory,rows,item,reviewed_base=site in review.get("bases",{}))
        if not proof:
            continue
        if site in single:
            other="red" if single[site]=="green" else "green"
            tol=1000*min(layout["observation_tolerance_m"].values())
            if len(proof[other])!=7 or any(math.dist(p["xyz_mm"],item["centers_mm"][other])>tol
                                           for p in proof[other]):
                continue
            # Fresh, stable measurements supersede a single hidden-layer
            # receipt. Never keep a semantic hold in place of a real pose.
            color=single[site]
            hits=proof[color]
            if len(hits)==7 and all(math.dist(p["xyz_mm"],item["centers_mm"][color])<=tol and
                                   math.dist(p["xyz_mm"],hits[-1]["xyz_mm"])<=tol for p in hits):
                continue
        proofs[site]=proof
    return proofs


def _local(layout, inventory, rows, site):
    local=_strict_local(layout,inventory,rows,site)
    if local:
        return local
    # The same named-column question is used after a robot release and
    # after a manual placement. This branch can only request an answer.
    item=stack_binding(layout,inventory,site)
    proof=covered_column(layout,inventory,rows,item)
    if not proof:
        return None
    return dict(item,first_exposure_s=rows[0]["observed_at_s"],observed_at_s=rows[-1]["observed_at_s"],
                observed_counts={c:len(proof[c]) for c in COLORS},camera_complete=False,
                top_mm=proof["blue"][-1]["xyz_mm"])


def _strict_local(layout, inventory, rows, site):
    item = _slot_map(layout,inventory,site)
    if not item:
        return None
    rules = ColumnRules(layout)
    tol = min(rules.height,rules.planar)
    surface = 1000*_mm(next(s["surface_center_xyz"] for s in layout["sites"] if s["id"]==site))
    hits = Counter()
    full = 0
    strict = True
    seen = {}
    for row in rows:
        column = {}
        for t in row["tracks"]:
            p = _mm(t["xyz_mm"])
            d = p-surface
            if rules.lateral(d)>rules.limit:
                continue
            c = t["color"]
            level = COLORS.index(c)
            if (c in column or not level*rules.side < d @ rules.normal < (level+1)*rules.side
                    or not rules.inside_registered(site,p,level)
                    or (c=="blue" and not rules.candidate(d,2))
                    or math.dist(p,item["centers_mm"][c])>tol
                    or math.dist(p,seen.setdefault(c,p))>tol):
                return None
            column[c] = p
            hits[c] += 1
            strict &= bool(rules.candidate(d,level))
        if "blue" not in column:
            return None
        for c in COLORS:
            if c not in column and sum(t["color"]==c for t in row["tracks"])>=len(layout["sites"]):
                return None
        for a,b in zip(COLORS,COLORS[1:]):
            if a in column and b in column:
                if rules.lateral(column[a]-column[b])>rules.planar:
                    return None
                strict &= bool(rules.aligned(column[a],column[b]))
        if "red" in column:
            strict &= bool(rules.bounded(column["red"],column["blue"]))
        full += len(column)==3
    item.update(first_exposure_s=rows[0]["observed_at_s"],observed_at_s=rows[-1]["observed_at_s"],
                observed_counts={c:hits[c] for c in COLORS},camera_complete=strict and full>=4,
                top_mm=column["blue"].tolist())
    return item


def valid_receipts(layout,inventory,rows=(),*,continuity=None):
    """Retain each answer only for its original, unchanged set of slots."""
    result = {}
    for site,receipt in inventory.get("completed_stacks",{}).items():
        try:
            if (receipt["status"]!="HUMAN_CONFIRMED" or receipt["site"]!=site
                    or receipt["station"]!=_station(layout) or receipt["motion_authorized"] is not False
                    or receipt["entry_authorized"] is not False or receipt["source"]!="operator_and_camera"
                    or not receipt["prompt"]["observed_at_s"]<receipt["done_at_s"]<
                        receipt["first_exposure_s"]<receipt["observed_at_s"]
                    or (continuity is not None and receipt["continuity_epoch"]!=continuity)):
                continue
            item = _slot_map(layout,inventory,site)
            tol = 1000*min(layout["observation_tolerance_m"].values())
            if not item or not _same(item,receipt,tol) or not _same(receipt["prompt"],receipt,tol):
                continue
            if rows and rows[0]["observed_at_s"]>receipt["done_at_s"] and covered_column(
                    layout,inventory,rows,receipt):
                result[site]=receipt
                continue
            rules = ColumnRules(layout)
            surface = _mm(next(s["surface_center_xyz"] for s in layout["sites"] if s["id"]==site))*1000
            for row in rows:
                present = set()
                for t in row["tracks"]:
                    p = _mm(t["xyz_mm"])
                    if rules.lateral(p-surface) > rules.limit:
                        continue
                    c = t["color"]
                    if (c in present or math.dist(p,receipt["centers_mm"][c])>tol
                            or not rules.inside_registered(site,p,COLORS.index(c))):
                        raise ValueError("Changed stack")
                    present.add(c)
                if any(c not in present and sum(t["color"]==c for t in row["tracks"])>=len(layout["sites"])
                       for c in COLORS):
                    raise ValueError("Displaced stack member")
            result[site] = receipt
        except (KeyError,ValueError,TypeError,ArithmeticError):
            continue
    return result


def stack_question(scene,inventory,*,after,now,site=None):
    """Ask about one already assembled stack or unresolved sites at the end."""
    try:
        rows = _window(scene,inventory,after,now)
        if not rows or inventory.get("held_conflicts"):
            return None
        layout = scene.layout
        receipts = valid_receipts(layout,inventory,rows,continuity=scene.continuity_epoch)
        names = [site] if site else [s["id"] for s in layout["sites"]]
        items = []
        for name in names:
            item = _local(layout,inventory,rows,name)
            if not item:
                return None
            if name not in receipts and (site or not item["camera_complete"]):
                items.append(item)
        if items:
            return dict(scope="completed_stack",items=items,station=_station(layout),
                        continuity_epoch=scene.continuity_epoch,
                        epoch=scene.review_epoch,motion_authorized=False,entry_authorized=False)
    except (KeyError,TypeError,ValueError,ArithmeticError,StopIteration):
        return None


def answer_stacks(scene,inventory,request,*,cutoff,now):
    """Return receipts only for the explicitly asked sites. No inventory mutation."""
    try:
        rows = _window(scene,inventory,cutoff,now)
        items = request["items"]
        if (not rows or not items or inventory.get("held_conflicts") or request["scope"]!="completed_stack"
                or request["epoch"]!=scene.review_epoch or request["station"]!=_station(scene.layout)
                or request["continuity_epoch"]!=scene.continuity_epoch
                or request["motion_authorized"] is not False or request["entry_authorized"] is not False):
            return None
        receipts = {}
        tol = scene.tolerance_mm
        for before in items:
            name = before["site"]
            after = _local(scene.layout,inventory,rows,name)
            if (name in receipts or not before["first_exposure_s"]<before["observed_at_s"]<cutoff
                    or not after or not _same(before,after,tol)
                    or math.dist(before["top_mm"],after["top_mm"])>tol):
                return None
            receipts[name] = dict(after,status="HUMAN_CONFIRMED",source="operator_and_camera",
                                   station=deepcopy(request["station"]),prompt=deepcopy(before),
                                   done_at_s=cutoff,epoch=scene.review_epoch,continuity_epoch=scene.continuity_epoch,
                                   motion_authorized=False,entry_authorized=False)
        return receipts
    except (KeyError,ValueError,TypeError,ArithmeticError,StopIteration):
        return None


def confirmed_goal(scene,inventory,*,after,now):
    """Combine named human answers and strict camera columns only at task end."""
    if not inventory.get("completed_stacks") or inventory.get("held_conflicts"):
        return None
    from .stack9_scene import match_observed_positions
    try:
        rows = _window(scene,inventory,after,now)
        if not rows:
            return None
        receipts = valid_receipts(scene.layout,inventory,rows,continuity=scene.continuity_epoch)
        if not receipts:
            return None
        from .stack9_incremental import _covered_layers
        # Only current completed-stack receipts may participate in final
        # acceptance. Neither a demonstration answer nor an old single
        # layer can stand in for final evidence.
        logical,_,_=_covered_layers(scene.layout,dict(tracks=inventory["tracks"],completed_stacks=receipts),rows)
        if any(match_observed_positions(inventory,r,scene.tolerance_mm) is None for r in logical):
            return None
        statuses = {}
        for spec in scene.layout["sites"]:
            name = spec["id"]
            item = _local(scene.layout,inventory,rows,name)
            if not item or (name not in receipts and not item["camera_complete"]):
                return None
            statuses[name] = "HUMAN_CONFIRMED" if name in receipts else "CAMERA_CONFIRMED"
        return dict(scope="human_reviewed_goal",complete=True,stack_states=statuses,
                    first_exposure_s=rows[0]["observed_at_s"],observed_at_s=rows[-1]["observed_at_s"],
                    completed_stacks=receipts,motion_authorized=False,entry_authorized=False)
    except (KeyError,ValueError,TypeError,ArithmeticError,StopIteration):
        return None
