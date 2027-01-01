"""Scene-change notices at a stopped Stack9 boundary. No device commands."""
from copy import deepcopy
import json
import math

import numpy as np

from .stack9_column import ColumnRules
from .stack9_disturbance import analyze
from .stack9_incremental import Inconclusive, reconcile


def publish_changes(folder, shared, change, holds, *, source):
    """Record the evidence once. A notification cannot grant permission to move."""
    if not change.events:
        return
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/"disturbances.jsonl").open("a", encoding="utf8") as stream:
        for event in change.events:
            record = dict(event,source=source)
            print(json.dumps(record,allow_nan=False),file=stream)
            if event["kind"]=="source_set_moved":
                print(f"SCENE CHANGE | {event['count']} loose {event['color']} positions replaced. "
                      "No individual identity inferred.",flush=True)
                continue
            before, after = ([round(float(x),1) for x in event[k]] for k in ("before_mm","after_mm"))
            target = (f"{event['site']} L{event['layer']} needs rebuilding"
                      if event["kind"]=="stack_disturbed" else "source moved")
            print(f"SCENE CHANGE | {event['color']} {target} | OTS mm {before} -> {after}",flush=True)
    if shared:
        shared.changed(change.inventory, change.events, holds)


def after_placement(layout, inventory, evidence, *, after, now):
    """Inspect only the existing seven placement exposures. Do not wait for a full census.

    The expected placement is recorded in inventory before this call. Ordinary
    visibility loss or a noisy remote observation does not justify changing any
    position. The existing local and obstacle-map gates still see that evidence.
    """
    rows = evidence.get("window_observations",())
    if len(rows)!=7 or "max_age_ms" not in evidence:
        return None
    age = evidence["max_age_ms"]/1000
    try:
        row = reconcile(layout,inventory,rows,after=after,now=now,max_age_s=age)
    except Inconclusive:
        # A partial window cannot retire an obstacle or change progress.
        return None
    if not row["relocations"]:
        return None
    # A persistent new location that cannot safely be associated is a stopped
    # review. Never guess a replan from these positions.
    return analyze(layout,inventory,rows,after=after,now=now,max_age_s=age,merged=row)


def demo_pause(shared, layout, move, evidence, levels):
    """One demonstration per session. No synthetic blocks or scene mutations."""
    limit = getattr(shared,"demo_pause_after",None)
    if (type(limit) is not int or limit <= 0 or shared.robot_placements < limit
            or not any(n<3 for n in levels.values())):
        return None
    shared.demo_pause_after = None
    rows = evidence["window_observations"]
    top = evidence["measured_roles"][-1]
    info = dict(count=shared.robot_placements, requested_after=limit,
                site=move["site"], layer=move["layer"], color=move["color"],
                xyz_mm=deepcopy(top["xyz_mm"]), observed_at_s=rows[-1]["observed_at_s"],
                entry_authorized=False, motion_authorized=False)
    # A second demonstration cube must be a visible, different colour,
    # outside every stack and identifiable without following its ID.
    rules = ColumnRules(layout)
    origins = [1000*np.asarray(site["surface_center_xyz"]) for site in layout["sites"]]
    tolerance = min(rules.planar,rules.height)
    for track in rows[-1]["tracks"]:
        point = np.asarray(track["xyz_mm"])
        if (track["color"]==move["color"]
                or abs((point-origins[0])@rules.normal-rules.side/2)>rules.height
                or any(rules.lateral(point-origin)<2*rules.side for origin in origins)):
            continue
        if len(rows)==7 and all(sum(t["color"]==track["color"] and
                                     math.dist(t["xyz_mm"],point)<=tolerance for t in row["tracks"])==1
                                for row in rows):
            info["loose"] = dict(color=track["color"],xyz_mm=point.tolist())
            break
    return info
