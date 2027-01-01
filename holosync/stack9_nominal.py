"""Fresh station01 trial. The object prediction never replaces a measured pose."""
from copy import deepcopy
import json
import math
from pathlib import Path

import numpy as np

from .rgb_stack9 import COLORS
from .stack9_column import ColumnRules
from .stack9_pick_plan import plan_stack9
from .stack9_reviewed_layout import registered_layout
from .stack9_station_profile import survey_for
from .stack9_surface import qr_axes
from .station_init import write_json


# Frozen pre-intervention displacements, not a map of the former task.
# Only valid for the surveyed station, rig, tool and registration bound below.
PROFILE = "pick_20261227_190509_334227"
SURVEY = "98a00a95437f1c119d273a916d3f2bc188ab74bd53b5cacacce713f7cb7f75bc"
RED_QR_MM = ((-8.854388246486135, 9.67772613325844),
             (-7.36896907359248, 10.046092069681526),
             (-8.991208787691246, 11.1696461182316),
             (-7.727183845064273, 8.774590745656354))
BIAS = tuple(float(x) for x in np.mean(RED_QR_MM, axis=0))
SITES = ("S1","S2","S3","S4")


def _point(value):
    xyz = np.asarray(value,dtype=float)
    if xyz.shape != (3,) or not np.isfinite(xyz).all():
        raise ValueError("Invalid nominal placement coordinates")
    return xyz


def _reference(layout,move):
    from .stack9_station_profile import DIGEST
    site, layer = move["site"],move["layer"]
    if (site not in SITES or type(layer) is not int or layer not in (1,2,3)
            or move["color"]!=COLORS[layer-1] or "s4_trial" in move or
            layout.get("layout_kind")!="surveyed_panels" or DIGEST!=SURVEY):
        raise ValueError("Invalid surveyed stack role or placement profile")
    survey_for(layout)
    original = registered_layout(layout)
    floor, = (_point(s["surface_center_xyz"]) for s in original["sites"] if s["id"]==site)
    normal = _point(original["table_normal_xyz"])
    _,axes = qr_axes(original["qr_corners_ots_mm"],normal)
    target = floor+(layer-.5)*original["cube_side_m"]*normal
    return target, target+np.asarray(BIAS)@axes*.001, axes


def validate_nominal_move(layout, move):
    """Return the predicted OTS block centre in metres after checking all three references."""
    goal, predicted, _ = _reference(layout,move)
    spec = move["nominal_stack"]
    if (tuple(spec["bias_qr_mm"]) != BIAS or spec.get("profile")!=PROFILE
            or math.dist(_point(move["place_center_ots_m"]),goal)>1.e-9
            or math.dist(_point(spec["predicted_center_ots_m"]),predicted)>1.e-9):
        raise ValueError("Changed nominal command or payload prediction")
    rules = ColumnRules(layout)
    level = move["layer"]-1
    site = move["site"]
    anchor, = (1000*_point(s["surface_center_xyz"]) for s in layout["sites"] if s["id"]==site)
    top_goal = 1000*_point(spec["support_goal_ots_m"])
    support = [1000*_point(p) for p in move.get("support_centers_ots_m",())]
    if (len(support)!=level or (not level and math.dist(top_goal,goal*1000)>1.e-6)
            or level and rules.lateral(top_goal-support[-1])>1.e-6
            or not all(rules.candidate(p-anchor,i,site) for i,p in enumerate(support))):
        raise ValueError("Missing or displaced reference support")
    # A red landing is a hypothesis within the original absolute site bound.
    # Its tighter automatic camera acceptance and named review stay unchanged.
    for p in (1000*goal,1000*predicted,top_goal):
        d = p-anchor
        if (rules.lateral(d)>rules.limit or abs(d@rules.normal-(level+.5)*rules.side)>rules.height
                or not rules.inside_registered(site,p,level)):
            raise ValueError("Placement is outside the registered column")
    if not rules.chain([*support,top_goal]) or not rules.chain([*support,1000*predicted]):
        raise ValueError("Predicted placement is not aligned with measured support")
    return predicted


def bind_nominal_move(layout, move):
    """Retain the measured support goal independently of the actual command."""
    if "nominal_stack" in move:
        raise ValueError("Already bound to a nominal stack")
    goal, predicted, _ = _reference(layout,move)
    result = deepcopy(move)
    result["nominal_stack"] = dict(profile=PROFILE,bias_qr_mm=list(BIAS),
                                  support_goal_ots_m=result["place_center_ots_m"],
                                  predicted_center_ots_m=predicted.tolist())
    result["place_center_ots_m"] = goal.tolist()
    validate_nominal_move(layout,result)
    return result


def placement_reference(move):
    """Measured support reference for placement review. Never an observation."""
    return (move["nominal_stack"]["support_goal_ots_m"] if "nominal_stack" in move
            else move["place_center_ots_m"])


def extra_clearance_mm(move):
    """Keep the commanded gripper and predicted payload in all review checks."""
    if not move or "nominal_stack" not in move:
        return ()
    return (1000*_point(move["place_center_ots_m"]),
            1000*_point(move["nominal_stack"]["predicted_center_ots_m"]))


def allowed(depths):
    """Recompute precedence after every stop, including after a human correction."""
    if (depths.keys()!=set(SITES) or any(type(x) is not int or x not in range(4) for x in depths.values())):
        raise ValueError("Expected four current column depths")
    bottom = min(depths.values())
    if bottom==3:
        return set()
    if bottom==2 and depths["S4"]==2:
        return {("S4",3)}
    return {(s,bottom+1) for s in SITES if depths[s]==bottom}


class NominalStack:
    """Order one fresh batch by measured layers, never by a stored sequence."""
    def __init__(self,layout,root):
        survey_for(layout)
        if layout.get("layout_kind")!="surveyed_panels" or len(layout["sites"])!=4:
            raise ValueError("Expected the four-site survey")
        self.root = Path(root)
        self.s4_verified = False
        write_json(self.root/"nominal_policy.json",dict(profile=PROFILE,registration=SURVEY,
                   red_qr_mm=RED_QR_MM,bias_qr_mm=BIAS,first_blue="S4",motion_authorized=False))

    def plan(self,layout,inventory,geometry,*,focus_site=None):
        result = plan_stack9(layout,inventory,geometry,next_only=True,include_supports=True,
                             focus_site=focus_site)
        if result["status"]!="ready":
            return result
        depths = result["site_prefix_layers"]
        permitted = allowed(depths)
        if min(depths.values())==2 and depths["S4"]==3 and not self.s4_verified:
            result.update(status="blocked",candidates=[],moves=[],
                          reasons=["S4 top blue needs a stopped placement or named stack review"])
            return result
        candidates = []
        for m in result["candidates"]:
            if (m["site"],m["layer"]) not in permitted:
                continue
            try:
                candidates.append(bind_nominal_move(layout,m))
            except ValueError as exc:
                result.setdefault("nominal_rejections",[]).append(dict(site=m["site"],reason=str(exc)))
        result.update(candidates=candidates,moves=candidates[:1],nominal_phase=sorted(permitted))
        if not candidates:
            msg = "No verified candidate for "+" / ".join(f"{s} L{i}" for s,i in sorted(permitted))
            result.update(status="blocked", reasons=[msg,*result.get("clearance_rejections",()),
                          *(item["reason"] for item in result.get("nominal_rejections",()))])
        return result

    def require(self,layout,move,depths):
        if (move["site"],move["layer"]) not in allowed(depths):
            raise ValueError("Nominal stack stage changed. Recheck current columns.")
        if move["layer"]==3 and move["site"]!="S4" and not self.s4_verified:
            raise ValueError("S4 top blue has not passed its stopped placement check")
        validate_nominal_move(layout,move)

    def record(self, layout, move, track, *, source, stamp, observation=None):
        """Only called after a verified placement at a stopped Home."""
        predicted = validate_nominal_move(layout,move)
        goal,_,axes = _reference(layout,move)
        if (source not in ("camera","review") or track["color"]!=move["color"]
                or track.get("visible") is False or track.get("evidence")=="held_obstacle"
                or not math.isfinite(stamp)):
            raise ValueError("Expected a measured release")
        point = _point(track["xyz_mm"])
        row = dict(site=move["site"],layer=move["layer"],color=move["color"],
                   observed_at_s=stamp,source=source,measured_ots_mm=point.tolist(),
                   command_ots_mm=(1000*goal).tolist(),predicted_ots_mm=(1000*predicted).tolist(),
                   offset_qr_mm=(axes@(point-1000*goal)).tolist(),
                   prediction_error_mm=float(np.linalg.norm(axes@(point-1000*predicted))),
                   motion_authorized=False)
        support=move.get("support_centers_ots_m")
        if support:
            diff=point-1000*_point(support[-1])
            row.update(planar_to_pre_pick_support_mm=float(np.linalg.norm(axes@diff)),
                       gap_to_pre_pick_support_mm=float(diff@np.asarray(layout["table_normal_xyz"])),
                       measured_pair=None)
            # Diagnostics only. Never substitute a stored lower block for an
            # observation from the same exposure as the newly measured top.
            if observation and observation.get("observed_at_s")==stamp:
                visible = [t for t in observation["tracks"] if t.get("visible") is not False
                           and t.get("evidence")!="held_obstacle"]
                rules = ColumnRules(layout)
                top = [t for t in visible if t["color"]==move["color"]
                       and math.dist(t["xyz_mm"],point)<1.e-6]
                lower = [_point(t["xyz_mm"]) for t in visible if t["color"]==COLORS[move["layer"]-2]
                         and rules.aligned(t["xyz_mm"],point)]
                if len(top)==len(lower)==1:
                    delta = point-lower[0]
                    row["measured_pair"] = dict(support_ots_mm=lower[0].tolist(),
                         planar_mm=rules.lateral(delta),gap_mm=float(delta@rules.normal),
                         relative_qr_mm=(axes@delta).tolist())
        with (self.root/"nominal_placements.jsonl").open("a",encoding="utf8") as stream:
            print(json.dumps(row,allow_nan=False),file=stream)
        if move["site"]=="S4":
            self.s4_verified=move["layer"]==3
            if self.s4_verified:
                print("S4 BLUE VERIFIED | Home review passed. Remaining blue placements eligible.",flush=True)
