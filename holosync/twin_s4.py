"""Extra vetoes for fixed-command transfers with separately estimated loads."""
import math

import numpy as np

from .stack9_column import ColumnRules


def prediction_key(move):
    if "nominal_stack" in move:
        if "s4_trial" in move:
            raise ValueError("Conflicting payload predictions")
        return "nominal_stack"
    return "s4_trial" if "s4_trial" in move else None


def predicted_center(layout, move):
    if prediction_key(move) == "nominal_stack":
        from .stack9_nominal import validate_nominal_move
        return validate_nominal_move(layout, move)
    from .stack9_green_trial import validate_trial_move
    return validate_trial_move(layout, move)


def check_support(layout, move, frames, *, evidence=None):
    """The surface in contact must be visible. A hidden red can only be below green."""
    target = 1000*predicted_center(layout, move)
    site, layer = move["site"], move["layer"]
    if layer == 1:
        # Table contacts get no exemption for a nearby cube.
        return None
    rules = ColumnRules(layout)
    floor, = (1000*np.asarray(s["surface_center_xyz"]) for s in layout["sites"]
              if s["id"] == site)
    supports = 1000*np.asarray(move["support_centers_ots_m"])
    tol = min(rules.planar,rules.height)
    color = layout["layers_bottom_to_top"][layer-2]
    matched = None
    covered = 0
    for frame in frames:
        candidates = [(i, item) for i,item in frame.items()
                      if rules.candidate(np.asarray(item["xyz_mm"])-floor, layer-2, site)]
        if len(candidates) != 1:
            raise ValueError(f"{site} forecast needs one live {color} support in every exposure")
        i, item = candidates[0]
        if ((matched is not None and matched != i) or item["color"] != color
                or item.get("visible") is False or item.get("evidence") == "held_obstacle"
                or math.dist(item["xyz_mm"],supports[-1]) > tol
                or not rules.aligned(item["xyz_mm"],target)):
            raise ValueError(f"{site} measured support changed or misses the predicted landing")
        matched = i
        if layer == 3:
            reds = [t for t in frame.values()
                    if rules.candidate(np.asarray(t["xyz_mm"])-floor,0,site)]
            if not reds:
                covered += 1
            elif (len(reds)!=1 or reds[0]["color"]!="red"
                  or math.dist(reds[0]["xyz_mm"],supports[0])>tol
                  or not rules.bounded(reds[0]["xyz_mm"],target)):
                raise ValueError(f"{site} inconsistent red base during blue forecast")
    if matched is None:
        raise ValueError(f"Missing {site} support evidence")
    if covered and evidence is not None:
        # Only an already checked local observation can carry a covered lower
        # slot through a real Home decision. Do not invent a camera position.
        memory = evidence.get("support_memory") or {}
        if (memory.get("site") != site or memory.get("status") != "available"
                or memory.get("used") is not True or memory.get("covered_cohorts") != covered
                or not all(memory.get(key) is not None and math.dist(memory[key],pos)<=tol
                           for key,pos in zip(("red_xyz_mm","green_xyz_mm"), supports,strict=True))):
            raise ValueError(f"{site} missing confirmed red base under green")
    return matched


def payload_shift(case):
    """Displacement of a predicted cube from the nominal cube in base axes."""
    move = case.get("move",{})
    key = prediction_key(move)
    if not key:
        return None
    base = case["base_from_ots"]
    return np.subtract(base.point(move[key]["predicted_center_ots_m"]),
                       base.point(move["place_center_ots_m"]))


def check_case(case, layout, cubes):
    """Check the actual TCP endpoint and a separately supported payload."""
    from .stack9_station_profile import survey_for, check_footprint
    move, base = case["move"], case["base_from_ots"]
    inv = base.inverse()
    frame = {i:dict(xyz_mm=1000*np.asarray(inv.point(c["center_m"])),color=c["color"],visible=c["visible"])
             for i,c in enumerate(cubes)}
    site, layer = move["site"],move["layer"]
    index = check_support(layout,move,[frame])
    support = cubes[index] if index is not None else None
    if layer > 1 and (support["site"] != site or support["layer"] != layer-1
                      or support.get("verified_support") is not True or support["is_source"]):
        raise ValueError(f"Unverified {site} support in the Digital Twin")
    if layer == 3:
        lower = [c for c in cubes if c["site"] == site and c["layer"] == 1]
        if (len(lower)!=1 or lower[0]["color"]!="red" or lower[0]["is_source"]
                or (not lower[0]["visible"] and lower[0].get("confirmed_covered_base") is not True)):
            raise ValueError(f"Unverified {site} red under green")
    command = move["place_center_ots_m"]
    predicted = move[prediction_key(move)]["predicted_center_ots_m"]
    survey = survey_for(layout)
    if not all(check_footprint(layout,survey,p) for p in (command,predicted)):
        raise ValueError(f"{site} release envelope crosses panel edge, seam or QR")
    floor = survey.project(1000*np.asarray(command))["surface_center_xyz"]
    normal = np.asarray(layout["table_normal_xyz"])
    tcp = floor + ((layer-1)*layout["cube_side_m"]+layout["grasp_above_support_mm"]*.001)*normal
    actions = {a["name"]:a["position_base_m"] for a in case["path"]["actions"]}
    # The target must stay locked through descent, opening and withdrawal.
    upper = np.subtract(inv.point(actions["carry"]),tcp)
    if not (math.dist(case["target_m"],base.point(command)) <= 1.e-9 and
            math.dist(actions["lower_to_support"],base.point(tcp)) <= 1.e-9 and
            actions["release"] is None and actions["carry"] == actions["withdraw"] and
            upper @ normal > 0 and np.linalg.norm(upper-normal*(upper@normal)) <= 1.e-9):
        raise ValueError(f"{site} TCP path differs from the registered command")
    return dict(command_ots_m=command,predicted_ots_m=predicted,
                payload_shift_base_mm=(1000*payload_shift(case)).tolist(),
                measured_support_id=support["id"] if support else None,motion_authorized=False)
