"""Read-only, time-bounded cross-check between measured Quest RGB-D and fixed-camera fusion."""
import math
import numpy as np
from scipy.spatial.transform import Rotation


def ots_transform(reference):
    pose = reference["ots_from_workcell"]
    transform = np.eye(4)
    transform[:3,:3] = Rotation.from_quat(pose["rotation"]).as_matrix()
    transform[:3,3] = pose["position"]
    return transform


def point(transform, xyz):
    xyz = np.asarray(xyz, dtype=float)
    if xyz.shape != (3,) or not np.isfinite(xyz).all():
        raise ValueError("Invalid point")
    return transform[:3,:3] @ xyz + transform[:3,3]


def fixed_cohort(fixed, layout, fusion, now, rgb, depth):
    valid = [f for f in fixed if f.get("frame_id")==layout["frame"]
             and f.get("calibration_id")==layout["calibration_id"]
             and f.get("observed_at_s") is not None
             and 0 <= now-f["observed_at_s"] <= fusion["scene_max_age_s"]
             and max(abs(f["observed_at_s"]-t) for t in (rgb,depth)) <= .10]
    return min(valid,key=lambda f: abs(f["observed_at_s"]-rgb), default=None)


def cross_check(row, fixed, layout, ots_from_workcell, fusion, now):
    """Compare fresh, unique observations only. Never invent, move or remove a station track."""
    stamp = row["observed_at_s"]
    if not 0 <= now-stamp <= .5:
        raise ValueError("Stale Quest exposure")
    closest = fixed_cohort(fixed, layout, fusion, now, row["rgb_host_s"], row["depth_host_s"])
    refs = [] if closest is None else [t for t in closest["tracks"] if t.get("visible", True)
                                        and t.get("evidence") != "held_obstacle"]
    observations = []
    for det in row["detections"]:
        xyz = point(ots_from_workcell, det["position"])
        quality = float(det["quality"])
        if not math.isfinite(quality) or not 0 <= quality <= 1:
            raise ValueError("Invalid measurement quality")
        observations.append(dict(position_ots_m=xyz.tolist(), color=det["color"], quality=quality,
                                 status="no_cohort" if not closest else "quest_only"))
    candidates = {}
    for i, det in enumerate(observations):
        if det["quality"] < fusion["quality_threshold"]:
            det["status"] = "low_quality"
            continue
        for t in refs:
            if t["color"] != det["color"]:
                continue
            d = math.dist(det["position_ots_m"],np.asarray(t["xyz_mm"])*.001)
            if d <= fusion["fusion_radius_m"]:
                candidates[i,t["object_id"]] = 1000*d
    for (i, handle), distance in candidates.items():
        if sum(j==i or key==handle for j,key in candidates) != 1:
            observations[i]["status"] = "ambiguous"
            continue
        observations[i].update(status="corroborated",object_id=handle,residual_mm=distance)
    return dict(sequence=row["sequence"], observed_at_s=stamp, device_id=row["device_id"],
                world_id=row["world_id"], session_id=row["session_id"], observations=observations,
                matched=sum(item["status"]=="corroborated" for item in observations),
                fixed_at_s=closest["observed_at_s"] if closest else None, frame_id=layout["frame"],
                calibration_id=layout["calibration_id"], control_input=False)


def task_text(task, phase, card, move, *, layout=None):
    """English for the headset's built-in font. The full console card remains available."""
    step = move or task.get("step") or {}
    site = step.get("site","")
    label = (f"{step.get('color','').upper()} -> {site} L{step['layer']}"
             if site and step.get("layer") else "")
    reason = str(task.get("reason") or "").encode("ascii","ignore").decode().strip()[:210]
    if phase=="TAKEOVER":
        question = task.get("confirmation") or {}
        sites = ", ".join(question.get("sites", ()))
        category = card.get("category")
        if question.get("scope")=="covered_base":
            # Three 48-character lines on the installed headset. Keep the
            # separate motion authorization visible without changing pages.
            return (f"CHECK ONLY | {sites} red under green",
                    "Stay out. Do not move cubes. Check PC image. "
                    f"Aligned and area clear? DONE confirms {sites} only. "
                    "Cancel if unsure. Wait for READY before RESUME.", "")
        external = card.get("external")
        if external:
            site = external.get("site")
            extra = f" {site} RG, {'/'.join(external['full'])} RGB, 1 loose blue?" if site else ""
            return ("STOP | Check hand / obstacle",
                    "Stay out. Mark shows past risk. Hands, controllers and path clear?"
                    +extra+" Do not move cubes. DONE rescans. Cancel if unsure.","")
        collision = card.get("collision")
        if collision:
            name = collision["site"]
            if category=="collision_recheck":
                if collision.get("check_bases"):
                    heading=("CHECK ONLY | S4 RGB and cleared area" if collision.get("remote_check")
                             else "CHECK ONLY | Restored. Verify clear area" if collision.get("restored_clearance")
                             else "CHECK ONLY | New high red. RESUME cancelled" if collision.get("after_veto")
                             else f"CHECK ONLY | {name} loose blue moved?")
                    return (heading,
                            "Stay out. S1-S4 red/green? S4 blue top only? "
                            "3 loose blues, old spot empty? No extra red? "
                            "DONE confirms all. Do not move. Cancel if unsure.", "")
                return (f"CHECK ONLY | Loose blue near {name}",
                        "Stay out. Do not move cubes. Old spot empty? "
                        "Blue on clear table? All stacks unchanged? "
                        "DONE confirms checks. Cancel if unsure.", "")
            risk = ("Predicted contact" if collision["status"]=="predicted_overlap"
                    and collision.get("show_preview") else "Low clearance")
            note = "Risk ring for reference only. " if collision.get("show_preview") else ""
            return (f"{risk} at {name} | Move 1 loose blue",
                    "Verify stop and isolate before entering area. "
                    "Move only marked loose blue to a clear spot. "
                    "Keep stacks intact. Withdraw before DONE. "+note+
                    "Check the PC image. "
                    "Move once only. Wait for READY before RESUME.", "")
        collaboration = card.get("collaboration")
        if collaboration:
            turn, name = collaboration["stage"], collaboration["site"]
            if category=="collaboration_recheck":
                if collaboration.get("last_blue"):
                    full="/".join(s for s,seq in collaboration["expected"].items() if seq=="RGB")
                    cue=("Verify stop and isolate. Move only loose blue off boundary. Exit area."
                         if collaboration.get("relocate") else "Stay out. One loose blue clear of seam?")
                    return (f"Last blue | Check {name} red-green",
                            f"{cue} {name} RG, {full} RGB? DONE confirms. "
                            "Keep all stacks intact. Cancel if unsure. Wait for READY before RESUME.","")
                label, check = {
                    1:(f"{name} green on red",f"Green on {name} red? Original pick location empty?"),
                    2:("3 loose blues and S4","Three loose blues moved? S4 top blue intact?"),
                    3:("S4 top blue removed","Only red and green at S4? Top blue on table?"),
                }[turn]
                # Keep the named question and the meaning of DONE together
                # on the client's first page (three word-wrapped 48-char lines).
                bases = "S1-S4 red bases? " if collaboration.get("review_sites") else ""
                order = " / ".join(f"{s} {seq}" for s,seq in collaboration.get("expected",{}).items())
                return (f"CHECK ONLY {turn}/3 | {label}",
                        "Stay out. Do not move cubes. "+bases+check+
                        " DONE confirms all checks. Cancel if unsure. "+
                        (f"Bottom to top. {order}. " if order else "")+
                        "Cameras still check the scene. No motion until READY and RESUME.", "")
            title, action = {
                1:(f"ACTION 1/3 | Put green on {name} red", f"Place the loose green on the single {name} red."),
                2:("ACTION 2/3 | Move all 3 loose blues", "Use 3 new clear spots away from all stacks."),
                3:("ACTION 3/3 | Remove S4 top blue", "Use a clear tabletop spot away from stacks."),
            }[turn]
            if turn==2 and collaboration.get("collision_demo"):
                return (title, "Verify stop and isolate before entering area. "
                        "One may go near a stack. Do not touch stacks. "
                        "Keep blues apart. Withdraw before DONE. "
                        "Use 3 new, visible spots. Keep 2 far from all stacks. "
                        "Leave S4 intact. B1-B3 mark positions only. "
                        "DONE reports completion of this action.", "")
            # QuestStack9Panel wraps at 48 characters, three rows per page.
            extra = "Keep S4 intact. B1-B3 mark positions only. " if turn==2 else ""
            return title, ("Verify stop and isolate before entering area. "+action+
                           " Withdraw before DONE. Keep other cubes still. "+extra+
                           "DONE reports completion of this action. "+
                           "Headset prompts cannot verify a stop."), ""
        if card.get("elevated"):
            return ("CHECK ONLY | High camera reading",
                    "Do not move cubes. Inspect from outside. Check the reading against the PC image. "
                    "If clear, DONE requests a fresh camera scan. Cancel if unsure.", "")
        if (card.get("allow_all") and "Final stack order not confirmed" in reason
                and question.get("scope")!="whole_task" and not card.get("manual_move")):
            return ("CHECK ONLY | Final stacks",
                    "Stay out. Inspect S1-S4. All red, green, blue from bottom to top? "
                    "If correct, select ALL then Confirm. On Final acceptance, select DONE then Confirm. "
                    "Cancel if unsure.", "")
        if category=="demo_pause":
            title = "Demo pause | inspect the PC instructions"
            detail = ("Move the marked stack top to a free spot on the work surface. " +
                      ("Shift the other marked loose cube to a different free spot. "
                       if len(card.get("review_points",())) > 1 else "") +
                      "Keep all other cubes still. Use the PC image to verify the locations.")
        elif question.get("scope")=="whole_task":
            title = "Final acceptance | S1 - S4"
            detail = "Check ALL stacks: red bottom, green middle, blue top. DONE ends the task by human confirmation."
            if card.get("manual_move"):
                detail = f"If only {site} top is missing, place the marked blue there once. "+detail
        elif question.get("scope")=="resume_inventory":
            title = "Checkpoint | "+sites
            order = ", ".join(f"{n['site']} {n['order']}" for n in card.get("named",()))
            detail = "Verify unchanged stacks bottom to top: "+order+". Do not move cubes. Cancel if uncertain."
        elif question.get("scope")=="measured_layer" or category=="measured_layer":
            named, = card["named"]
            if named["order"] == "red-green":
                return (f"CHECK ONLY | {named['site']} green on red",
                        "Stay out. Do not move cubes. Check alignment "
                        "and EMPTY pick location. DONE confirms both. "
                        "Cancel if unsure. No motion.", "")
            target = f"{named['site']} L{named['level']} {named['order'].upper()}"
            title = "CHECK ONLY | "+target
            if card.get("source_overlap") or question.get("source_overlap"):
                instruction = f"Check for one red at {named['site']}. Confirm no second cube at the pick location."
            else:
                return title, ("Do not move cubes. Inspect from outside. DONE confirms this layer and EMPTY source. "
                               "No motion. Wait for READY before RESUME."), ""
            return title, ("Do not move cubes. "+instruction+" Select DONE only if both conditions hold. "
                           "Inspect from outside. No motion authorized."), ""
        elif question.get("scope")=="release_stack":
            title = "Check stack and empty source | "+sites
            detail = "Verify aligned red-green-blue and EMPTY pick location. Do not add another blue. Cancel if unsure."
        elif question.get("scope")=="completed_stack":
            title = "Confirm stack | "+sites
            detail = "Verify aligned red, green, blue from bottom to top. DONE confirms only the named stacks."
        elif question.get("scope") in ("support_check","support","support_stack") or category=="support_check":
            title = "Check support | "+(sites or site)
            detail = "Verify bottom red and middle green are aligned. Do not move cubes. Cancel if unsure."
        elif category=="stack_check" and card.get("named"):
            title = "Check hidden layers | "+sites
            order = ", ".join(f"{n['site']} L{n['level']} {n['order']}" for n in card.get("named",()))
            detail = "Confirm the specified layers: "+order+". Do not move cubes. Cancel if unsure."
        elif card.get("relocation"):
            title = "Relocate the marked cube only"
            detail = f"Move {step.get('color','')} to staging, OTS mm {card['relocation']}. Leave the other stacks in place."
        elif label and card.get("manual_move"):
            title = "Manual placement | "+label
            detail = ("Gripper clearance insufficient. " if category=="twin_clearance" else "") + "Move only the indicated cube. Align it with the layer below or the marked site."
        elif category=="release_rescan":
            title = "Check stack and empty source"
            detail = "Inspect the marked stack and original pick area. Do not add a second cube."
        elif not question and _review_point(card,move) and not (
                _review_layers(layout,card) if layout is not None else card.get("site_points")):
            # The 0.3.1 client appends SOURCE to every free-space (layer 0) point.
            # Remove the cancelled transfer label and describe the marker's role.
            title = "CHECK ONLY | Verify on PC"
            detail = ("Inspect the indicated area from outside. Do not move anything based on the arrow. "
                      "Check the PC image and instructions before DONE.")
            label = ""
        elif category=="vision":
            title = "Camera recheck | keep cubes still"
            detail = "Check visibility. Keep the scene unchanged. Clear the camera views, then use DONE for a fresh scan."
        else:
            title = "Check the workcell" + (" | "+sites if sites else "")
            detail = "Inspect the indicated area. See the PC card for the exact action. Do not guess."
        if not (card.get("manual_move") or category=="demo_pause" or card.get("relocation")):
            if "CHECK ONLY" not in title and category!="vision" and question.get("scope")!="whole_task":
                title = "CHECK ONLY | "+title
            return title, ("Do not move cubes. "+detail+" Check from outside. Withdraw before DONE. "+reason).strip(), ""
        return title, ("Verify stop and isolate before entry. "+detail+
                       " Withdraw before DONE. "+reason).strip(), label
    if phase=="READY":
        return "AUTHORIZE MOTION | Verify area clear", ("RESUME runs remaining steps. RESUME ONE runs one. "
                "Verify open empty tool, safeguards and local stop. Keep everyone out."), label
    if phase=="COMPLETE":
        return "All four stacks accepted", (task.get("verification") or "Task complete").replace("_"," "), ""
    if phase in ("STOPPED","CANCELLED","MANUAL_REPORTED"):
        blocked = "Collaboration confirmation blocked | "
        if reason.startswith(blocked):
            return ("STOPPED | Confirmation blocked",
                    "Stay clear. No further DONE. "+reason[len(blocked):]+" See PC for recovery.", "")
        return "Session ended", reason or "Check the PC log.", ""
    if phase=="WAIT_START":
        return "Local START at the PC only", "Keep clear through Home, opening and automatic stacking. No person sensing.", ""
    if phase=="RUNNING":
        return "Rizon 4 | automatic transfer", "Stay clear. The headset cannot stop the robot.", label
    if phase=="PREFLIGHT":
        return "Camera check | no motion", "Checking the fixed cameras and registered goals.", ""
    return "Station review in progress", "Stay clear. "+reason, label


def _site_center(layout, spec, layer):
    return (np.asarray(spec["surface_center_xyz"]) + np.asarray(layout["table_normal_xyz"])
            *layout["cube_side_m"]*(layer-.5))


def _review_layers(layout, card):
    # A named question has priority over older selection, conflict or camera hints.
    selected = {n["site"]:n["level"] for n in card.get("named",())}
    if card.get("sites"):
        return {site:selected.get(site,1) for site in card["sites"]}
    if selected:
        return selected
    # Unnamed rescan cards may pinpoint a layer. Never send the desktop's
    # generic overview (four references exactly on the table) or a suspected
    # obstacle as a cube to manipulate. One marker per indicated column.
    for xyz_mm in card.get("site_points",()):
        p = np.asarray(xyz_mm)*.001
        matches = [(s["id"],k) for s in layout["sites"] for k in (1,2,3)
                   if math.dist(p,_site_center(layout,s,k)) < .45*layout["cube_side_m"]]
        if len(matches)==1:
            site,level = matches[0]
            selected[site] = max(level,selected.get(site,0))
    return selected


def _review_point(card, move):
    """One inspection hint from this stopped desktop prompt, never from a previous plan."""
    if (card.get("manual_move") or card.get("sites") or card.get("named") or card.get("relocation")
            or card.get("empty_source") is not None):
        return None
    kinds = ("concern","source") if card.get("category")=="vision" else ("concern",)
    for kind in kinds:
        for marker in card.get("review_points") or ():
            if not isinstance(marker,dict) or marker.get("kind")!=kind:
                continue
            xyz = marker.get("xyz_mm")
            if (not isinstance(xyz,(list,tuple)) or len(xyz)!=3 or
                    not all(type(x) in (int,float) and math.isfinite(x) for x in xyz)):
                continue
            color = marker.get("color")
            if kind=="source" and not color:
                color = (move or {}).get("color")
            name = color if color in ("red","green","blue") else "area"
            return name, np.asarray(xyz)*.001
    return None


def marker_targets(layout, phase, card, move, ots_from_local, *, action=None):
    """Return only the current action's guidance. These positions never authorize motion."""
    if phase not in ("READY","TAKEOVER","RUNNING","SENSORS"):
        return []
    result = []
    local_from_ots = np.linalg.inv(ots_from_local)
    def add(site, color, level, xyz):
        result.append(dict(site=site,color=color,layer=level,position=point(local_from_ots,xyz).tolist()))

    manual = phase=="TAKEOVER" and card.get("manual_move")
    if phase=="TAKEOVER" and (card.get("collaboration") or card.get("collision") or card.get("external")):
        for marker in (card.get("external") or card.get("collaboration") or card["collision"])["markers"]:
            # A collision point has its own twin packet. It can lie on a
            # stack that must stay put, never emit a second pick arrow there.
            if card.get("collision") and marker["kind"]!="source":
                continue
            xyz = np.asarray(marker["xyz_mm"],dtype=float)
            if xyz.shape!=(3,) or not np.isfinite(xyz).all():
                return []
            add(marker["site"], marker["color"], marker["layer"], xyz*.001)
        return result
    if phase=="TAKEOVER" and card.get("elevated"):
        hint = _review_point(card,move)
        if hint is not None:
            # TOP is a REVIEW label in the existing client. Free-space labels
            # with other names would incorrectly tell the wearer "SOURCE".
            color, xyz = hint
            add("TOP",color,0,xyz)
        return result
    if phase=="TAKEOVER" and card.get("category")=="demo_pause":
        for name,marker in zip(("TOP","LOOSE"), card.get("review_points",())):
            xyz = np.asarray(marker["xyz_mm"], dtype=float)
            if xyz.shape==(3,) and np.isfinite(xyz).all():
                add(name,marker["color"],0,xyz*.001)
        return result
    approaching = phase=="RUNNING" and action in ("power","open_empty","raise_at_home","above_source","down_to_source")
    carrying = phase=="RUNNING" and action in ("grip","lift_loaded","carry","lower_to_support")
    if phase=="READY" or approaching or manual:
        source = move.get("source_center_ots_m")
        if source is not None:
            add("SRC",move["color"],0,source)
        if not manual or not result:
            return result
        if card.get("relocation"):
            add("STAGE",move["color"],1,np.asarray(card["relocation"])*.001)
            return result

    if manual or carrying:
        layers = {move.get("site"):move.get("layer")}
    elif phase=="TAKEOVER":
        layers = _review_layers(layout,card)
        if not layers:
            hint = _review_point(card,move)
            if hint is not None:
                color, xyz = hint
                add("CHECK ONLY",color,0,xyz)
            return result
        if card.get("empty_source") and len(layers)==1:
            level = next(iter(layers.values()))
            if level in (1,2,3):
                add("EMPTY",layout["layers_bottom_to_top"][level-1],0,np.asarray(card["empty_source"])*.001)
    elif phase=="SENSORS":
        layers = {s["id"]:1 for s in layout["sites"]}  # explicit sensor diagnostics
    else:
        return []  # no committed action, already released or on return to Home

    for spec in layout["sites"]:
        site = spec["id"]
        layer = layers.get(site)
        if layer not in (1,2,3):
            continue
        xyz = _site_center(layout,spec,layer)
        if phase=="TAKEOVER" and not manual and card.get("category") in ("measured_layer","covered_base"):
            item, = card["named"]
            xyz = np.asarray(item["xyz_mm"])*.001
        if (manual or carrying) and move.get("place_center_ots_m") is not None:
            xyz = move["place_center_ots_m"]
            if "nominal_stack" in move:
                # The robot commands the registered site. Show the predicted block
                # landing while carrying and the support centre for a manual move.
                spec = move["nominal_stack"]
                key = "support_goal_ots_m" if manual else "predicted_center_ots_m"
                if not isinstance(spec,dict):
                    continue
                try:
                    xyz = np.asarray(spec.get(key),dtype=float)
                except (ValueError,TypeError):
                    continue
                if xyz.shape!=(3,) or not np.isfinite(xyz).all():
                    continue
        add(site,layout["layers_bottom_to_top"][layer-1],layer,xyz)
    return result[:4]
