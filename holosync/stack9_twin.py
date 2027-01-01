"""Additional, veto-only Stack9 digital twin. No robot or camera transport.

The sole input is the currently proposed transfer and its optical evidence.
This workcell has no live body tracker in the real Stack9 process.
"""
from collections import Counter  # exported for historical replay clients
from copy import deepcopy
from dataclasses import asdict
import math
import time

from .twin_archive import snapshot_cubes, cube_role
from .twin_inventory import require_inventory, require_sites, require_source
from .twin_replay import predict
from .twin_tool import Tool, prepare_static_sweeps
from .twin_s4 import check_case, check_support, predicted_center, prediction_key
from .stack9_column import ColumnRules

CLEAR = "no_predicted_intersection"
PHASES = ("power", "open_empty", "raise_at_home", "above_source", "down_to_source",
          "grip", "lift_loaded", "carry", "lower_to_support", "release", "withdraw", "return_overhead")
COMMANDS = ("POWER", "OPEN", "STACK_UP", "STACK_ACROSS", "STACK_DOWN", "CLOSE", "STACK_UP",
            "STACK_ACROSS", "STACK_DOWN", "OPEN", "STACK_UP", "STACK_ACROSS")


def check_model(layout, geometry, tcp, height):
    """The envelope and payload offset are specific to the measured installation."""
    require_sites(layout)
    tool = Tool()
    if (layout["station_id"] != "station01" or layout["frame"] != "ots_world"
            or layout["position_units"] != "m" or not math.isclose(layout["cube_side_m"], tool.side)
            or geometry["kind"] != "four_finger" or geometry["tool_id"] != "gripper_v1"
            or tcp["tool_id"] != geometry["tool_id"] or tcp["robot_serial"] != geometry["robot_serial"]
            or tcp["elements_tool"] != "gripper4fingers"
            or tuple(tcp["position_mm"]) != (0., 0., 1000*tool.flange_to_tcp)
            or tuple(tcp["rotation_xyzw"]) != (0., 0., 0., 1.)
            or any(geometry[k] != 1000*tool.opening for k in ("opening_x_mm","opening_y_mm"))
            or not math.isclose(height.extension_mm, 1000*tool.tip_beyond_tcp)
            or not math.isclose(height.descent_target_mm, 30.75)):
        raise ValueError("Digital Twin does not match the station, tool or grasp height")
    # Load geometry and fail before the Home session if an asset is missing.
    from .twin_tool import envelope
    from .twin_arm import arm_fk
    envelope(tool, 0.)
    arm_fk([0.]*7)


def forecast_case(case, layout, *, descent=False, include_preview=False):
    """Shared by the live gate and outcome-blind replay. Only a clear result can pass."""
    start = time.perf_counter()
    path = case["path"]
    actions = path["actions"]
    if (tuple(a["name"] for a in actions) != PHASES or tuple(a["command"] for a in actions) != COMMANDS
            or path["site"] not in require_sites(layout)
            or any(path[k] != case["move"][k] for k in ("object_id","color","site","layer"))
            or tuple(case["tcp_xyzw"]) != tuple(path["home"]["rotation"])):
        raise ValueError("Digital Twin received an inconsistent Stack9 transfer")
    cubes = case["descent_cubes" if descent else "cubes"]
    require_inventory(layout, cubes)
    require_source(cubes, path["color"])
    key = prediction_key(case["move"])
    if key:
        trial = check_case(case,layout,cubes)
    tool = Tool()
    pred = predict(case, layout, None, tool, objects_only=True, descent=descent)
    arm, sweep = pred["arm"], pred["tool"]
    first = sweep["first"] or next(iter(arm["contacts"]), None)
    ok = (pred["status"] == CLEAR and arm["ik_valid"] and not arm["contacts"]
          and not sweep["blocked"] and not first)
    reserve = min(sweep["minima_mm"]["cube"] - 1000*tool.margin, arm["min_gap_mm"]["cube"])
    if not math.isfinite(reserve) or (ok and reserve < 0):
        raise ValueError("Inconsistent Digital Twin clearance")
    reserves = [min(sweep["object_gaps_mm"][x["id"]] - 1000*tool.margin,arm["min_gap_mm"]["cube"])
                for x in cubes]
    # Neither a covered red nor a remote covered middle may be the intended
    # contact. Its original centre AND every positive centre in this window
    # must be clear. A 3-D translation can reduce separation by at most its
    # norm. Stop if this bound cannot establish the original clearance.
    reviewed, reviewed_middle = {}, {}
    if ok:
        for i,cube in enumerate(cubes):
            points = cube.get("additional_observations",())
            remote_red = (case["move"]["color"] == "green" and case["move"]["layer"] == 2
                          and case["layer"] == 2 and cube.get("reviewed_remote_base") is True)
            if remote_red and (len(points) != 7 or cube["site"] is None
                               or cube["site"] == case["move"]["site"] or cube["color"] != "red"):
                raise ValueError("Invalid secondary obstacle for a remote reviewed base")
            if not points:
                continue
            middle=(cube["color"]=="green" and cube["layer"]==2 and cube["site"]!=case["move"]["site"])
            if ((not middle and (cube["color"]!="red" or cube["layer"]!=1)) or cube["is_source"]
                    or (case["layer"]!=3 and not remote_red) or cube["visible"]):
                raise ValueError("Unexpected secondary obstacle at a non-covered role")
            offsets = [math.dist(cube["center_m"],p["center_m"])*1000 for p in points]
            if not all(map(math.isfinite,offsets)):
                raise ValueError("Non-finite secondary obstacle position")
            delta = max(offsets)
            checks = reviewed_middle if middle else reviewed
            checks[cube["id"]] = dict(samples=len(points),shift_mm=delta,reserve_mm=reserves[i])
            if not math.isfinite(delta) or delta>=reserves[i]-.001:
                raise ValueError(f"Covered {cube['color']} at {cube['site']} exhausts Digital Twin clearance")
            reserve=min(reserve,reserves[i]-delta)
            reserves[i]-=delta
    inverse = case["base_from_ots"].inverse()
    inventory = [dict(id=c["id"],color=c["color"],visible=c["visible"],site=c["site"],layer=c["layer"],
                      source=c["is_source"],center_ots_m=list(inverse.point(c["center_m"]))) for c in cubes]
    result = dict(status=pred["status"], blocked=not ok, first=first, person_checked=False,
                home_joint_sample=case.get("home_joint_sample"),
                obstacle_reserves_mm=reserves,scene=inventory,
                motion_authorized=False, frame="rizon_base", descent=descent,
                reserve_mm=reserve, hidden=sum(not o["visible"] for o in cubes),
                arm={k:v for k,v in arm.items() if k not in ("q_rad","phases","tcp_m")},
                tool=sweep, elapsed_ms=round((time.perf_counter()-start)*1000,2))
    if key:
        result[key] = trial
    if reviewed:
        result["covered_red_checks"] = reviewed
    if reviewed_middle:
        result["covered_green_checks"] = reviewed_middle
    if include_preview:
        # A failed visualization must never turn a HOLD into a pass, bypass
        # the solver, or veto a motion that would otherwise have been clear.
        from .twin_preview import empty_preview, from_prediction
        try:
            result["twin_preview"] = from_prediction(case,layout,pred,tool,descent=descent)
        except Exception:
            result["twin_preview"] = empty_preview(case["move"],case.get("part",1))
    return result


def describe(result):
    if result.get("status") == "unknown_ik":
        detail = result.get("arm",{}).get("reason") or "Unverified arm trajectory"
        return f"unknown_ik | {detail} | no reliable link clearance"
    hit = result.get("first") or {}
    if not hit:
        return result.get("detail") or result.get("arm",{}).get("reason") or result["status"]
    where = " ".join(str(v) for v in (hit.get("site"), hit.get("color"), hit["kind"]) if v)
    return (f"{result['status']} | {hit['phase']} | {hit['part']} vs {where} | "
            f"envelope gap {hit['gap_mm']:.2f} mm")


def make_case(layout, base, move, transfer, number, cubes, *, home_sample=None):
    path = asdict(transfer)
    case = dict(part=number, move=deepcopy(move), color=move["color"], site=move["site"],
                layer=move["layer"], path=path, tcp_xyzw=list(transfer.home.rotation),
                source_m=list(base.point(move["source_center_ots_m"])),
                target_m=list(base.point(move["place_center_ots_m"])),
                base_from_ots=base, cubes=cubes, descent_cubes=cubes)
    if home_sample is not None:
        sample = deepcopy(home_sample)
        if (not isinstance(sample,dict) or not all(type(sample.get(k)) is int and sample[k]>0
                for k in ("seq","guest_ns")) or not math.isfinite(sample["host_receive_perf_s"])):
            raise ValueError("Invalid Home sample provenance")
        case.update(seed_q_rad=sample["q_rad"],seed_tcp_m_xyzw=sample["tcp_base_m_xyzw"],
                    home_joint_sample=sample)
        if "locked_tcp_xyzw" in sample:
            case["locked_tcp_xyzw"] = sample["locked_tcp_xyzw"]
    return case



def _remote_base(layout, base, inventory, move, cube, index, points):
    """Bind seven positives to a measured obstacle, never to a destination support."""
    from .stack9_covered_base import _inside
    site = cube["site"]
    proof = inventory.get("base_reviews", {}).get(site)
    track = inventory["tracks"][index]
    rules = ColumnRules(layout)
    if (not proof or site == move["site"] or cube["is_source"] or cube["color"] != "red"
            or cube["layer"] != 1 or proof["slot"] != track["object_id"]
            or proof["xyz_mm"] != track["xyz_mm"] or len(points) != 7
            or not proof["report"]["done_at_s"] < points[0]["observed_at_s"]
            or not all(a["observed_at_s"] < b["observed_at_s"] for a,b in zip(points,points[1:]))
            or not all(_inside(rules, p["xyz_mm"], proof["xyz_mm"]) for p in points)):
        raise ValueError("Inconsistent remote red obstacle evidence")
    cube.update(visible=False, reviewed_remote_base=True,
                additional_observations=[dict(p, center_m=list(base.point([v/1000 for v in p["xyz_mm"]])))
                                         for p in points])


def preview(layout, base, inventory, move, transfer, *, include_preview=False):
    """Initial camera-only check. The actual transfer is rebuilt at dispatch."""
    observed = dict(inventory, last_exposure_s=inventory["observed_at_s"])
    cubes = snapshot_cubes(layout, base, move, observed, "inventory")
    for index,(cube, track) in enumerate(zip(cubes, inventory["tracks"])):
        cube["observed_at_s"] = track.get("measured_at_s", inventory["observed_at_s"])
        if (move["color"] == "green" and move["layer"] == 2 and cube["color"] == "red"
                and cube["site"] in inventory.get("base_reviews", {})):
            points = inventory.get("covered_base_observations", {}).get(cube["site"], ())
            _remote_base(layout, base, inventory, move, cube, index, points)
    return forecast_case(make_case(layout, base, move, transfer, 1, cubes), layout,
                         include_preview=include_preview)


def _window(layout, inventory, evidence, tolerance, now):
    """Bind rolling detections to locations, independent of temporary IDs."""
    samples = evidence["window_observations"]
    stamps = [s["observed_at_s"] for s in samples]
    if (len(stamps) != evidence["required_cohorts"] or len(stamps) != 7
            or evidence["stable_cohorts"] != len(stamps)
            or not all(a < b for a,b in zip(stamps,stamps[1:]))
            or stamps[-1] != evidence["last_exposure_s"]
            or not stamps[-1] <= now <= stamps[0]+evidence["max_age_ms"]*.001):
        raise ValueError("Stale or incomplete Digital Twin input window")
    require_inventory(layout, inventory["tracks"], key="object_id")
    if (inventory.get("base_reviews") and evidence.get("source_color") == "green"
            and set(inventory["base_reviews"]) != set(evidence.get("covered_base_observations", {}))):
        raise ValueError("Missing named red obstacle evidence for green transfer")
    if any(k in evidence for k in ("role_observations","covered_base_observations","covered_middle_observations")):
        from .stack9_incremental import _covered_layers
        logical, extra, middle = _covered_layers(layout,inventory,samples,
            transfer_site=evidence.get("site") if evidence.get("source_color")=="blue"
                          and evidence.get("layer")==3 else None)
        remote_green = (evidence.get("source_color") == "green" and evidence.get("layer") == 2
                        and not middle and evidence.get("site") not in extra
                        and all(s in inventory.get("base_reviews", {}) and len(points) == 7
                                for s,points in extra.items()))
        if (not extra or logical!=evidence.get("role_observations")
                or extra!=evidence.get("covered_base_observations")
                or middle!=evidence.get("covered_middle_observations",{})
                or (middle and evidence.get("site") in middle)
                or not (remote_green or (evidence.get("source_color")=="blue" and evidence.get("layer")==3))):
            raise ValueError("Unbound covered-base window")
        _bind(inventory,samples,layout["cube_side_m"]*500)
        samples = logical
    return _bind(inventory,samples,tolerance)


class UnboundObservation(ValueError):
    """A positive measurement cannot be assigned to one known obstacle."""

    def __init__(self, item, stamp):
        super().__init__("Unresolved positive observation in twin obstacle map")
        self.observation = dict(region="unbound", observed_at_s=stamp, color=item["color"],
                                object_id=item["object_id"], xyz_mm=list(item["xyz_mm"]))


def _bind(inventory,samples,tolerance):
    bound = []
    for sample in samples:
        frame = {}
        ids = set()
        for item in sample["tracks"]:
            matches = [j for j,ref in enumerate(inventory["tracks"]) if ref["color"]==item["color"]
                       and math.dist(ref["xyz_mm"], item["xyz_mm"])<=tolerance]
            if (item["object_id"] in ids or not all(map(math.isfinite, item["xyz_mm"]))
                    or item["color"] not in ("red", "green", "blue")):
                raise ValueError("Invalid or duplicate camera observation in twin obstacle map")
            if len(matches)!=1 or matches[0] in frame:
                raise UnboundObservation(item, sample["observed_at_s"])
            ids.add(item["object_id"])
            frame[matches[0]] = item
        bound.append(frame)
    return bound


def current_cubes(layout, base, inventory, move, evidence, checkpoint, now, prior=None):
    """Use the last positive measurement even if another camera has since lost it.

    A prior is only a remembered obstacle. It cannot authorize picking or
    replace the local Stack9 source, support and clearance predicates.
    """
    # Same association radius as the twin archive. This only binds positive
    # obstacles for collision screening. The independent local 9 mm checks
    # still decide whether a source or support is usable.
    tolerance = layout["cube_side_m"]*500
    if (inventory.get("base_reviews") and move["color"] == "green" and
            (evidence.get("source_color"), evidence.get("site"), evidence.get("layer")) !=
            ("green", move["site"], 2)):
        raise ValueError("Wrong transfer in reviewed green obstacle evidence")
    bound = _window(layout,inventory,evidence,tolerance,now)
    key = prediction_key(move)
    if key:
        check_support(layout,move,bound,evidence=evidence)
    selected = []
    for j,ref in enumerate(inventory["tracks"]):
        old = (prior or {}).get(j,ref)
        found = next((i for i in reversed(range(len(bound))) if j in bound[i]),None)
        if found is None:
            item = dict(old,object_id=f"held:{j}",measured_at_s=old.get("measured_at_s",inventory["observed_at_s"]))
        else:
            stamp = evidence["window_observations"][found]["observed_at_s"]
            item = dict(bound[found][j],measured_at_s=stamp)
            if j not in bound[-1]:
                item["object_id"] = f"held:{j}"
        selected.append(item)
    cubes = snapshot_cubes(layout,base,move,dict(evidence,tracks=selected),checkpoint)
    remote_indices = []
    for field, level, color in (("covered_base_observations",1,"red"),
                                ("covered_middle_observations",2,"green")):
        for site,points in evidence.get(field,{}).items():
            index, = [j for j,c in enumerate(cubes) if c["site"]==site and c["layer"]==level]
            if (cubes[index]["color"]!=color or cubes[index]["is_source"]
                    or (level==2 and site==move["site"])
                    or selected[index]["xyz_mm"]!=inventory["tracks"][index]["xyz_mm"]):
                raise ValueError("Reviewed layer changed before collision prediction")
            if move["layer"] == 2:
                _remote_base(layout, base, inventory, move, cubes[index], index, points)
                remote_indices.append(index)
                continue
            cubes[index]["additional_observations"] = [
                dict(p, center_m=list(base.point([v/1000 for v in p["xyz_mm"]]))) for p in points]
    for j,cube in enumerate(cubes):
        cube["visible"] = j in bound[-1]
        cube["observed_at_s"] = selected[j]["measured_at_s"]
        if (key and move["layer"]==3 and cube["site"]==move["site"] and cube["layer"]==1
                and not cube["visible"]):
            # check_support validated all measured and occluded cohorts.
            cube["confirmed_covered_base"] = (evidence.get("support_memory") or {}).get("used") is True
        if cube["is_source"] and not all(j in frame for frame in bound):
            raise ValueError("Cannot use a historical pick source")
    if remote_indices:
        # The logical role map excludes these positives. Return them to
        # the frozen sweep recheck after the source and support checks.
        raw = _bind(inventory, evidence["window_observations"], tolerance)
        for frame, measured in zip(bound, raw, strict=True):
            for index in remote_indices:
                if index in frame or index not in measured:
                    raise ValueError("Missing or duplicated reviewed obstacle in Home evidence")
                frame[index] = measured[index]
    return cubes, selected, bound


def hold_detail(move, checkpoint, result, part):
    # Do not send a person to move a specific obstacle based on an
    # unverified link trajectory. Keep the full prediction for diagnosis.
    hit={} if result.get("status")=="unknown_ik" else result.get("first") or {}
    blocker=next((x for x in result.get("scene",[]) if hit.get("obstacle")==x["id"]),None)
    return dict(state="HOLD", part=part, checkpoint=checkpoint,
                color=move["color"], site=move["site"], layer=move["layer"],
                source_ots_m=move["source_center_ots_m"], target_ots_m=move["place_center_ots_m"],
                reason=describe(result), prediction=result, obstacle=blocker, person_checked=False,
                motion_authorized=False, entry_authorized=False, auto_resume=False,
                **({"nominal_stack":deepcopy(move["nominal_stack"])} if "nominal_stack" in move else {}))


def _recheck_samples(layout, base, move, result, anchors, sweeps, samples, latest, *, height_consensus=None):
    """Validate every positive seen since submission against the *same* path.

    The 3-D shift bounds loss of separation. Only a stationary obstacle with
    unchanged semantics may fall back to an exact tool-envelope calculation.
    The nominal link sweep must independently cover every shift.
    """
    start = time.perf_counter()
    arm_mm = result["arm"]["min_gap_mm"]["cube"]
    margin_mm = Tool().margin*1000
    if not math.isfinite(arm_mm) or arm_mm <= 0:
        raise ValueError("Invalid arm clearance")
    largest = 0.
    exact = []
    scene = result["scene"]
    pair = []
    reviewed_stamp = None
    key = prediction_key(move)
    if key:
        i = check_support(layout,move,samples.values())
        if i is not None and (scene[i]["site"],scene[i]["layer"],scene[i]["color"]) != (
                move["site"],move["layer"]-1,layout["layers_bottom_to_top"][move["layer"]-2]):
            raise ValueError("Destination support role changed during prediction")
    if move["layer"] == 3:
        rules = ColumnRules(layout)
        for level, color in enumerate(("red","green"),1):
            indices = [i for i,x in enumerate(scene) if x["site"]==move["site"] and x["layer"]==level]
            if len(indices)!=1 or scene[indices[0]]["color"]!=color:
                raise ValueError("Missing or ambiguous destination support")
            pair.append(indices[0])
        target_mm = [v*1000 for v in (predicted_center(layout,move) if key else move["place_center_ots_m"])]
        if height_consensus is not None:
            # Recompute only on the exact seven submitted exposures. No
            # cached base, substituted role or later point can be included.
            stamps = list(samples)[:7]
            if any(i not in samples[t] for t in stamps for i in pair):
                raise ValueError("Missing measured support in height review")
            points = [[samples[t][i]["xyz_mm"] for i in pair] for t in stamps]
            measured = rules.height_consensus(points, stamps)
            if not measured or measured != height_consensus:
                raise ValueError("Inconsistent destination height evidence")
            reviewed_stamp = measured["suspect_exposure_s"]
    for stamp,frame in samples.items():
        if pair:
            red, green = [frame.get(i,anchors[i])["xyz_mm"] for i in pair]
            if ((stamp != reviewed_stamp and not rules.aligned(red, green))
                    or not rules.aligned(green, target_mm) or not rules.bounded(red, target_mm)):
                raise ValueError("Destination support shifted during Digital Twin prediction")
        for i,item in frame.items():
            shift = math.dist(anchors[i]["xyz_mm"],item["xyz_mm"])
            reserve = result["obstacle_reserves_mm"][i]
            if not math.isfinite(shift) or not math.isfinite(reserve) or reserve <= 0:
                raise ValueError("Invalid obstacle clearance or displacement")
            largest = max(largest,shift)
            ref = scene[i]
            changed = shift >= reserve-.001
            # A shift cannot preserve the intentional payload/support
            # exception if the observed object is no longer that support.
            if ref["source"] or changed or i in pair or (ref["site"] == move["site"] and ref["layer"] == move["layer"]-1):
                point = tuple(x/1000 for x in item["xyz_mm"])
                source,site,layer = cube_role(layout,move,item["color"],point)
                # Source membership is defined by the planned pick location.
                # Proximity to another stack gives it no support exception.
                if (item["color"] != ref["color"] or source != ref["source"] or
                        (not source and (site,layer) != (ref["site"],ref["layer"]))):
                    raise ValueError("Obstacle role changed during Digital Twin prediction")
            # The carried centre can move by shift. At release the arm model
            # also pads the endpoints by half the change in that last step.
            arm_shift = 1.5*shift if ref["source"] else shift
            if arm_shift >= arm_mm-.001:
                raise ValueError("Obstacle shift exhausted arm clearance")
            if not changed:
                continue
            if i not in latest:
                raise ValueError("Obstacle crossed forecast clearance then disappeared")
            if ref["source"] or i not in sweeps:
                raise ValueError("Cannot use a static sweep for this obstacle shift")
            hit = sweeps[i].closest(base.point(point))
            exact.append(dict(hit, obstacle=ref["id"], measured_handle=item["object_id"],
                              site=ref["site"],layer=ref["layer"],color=ref["color"],kind="cube",
                              observed_at_s=stamp,center_ots_m=point,shift_mm=shift,
                              initial_reserve_mm=reserve))
    worst = min(exact,key=lambda hit:hit["gap_mm"],default=None)
    review = dict(method="static_sweep" if exact else "displacement_bound",
                  exposures=len(samples),exact_samples=len(exact),margin_mm=margin_mm,
                  min_recomputed_reserve_mm=worst["gap_mm"]-margin_mm if worst else None,
                  closest_recomputed=worst,elapsed_ms=round((time.perf_counter()-start)*1000,3))
    if reviewed_stamp is not None:
        review["height_consensus"] = height_consensus
    if worst and worst["gap_mm"] <= margin_mm:
        # The intervention notice must show the hazardous observation, not
        # the earlier obstacle centre used by the worker.
        observed = [dict(x,center_ots_m=worst["center_ots_m"],visible=True)
                    if x["id"]==worst["obstacle"] else x for x in scene]
        failure = dict(result,blocked=True,status="review_margin" if worst["gap_mm"]>0 else "predicted_overlap",
                       scene=observed,first=worst,recheck=review,reserve_mm=worst["gap_mm"]-margin_mm)
        return largest,review,failure
    return largest,review,None


class HomeObstacleReview:
    """Veto a noisy window before commitment. Never approve a sweep or edit a sample."""
    def __init__(self, transfer, preview):
        self.transfer = transfer
        self.preview = preview
        self.required = {}
        self.after = None

    def inspect(self, task, transfer, anchors, bound):
        """Use the selected path's preview only to anticipate a possible veto.

        A near obstacle which alternates between its known layer and no layer
        must be measured again. Distant cubes need no new visibility test.
        The live measured-joint sweep still checks the entire new window.
        """
        if (task.summary["origin"] != "station_home" or transfer != self.transfer
                or self.preview["blocked"] or self.preview["status"] != CLEAR):
            raise ValueError("Unmatched Home obstacle preview")
        rows = task.check["evidence"]["window_observations"]
        stamps = [row["observed_at_s"] for row in rows]
        move = task.move
        def role(item):
            return cube_role(task.layout, move, item["color"], tuple(x/1000 for x in item["xyz_mm"]))

        # Wait for a disjoint window without resetting the station deadline.
        # Every pass still performs the normal map and source/support checks.
        if self.after is None or stamps[0] > self.after:
            for i, (reference, anchor, scene, reserve) in enumerate(zip(
                    task.inventory["tracks"], anchors, self.preview["scene"],
                    self.preview["obstacle_reserves_mm"], strict=True)):
                if scene["source"] or i in self.required:
                    continue
                # Account for a change of anchor since the selection preview.
                drift = math.dist(anchor["xyz_mm"], [x*1000 for x in scene["center_ots_m"]])
                if not any(i in f and math.dist(f[i]["xyz_mm"], anchor["xyz_mm"]) + drift >= reserve-.001
                           for f in bound):
                    continue
                source, site, layer = expected = role(reference)
                if source or site is None or site == move["site"]:
                    continue
                roles = {role(f[i]) for f in bound if i in f}
                if roles == {expected, (False, None, None)}:
                    self.required[i] = expected
                    self.after = stamps[-1]

        if not self.required:
            return None
        waiting = []
        for i, expected in self.required.items():
            if (stamps[0] <= self.after or any(i not in f or role(f[i]) != expected for f in bound)):
                ref = task.inventory["tracks"][i]
                waiting.append(dict(slot=i, site=expected[1], layer=expected[2], color=ref["color"],
                                    positions_mm=[f[i]["xyz_mm"] if i in f else None for f in bound]))
        if not waiting:
            return None
        names = ", ".join(f"{x['site']} L{x['layer']} {x['color']}" for x in waiting)
        return dict(task.check, valid=False, retry=True,
                    reason=f"Home obstacle role unstable at {names} | Need 7 fresh observations",
                    obstacle_review=dict(after_s=self.after, exposures_s=stamps, waiting=waiting,
                                         motion_authorized=False))


class TwinGate:
    """One prediction per checkpoint on a worker. poll() never waits for that worker."""
    def __init__(self, folder, layout, base, worker, *, clock=time.monotonic, live=False, preview_sink=None):
        self.folder,self.layout,self.base,self.worker = folder,layout,base,worker
        self.clock = clock
        self.tolerance = layout["cube_side_m"]*500
        self.pending = self.hold = None
        self.departure = None
        self.attempt = 0
        self.last_part = 0
        self.latest = {}
        self.samples = {}
        self.failures = 0
        self.live = live
        self.preview_sink = preview_sink
        self.home_sample = self.approach_sample = None
        self.committed = None

    def commit_home(self, task, transfer, *, review=None):
        """Bind exactly one stopped optical decision to the next work segment."""
        if (self.committed is not None or self.hold or self.pending or self.departure or
                task.summary["number"] != self.last_part+1 or task.layout != self.layout or
                any(task.move[k] != getattr(transfer,k) for k in ("object_id","color","site","layer"))):
            raise ValueError("Mismatched or repeated Home task")
        observed = task.check["evidence"]
        # Validate at the actual commit time. The camera and joint clocks are
        # independent. No re-stamping old observations with a later work time.
        cubes, anchors, bound = current_cubes(self.layout, self.base, task.inventory, task.move,
                                             observed, "station_home", self.clock())
        if review is not None:
            retry = review.inspect(task, transfer, anchors, bound)
            if retry is not None:
                return retry
        self.committed = (task, transfer, cubes, anchors, bound)

    def new_work_session(self):
        """Guest sequence numbers restart only across a stopped, verified Home transit."""
        if self.hold or self.pending or self.departure or self.approach_sample:
            raise ValueError("Cannot reopen a work session during a twin check")
        self.home_sample = None

    def observe_home(self, sample):
        """Only called by the overhead operator, synchronously on the control thread."""
        if self.home_sample and (sample["seq"] <= self.home_sample["seq"] or
                                 sample["guest_ns"] <= self.home_sample["guest_ns"]):
            raise ValueError("Out-of-sequence Home joint feedback")
        self.home_sample = deepcopy(sample)

    def _seed(self, phase):
        if not self.live:
            return None
        if phase == "down_to_source":
            # This is a recheck of the SAME approach. At the source the
            # current joint state no longer describes the start of the path.
            if not self.approach_sample:
                raise ValueError("Missing approach Home joint sample")
            return self.approach_sample
        sample = self.home_sample
        if not sample or not 0. <= time.perf_counter()-sample["host_receive_perf_s"] <= .1:
            raise ValueError("No fresh synchronized Home joint sample")
        if phase == "above_source":
            self.approach_sample = sample
        return sample

    def _evaluate(self, inventory, move, transfer, number, evidence, phase, prior, attempt, home_sample=None):
        from .station_init import write_json
        if self.committed is None:
            cubes, slots, _ = current_cubes(self.layout,self.base,inventory,move,evidence,
                                            phase,self.clock(),prior)
        else:
            task, _, original, slots, _ = self.committed
            cubes = [dict(c, origin=phase) for c in original]
        case = make_case(self.layout,self.base,move,transfer,number,cubes,home_sample=home_sample)
        result = forecast_case(case,self.layout,descent=phase=="down_to_source",
                               include_preview=self.preview_sink is not None)
        sweeps = {}
        if not result["blocked"] and result["status"] == CLEAR:
            # Both the anchor and every later observation are bound to
            # the same inventory slot by _bind. Triangle inequality gives
            # the greatest possible shift from the forecast anchor.
            bounds = [(self.tolerance+math.dist(s["xyz_mm"],ref["xyz_mm"]))/1000
                      for s,ref in zip(slots,inventory["tracks"])]
            sweeps = prepare_static_sweeps(case,self.layout,Tool(),result["tool"]["object_gaps_mm"],
                                           bounds,descent=phase=="down_to_source")
        name = f"twin_{number:02d}_{phase}_{attempt:02d}.json"
        write_json(self.folder/name,dict(part=number,checkpoint=phase,move=move,path=case["path"],
                 calibration_id=self.layout["calibration_id"],base_from_ots=asdict(self.base),
                 latest_exposure_s=evidence["last_exposure_s"],cubes=cubes,prediction=result,
                 **({"scene_policy":evidence["scene_policy"]} if "scene_policy" in evidence else {}),
                 home_task=evidence.get("home_task")))
        return result, slots, name, sweeps

    def _display(self, number, move, result):
        # The sink is a nonblocking overwrite slot only, never a network send.
        if self.preview_sink is None:
            return
        try:
            from .twin_preview import empty_preview
            payload = result.get("twin_preview")
            if not payload or payload["status"] != result["status"]:
                payload = empty_preview(move,number)
            self.preview_sink(payload)
        except Exception:
            # Preview data are detached from all motion inputs and decisions.
            pass

    def _refuse(self, check, number, move, phase, result):
        self.hold = hold_detail(move,phase,result,number)
        self._display(number,move,result)
        return dict(check,valid=False,retry=False,reason="TWIN HOLD | "+self.hold["reason"],
                    evidence=dict(check.get("evidence",{}),digital_twin=self.hold))

    def poll(self, check, inventory, move, transfer, number, phase):
        """Use only completed, current results. Invalid measurements never start a move."""
        if self.hold:
            return dict(check,valid=False,retry=False,reason="TWIN HOLD | "+self.hold["reason"])
        try:
            return self._poll(check,inventory,move,transfer,number,phase)
        except Exception as exc:
            return self._refuse(check,number,move,phase,
                dict(status="unknown",blocked=True,detail=f"{type(exc).__name__}: {exc}",
                     motion_authorized=False,person_checked=False))

    def _poll(self,check,inventory,move,transfer,number,phase):
        locked = self.committed
        if locked:
            task, path, _, _, _ = locked
            if (path != transfer or move != task.move or inventory != task.inventory
                    or number != task.summary["number"]
                    or check.get("evidence", {}).get("home_task") != task.summary):
                raise ValueError("Changed Home task or mismatched motion monitor")
            if task.last_conflict:
                raise ValueError(check["reason"])
        elif check.get("evidence", {}).get("home_task"):
            raise ValueError("No active Home task")
        descent = phase=="down_to_source"
        if descent or phase=="above_source":
            if not self.departure or self.departure[:3] != (number,transfer,move):
                raise ValueError("No matching departure forecast")
            if descent != (self.departure[3]=="above_source"):
                raise ValueError("Missing or repeated horizontal approach check")
        elif (phase != ("power" if number==1 else "before_stack_next")
              or self.departure or number!=self.last_part+1):
            raise ValueError("Unexpected twin checkpoint")
        now = self.clock()
        e=check.get("evidence",{})
        # A committed Home snapshot is immutable through the descent sweep.
        # The seed for that remaining path is the measured approach seed.
        frozen = locked is not None
        if frozen:
            if (not check["valid"] or e.get("scope") != "home_task_frozen"
                    or e.get("scene_policy") != "home_to_home"
                    or e.get("checkpoint") != phase
                    or e.get("last_exposure_s") != task.summary["exposure_s"]
                    or not task.summary["committed_at_s"] <= e["checked_at_s"] <= now
                    or any(k in e for k in ("tracks", "window_observations", "unassigned_obstacles"))
                    or self.latest):
                raise ValueError("Unexpected camera input or changed Home decision during the transfer")
            observations, frames = (), ()
        else:
            observations = e.get("window_observations", [])
            frames = (_window(self.layout,inventory,e,self.tolerance,now) if check["valid"]
                      else _bind(inventory,observations,self.tolerance))
        # Other workflows continue to monitor their own live windows.
        for row,frame in zip(observations,frames):
            stamp=row["observed_at_s"]
            for i,item in frame.items():
                if i not in self.latest or stamp>=self.latest[i]["measured_at_s"]:
                    self.latest[i]=dict(item,measured_at_s=stamp)
            if self.pending:
                old = self.samples.get(stamp)
                if old is not None and (old.keys()!=frame.keys() or any(
                        math.dist(old[i]["xyz_mm"],item["xyz_mm"]) != 0 for i,item in frame.items())):
                    raise ValueError("Inconsistent observation for one exposure")
                if old is None:
                    self.samples[stamp]=deepcopy(frame)
        if self.pending:
            future,key,issued,age_limit,submitted,heights = self.pending
            if key != (number,phase,transfer,move):
                raise ValueError("Twin task changed during prediction")
            if not future.done() and now-submitted>2.:
                raise ValueError("Digital Twin worker timeout")
            if future.done():
                result,anchors,name,sweeps = future.result()
                if result["blocked"] or result["status"]!=CLEAR:
                    return self._refuse(check,number,move,phase,dict(result,report=name))
                last_frame = locked[4][-1] if frozen else (frames[-1] if frames else {})
                shift,review,failure = _recheck_samples(self.layout,self.base,move,result,anchors,sweeps,
                                                         self.samples,last_frame,height_consensus=heights)
                if failure:
                    if self.preview_sink is not None and result.get("twin_preview"):
                        try:
                            from .twin_preview import rechecked
                            failure["twin_preview"] = rechecked(result["twin_preview"],failure)
                        except Exception:
                            failure.pop("twin_preview",None)
                    return self._refuse(check,number,move,phase,dict(failure,report=name))
                if not check["valid"]:
                    self.pending=None
                    self.samples.clear()
                    return check
                if e["last_exposure_s"]>=issued and self.clock()<=age_limit:
                    self.pending = None
                    self.attempt = 0
                    self.failures = 0
                    self.samples.clear()
                    if descent:
                        self.departure = None
                        self.committed = None
                        self.approach_sample = None
                        self.home_sample = None
                        self.latest.clear()
                        self.last_part = number
                    else:
                        self.departure = (number,transfer,deepcopy(move),phase)
                    if phase in ("power","before_stack_next"):
                        self._display(number,move,result)
                    record = dict(status=CLEAR,checkpoint=phase,report=name,person_checked=False,
                                  forecast_exposure_s=issued,observed_shift_mm=round(shift,3),recheck=review,
                                  reserve_mm=result["reserve_mm"],elapsed_ms=result["elapsed_ms"])
                    return dict(check,evidence=dict(e,digital_twin=record))
                self.pending = None
                self.failures+=1
                if self.failures>=3:
                    raise ValueError("No fresh stable clearance after three predictions")
        if not check["valid"]:
            return check
        if self.pending is None:
            self.attempt+=1
            self.samples={}
            heights=e.get("height_consensus")
            if locked:
                original=task.check["evidence"]
                heights=original.get("height_consensus")
                self.samples.update({row["observed_at_s"]:frame for row,frame in
                                     zip(original["window_observations"],locked[4])})
            self.samples.update(deepcopy({row["observed_at_s"]:frame for row,frame in zip(observations,frames)}))
            future = self.worker.submit(self._evaluate,deepcopy(inventory),deepcopy(move),transfer,
                                         number,deepcopy(e),phase,deepcopy(self.latest),
                                         self.attempt, self._seed(phase))
            # Home freshness was verified when the arm left. Limit the time
            # spent solving from current joint feedback, not the age of Home.
            deadline = (now + task.check["evidence"]["max_age_ms"]*.001 if frozen else
                        observations[0]["observed_at_s"] + e["max_age_ms"]*.001)
            self.pending = (future,(number,phase,transfer,deepcopy(move)),e["last_exposure_s"],
                            deadline,now,deepcopy(heights))
        return dict(check,valid=False,retry=True,reason="Digital Twin checking planned sweep")
