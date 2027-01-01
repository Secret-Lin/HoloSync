"""Stack9 task policy for the shared color-sort backend.

Only the trusted local coordinator writes observations or confirms a stopped
task. The session publishes decisions, never poses for control or permissions.
"""
from copy import deepcopy
import json
import math
from pathlib import Path
from threading import RLock
from uuid import uuid4

import numpy as np

from .color_sort import ColorSortBoard, ColorSortError
from .rgb_stack9 import COLORS
from .stack9_column import ColumnRules
from .stack9_operator import current_operator
from .stack9_completion import valid_receipts
from .station_init import write_json


def require_named_report(request, report, cutoff):
    """A camera witness can use only the shared answer to this exact prompt."""
    if not isinstance(request,dict) or not isinstance(report,dict):
        raise ColorSortError("Missing named confirmation")
    question = (report or {}).get("question") or {}
    scope = request.get("scope")
    sites = [item["site"] for item in request.get("items",())]
    numbers = cutoff,report.get("evidence"),report.get("threshold")
    if (scope not in ("measured_layer","covered_base","collaboration_turn")
            or question.get("scope") != scope or question.get(scope) != request
            or not question.get("session_id") or not question.get("revision")
            or question.get("sites") != sites or not report.get("reporters")
            or not all(type(v) in (float,int) and math.isfinite(v) for v in numbers)
            or not report["evidence"] >= report["threshold"] > 0
            or report.get("done_at_s") != cutoff
            or any(not item.get("observed_at_s",-math.inf) < cutoff for item in request.get("items",()))
            or any(record.get(k) is not False for record in (question,report)
                   for k in ("entry_authorized","motion_authorized"))):
        raise ColorSortError("Missing or stale named confirmation for the displayed stack")


def covered_base_item(request, sites):
    """The operator sees one measured support and its green layer, never a pick instruction."""
    items = request.get("items")
    if (request.get("scope") != "covered_base" or request.get("site") not in sites
            or request.get("motion_authorized") is not False or request.get("entry_authorized") is not False
            or not isinstance(items, list) or len(items) != 1 or not isinstance(items[0], dict)):
        raise ColorSortError("Expected one named, stopped red/green review")
    item, = items
    if (item.get("site") != request["site"] or item.get("color") != "red"
            or type(item.get("layer")) is not int or item["layer"] != 1):
        raise ColorSortError("Expected the named bottom red")
    for key in ("xyz_mm", "upper_mm"):
        xyz = item.get(key)
        if (not isinstance(xyz, (tuple, list)) or len(xyz) != 3
                or not all(type(x) in (int, float) and math.isfinite(x) for x in xyz)):
            raise ColorSortError("Expected finite red and green positions")
    if "observed_at_s" in item and (type(item["observed_at_s"]) not in (int, float)
                                    or not math.isfinite(item["observed_at_s"])):
        raise ColorSortError("Expected a finite observation time")
    return item


class Stack9Board(ColorSortBoard):
    """Consume verified station evidence at step boundaries, without re-fusing it."""

    def __init__(self, layout, *, threshold=.7):
        self.sites = tuple(s["id"] for s in layout["sites"])
        if (len(self.sites) not in (3,4) or len(set(self.sites)) != len(self.sites)
                or tuple(layout["layers_bottom_to_top"]) != COLORS or type(threshold) not in (int,float)
                or not 0 < threshold <= 1):
            raise ColorSortError("Invalid stack task or evidence threshold")
        self.COLORS = dict.fromkeys(COLORS,len(self.sites))
        super().__init__(cube_size=layout["cube_side_m"], frame_id=layout["frame"],
                         manual_fail_threshold=threshold)
        self.layout = deepcopy(layout)
        self._guard = RLock()
        self._question = None
        self._active_step = None
        self._task = dict(status="INITIALIZING", verification=None, camera_consensus=None,
                          calibration_id=layout["calibration_id"], order=list(COLORS),
                          site_prefix_layers=dict.fromkeys(self.sites,0), stack_states={},
                          held_conflicts=[], step=None, reason=None, motion_authorized=False,
                          entry_authorized=False)
        self._fusion_audit["mode"] = "stack9_task_events"

    def _observe(self, inventory):
        """Keep the last actual measurement time and handle even for occluded slots."""
        if inventory.get("layer_reviews") or self._task.get("layer_reviews"):
            from .stack9_reviewed_layout import reviewed_layout
            receipts = inventory.get("layer_reviews",{})
            self.layout = reviewed_layout(self.layout,receipts)
            self._task["layer_reviews"] = deepcopy(receipts)
        self.tracks = {}
        self._last_consumed_capture = inventory.get("observed_at_s")
        for track in inventory.get("tracks", ()):
            stamp = track.get("measured_at_s", inventory.get("observed_at_s"))
            if stamp is None:
                continue
            if self._last_consumed_capture is None or stamp > self._last_consumed_capture:
                self._last_consumed_capture = stamp
            ident = track["object_id"]
            point = [float(x)/1000 for x in track["xyz_mm"]]
            self.tracks[ident] = dict(object_id=ident, color=track["color"],
                position=point, world_position=point, last_seen=stamp,
                measured_handle=track.get("measured_handle"), evidence=track.get("evidence","measured"),
                visible=track.get("visible",True), status="available")
        self._task["reviewed_sites"] = sorted(valid_receipts(self.layout, inventory))
        self._task["observed_at_s"] = self._last_consumed_capture

    def _derive_progress(self, depths=None):
        # A semantic receipt can describe a stack despite occlusion. The camera
        # coordinates, visibility, handles and measurement times remain unchanged.
        rules = ColumnRules(self.layout)
        confirmed = self._task.get("reviewed_sites", ())
        levels = {}
        for spec in self.layout["sites"]:
            site = spec["id"]
            origin = np.asarray(spec["surface_center_xyz"])*1000
            positions = []
            for level, color in enumerate(COLORS):
                matches = [(t, np.asarray(t["position"])*1000) for t in self.tracks.values()
                           if rules.candidate(np.asarray(t["position"])*1000-origin,level,site)]
                if (len(matches)!=1 or matches[0][0]["color"] != color
                        or not rules.chain(positions+[matches[0][1]])):
                    break
                positions.append(matches[0][1])
                matches[0][0]["status"] = "succeed"
            levels[site] = (3 if site in confirmed else
                            (depths or {}).get(site,len(positions)))
        if any(type(k) is not int or not 0 <= k <= 3 for k in levels.values()):
            raise ColorSortError("Invalid layer progress")
        self._task["site_prefix_layers"] = levels
        self._task["stack_states"] = {
            name: ("HUMAN_CONFIRMED" if name in confirmed else "OBSERVED" if n==3
                   else "PARTIAL" if n else "EMPTY") for name,n in levels.items()}

    def _counts(self):
        levels = self._task["site_prefix_layers"]
        return {c:sum(n>i for n in levels.values()) for i,c in enumerate(COLORS)}

    def _step_status(self,status,step):
        """Use the existing client operations list. A task verdict alone never credits a pick."""
        if self._active_step:
            operation = self.operations[self._active_step]
            if status == "VERIFYING":
                operation["status"] = "awaiting_review"
                return
            placed = (status == "PLACED" and step and
                      (step["site"],step["layer"]) == (operation["target"],operation["layer"]))
            operation.update(status="succeeded" if placed else "cancelled",ended_at_s=self.clock())
            self._active_step = None
            for track in self.tracks.values():
                if track["status"] == "processing":
                    track["status"] = "available"
        if step and status == "PROCESSING":
            self._current_counts = self._counts()
            op = super().start_operation("rizon4",step["color"])
            self._active_step = op["operation_id"]
            self.operations[self._active_step].update(
                target=step["site"],layer=step["layer"],object_id=step["object_id"],
                note=f"Rizon 4 | {step['color']} -> {step['site']} L{step['layer']}")
            if step["object_id"] in self.tracks:
                self.tracks[step["object_id"]]["status"] = "processing"

    def update_task(self,status,*,inventory=None,depths=None,move=None,holds=None,reason=None,review=None,
                    disturbances=None):
        with self._guard:
            if self._task["status"] in {"COMPLETE","STOPPED","CANCELLED","MANUAL_REPORTED"}:
                raise ColorSortError("Terminal stack task cannot be reopened")
            if status not in {"OBSERVING","READY","PROCESSING","VERIFYING","PLACED","AWAITING_REVIEW",
                              "HUMAN_TAKEOVER","MANUAL_REPORTED","STOPPED","CANCELLED"}:
                raise ColorSortError("Unknown nonterminal stack state")
            if disturbances and (status!="VERIFYING" or inventory is None or move or depths or review
                                 or any(event.get("motion_authorized") is not False
                                        for event in disturbances)):
                raise ColorSortError("Scene changes require a stopped observation and no command")
            if review and review.get("scope")=="covered_base":
                covered_base_item(review, self.sites)
            self._question = None
            self._task.pop("confirmation",None)
            self._task.pop("human_evidence",None)
            if review:
                if status!="HUMAN_TAKEOVER" or review["scope"]=="whole_task":
                    raise ColorSortError("Invalid scoped review")
                self._task["confirmation"] = dict(scope=review["scope"],
                    sites=[item["site"] for item in review.get("items",())],
                    session_id=self.session_id, revision=self.revision+1,
                    motion_authorized=False,entry_authorized=False)
                if review["scope"]=="measured_layer":
                    item, = review["items"]
                    if not move or any(item[k] != move[k] for k in ("site","layer","color")):
                        raise ColorSortError("Layer question differs from the pending move")
                    self._task["confirmation"]["measured_layer"] = deepcopy(review)
                if review["scope"]=="collaboration_turn":
                    # The same four sites can be queried for three different
                    # actions. Bind the actual question, not just site names.
                    self._task["confirmation"]["collaboration_turn"] = deepcopy(review)
                if review["scope"]=="external_obstacle":
                    self._task["confirmation"]["external_obstacle"] = deepcopy(review)
                if review["scope"]=="covered_base":
                    self._task["confirmation"]["covered_base"] = deepcopy(review)
            if inventory is not None:
                self._observe(inventory)
            if inventory is not None or depths is not None:
                self._derive_progress(depths)
            if disturbances:
                self._task["last_disturbances"] = deepcopy(disturbances)
                self._task["disturbance_revision"] = self.revision + 1
            repairs = {(it["site"],it["layer"]) for it in self._task.get("requeued_layers",())}
            for event in disturbances or ():
                if event["kind"]=="stack_disturbed":
                    repairs.update((event["site"],layer)
                                   for layer in range(event["to_depth"]+1,event["from_depth"]+1))
            if repairs:
                # Expose only the missing goal layers. The planner chooses the
                # next feasible one by colour and measured geometry, never ID.
                self._task["requeued_layers"] = [
                    dict(site=site,layer=layer,color=COLORS[layer-1])
                    for site,layer in sorted(repairs) if self._task["site_prefix_layers"][site]<layer]
            if holds is not None:
                self._task["held_conflicts"] = deepcopy(holds)
            step = ({k:move.get(k) for k in ("site","layer","color","object_id")} if move else None)
            previous_revision = self.revision
            self._step_status(status,step)
            self._task.update(status=status,step=step,reason=reason)
            # start_operation already advances the shared revision.
            if self.revision == previous_revision:
                self.revision += 1

    def report_named(self, request, *, done_at_s, actor="station-console"):
        """A scoped report enters the shared gate, then awaits the original station checks."""
        with self._guard:
            question = self._task.get("confirmation")
            if request.get("scope") == "covered_base":
                item = covered_base_item(request, self.sites)
                if type(done_at_s) not in (int, float) or done_at_s <= item.get("observed_at_s", -math.inf):
                    raise ColorSortError("Confirmation must follow the displayed red/green observation")
            if (not question or self._task["status"]!="HUMAN_TAKEOVER" or self._question
                    or request["scope"]!=question["scope"] or question["revision"]!=self.revision
                    or [item["site"] for item in request["items"]]!=question["sites"]
                    or (request["scope"]=="measured_layer" and request!=question["measured_layer"])
                    or (request["scope"]=="collaboration_turn" and request!=question["collaboration_turn"])
                    or (request["scope"]=="external_obstacle" and request!=question["external_obstacle"])
                    or (request["scope"]=="covered_base" and request!=question["covered_base"])
                    or not math.isfinite(done_at_s)):
                raise ColorSortError("Unexpected task evidence")
            subject = (question["scope"],self.session_id,self.revision)
            score = self._record_manual_evidence(subject,actor,1.)
            self._task["last_report"] = dict(question=self._task.pop("confirmation"),
                reporters=deepcopy(self.manual_evidence[subject]), done_at_s=done_at_s,
                evidence=score, threshold=self.manual_fail_threshold,
                motion_authorized=False, entry_authorized=False)
            self._task.update(status="VERIFYING",reason=None)
            self.revision += 1
            return score >= self.manual_fail_threshold

    def _complete(self, verification, *, stacks=None, evidence=None):
        self._step_status("COMPLETE",None)
        self._question = None
        self._task.pop("confirmation",None)
        self._task.update(status="COMPLETE", verification=verification, step=None,
                          requeued_layers=[],
                          camera_consensus=verification=="CAMERA_CONFIRMED",
                          site_prefix_layers=dict.fromkeys(self.sites,3),
                          stack_states=deepcopy(stacks or dict.fromkeys(self.sites,verification)),
                          human_evidence=evidence)
        self.revision += 1

    def finish_verified(self, *, stacks=None):
        """Only for an existing successful full-scene verdict, never an action receipt."""
        with self._guard:
            if self._task["status"] in {"COMPLETE","STOPPED","CANCELLED","MANUAL_REPORTED"}:
                raise ColorSortError("Duplicate stack verdict")
            if stacks is not None and (set(stacks)!=set(self.sites) or
                    not set(stacks.values()) <= {"CAMERA_CONFIRMED","HUMAN_CONFIRMED"}):
                raise ColorSortError("Incomplete site verification")
            self._complete("OPERATOR_AND_CAMERA" if stacks else "CAMERA_CONFIRMED",stacks=stacks)

    def ask_whole_task(self, *, now):
        with self._guard:
            if (self._task["status"] != "HUMAN_TAKEOVER" or self._question is not None
                    or set(self.sites)!={"S1","S2","S3","S4"} or not math.isfinite(now)):
                raise ColorSortError("Whole-task confirmation requires a stopped four-site review")
            self.revision += 1
            self._question = dict(scope="whole_task", sites=list(self.sites), order=list(COLORS),
                session_id=self.session_id, calibration_id=self.layout["calibration_id"],
                prompt_id=uuid4().hex, revision=self.revision, opened_at_s=now,
                motion_authorized=False, entry_authorized=False)
            self._task["confirmation"] = deepcopy(self._question)
            return deepcopy(self._question)

    def confirm_whole_task(self, question, *, actor, confidence, done_at_s):
        """One scoped answer, bound to this run. Never an observation or a motion grant."""
        with self._guard:
            if (self._question is None or question!=self._question
                    or self._task["status"]!="HUMAN_TAKEOVER"
                    or not isinstance(actor,str) or not actor.strip() or actor.strip()!=actor
                    or type(confidence) not in (int,float)
                    or not math.isfinite(done_at_s) or done_at_s <= self._question["opened_at_s"]):
                raise ColorSortError("Missing, stale, or mismatched whole-task confirmation")
            subject = ("whole_task", self.session_id, self._question["prompt_id"])
            score = self._record_manual_evidence(subject,actor,confidence)
            receipt = dict(question=deepcopy(self._question), reporters=deepcopy(self.manual_evidence[subject]),
                           done_at_s=done_at_s,evidence=score,threshold=self.manual_fail_threshold,
                           motion_authorized=False,entry_authorized=False)
            if score < self.manual_fail_threshold:
                self._task["human_evidence"] = receipt
                self.revision += 1
                return False
            self._complete("HUMAN_CONFIRMED",evidence=receipt)
            return True

    def poll(self):
        # Camera aging runs in the perception process. The shared task is
        # driven exclusively by station events, including explicit stops.
        return self.snapshot()

    def snapshot(self):
        with self._guard:
            snapshot = super().snapshot()
            task = deepcopy(self._task)
            levels = task["site_prefix_layers"]
            # Counts represent accounted goal slots, not newly observed objects.
            progress = self._counts()
            task["objects"] = [dict(site=s,layer=i+1,color=c,
                status="succeed" if levels[s]>i else
                       "processing" if task["status"]=="PROCESSING" and task["step"]
                       and (task["step"]["site"],task["step"]["layer"])==(s,i+1) else "unconfirmed")
                for s in self.sites for i,c in enumerate(COLORS)]
            snapshot.update(stack9=task,progress=progress,complete=task["status"]=="COMPLETE",
                            scene_fresh=False, observation_scope="task_boundary")
            return snapshot


class Stack9Session:
    """Shared task lifecycle. No network listener unless a bind address was requested."""
    def __init__(self,folder,layout,*,host=None,port=8765,threshold=.7):
        from .stack9_transport import Stack9Transport
        self.root = Path(folder)
        self.board = Stack9Board(layout,threshold=threshold)
        self.operator = current_operator.get()
        self.robot_placements = 0
        self.demo_pause_after = getattr(self.operator,"demo_pause_after",None)
        self.transport = (self.operator.transport(self.board,self.root,host,port)
                          if self.operator else Stack9Transport(self.board,host=host,port=port))

    def __enter__(self):
        self.transport.__enter__()
        try:
            self.update("OBSERVING")
        except BaseException:
            self.transport.__exit__(None,None,None)
            raise
        return self

    def _publish(self):
        snapshot = self.board.snapshot()
        write_json(self.root/"shared-state.json",snapshot,replace=True)
        with (self.root/"shared-events.jsonl").open("a",encoding="utf8") as stream:
            stream.write(json.dumps(snapshot,allow_nan=False,ensure_ascii=False)+"\n")
        self.transport.publish()
        return snapshot

    def update(self,status,**kwargs):
        self.board.update_task(status,**kwargs)
        if status=="PLACED":
            # Count camera-confirmed robot placements across RESUME batches.
            self.robot_placements += 1
        return self._publish()

    def changed(self, inventory, events, holds):
        """A stopped task revision carries advice only. No motion capability."""
        self.update("VERIFYING",inventory=inventory,holds=holds,disturbances=events)
        notify = getattr(self.operator,"disturbance",None)
        if notify:
            for event in events:
                notify(deepcopy(event))

    def ask(self,now):
        question=self.board.ask_whole_task(now=now)
        self._publish()
        return question

    def report(self,request,cutoff):
        actor = self.operator.actor(cutoff) if self.operator else "station-console"
        accepted = self.board.report_named(request,done_at_s=cutoff,actor=actor)
        self._publish()
        if not accepted:
            raise ColorSortError("Insufficient operator evidence")
        if request["scope"] in ("collaboration_turn","covered_base","measured_layer"):
            report = self.board.snapshot()["stack9"]["last_report"]
            require_named_report(request,report,cutoff)
            return report

    def confirm(self,question,cutoff):
        actor = self.operator.actor(cutoff) if self.operator else "station-console"
        accepted=self.board.confirm_whole_task(question,actor=actor,confidence=1.,done_at_s=cutoff)
        snap=self._publish()
        if not accepted:
            raise ColorSortError("Insufficient whole-task evidence")
        return snap

    def verified(self,stacks=None,*,review=None):
        if review:
            stacks = review.get("stack_states")
            if not stacks:
                named = {item["site"] for item in review["items"]}
                if not named or not named.issubset(self.board.sites):
                    raise ColorSortError("Unknown reviewed stack")
                stacks = {s:("HUMAN_CONFIRMED" if s in named else "CAMERA_CONFIRMED")
                          for s in self.board.sites}
        self.board.finish_verified(stacks=stacks)
        return self._publish()

    def __exit__(self,kind,exc,tb):
        try:
            if self.board.snapshot()["stack9"]["status"] not in {"COMPLETE","CANCELLED","STOPPED","MANUAL_REPORTED"}:
                self.update("CANCELLED" if kind is KeyboardInterrupt else "STOPPED",
                            reason=str(exc) if exc else "Session ended without full verification")
        finally:
            self.transport.__exit__(kind,exc,tb)
