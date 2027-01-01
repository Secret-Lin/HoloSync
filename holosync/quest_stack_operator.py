"""Single paired, stopped-boundary operator for the existing Stack9 state machine."""
from contextlib import contextmanager
from collections import deque
import json
import queue
import secrets
import struct
import threading
import time
from pathlib import Path

import numpy as np

from .quest_stack_evidence import cross_check, fixed_cohort, marker_targets, ots_transform, point, task_text


class QuestAudit:
    """Bounded, ordered operator audit, independent of the optional image archive."""

    def __init__(self, root):
        self.path = root/"quest-operator.jsonl"
        self.pending = queue.Queue(maxsize=2048)
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._save, name="quest-audit", daemon=True)
        self.failure = None
        self.dropped = 0

    def __enter__(self):
        self.thread.start()
        return self

    def write(self, row):
        if self.failure or self.done.is_set():
            self.dropped += 1
            return False
        try:
            self.pending.put_nowait(json.dumps(row,allow_nan=False,separators=(",",":"))+"\n")
            return True
        except (queue.Full, TypeError, ValueError):
            self.dropped += 1
            return False

    def _save(self):
        try:
            with self.path.open("a", encoding="utf8", buffering=1) as stream:
                while not self.done.is_set() or not self.pending.empty():
                    try:
                        line = self.pending.get(timeout=.05)
                    except queue.Empty:
                        continue
                    stream.write(line)
        except OSError as exc:
            self.failure = str(exc)

    def __exit__(self, *_):
        self.done.set()
        self.thread.join(timeout=3.)
        if self.thread.is_alive():
            self.failure = "drain timeout"
        if self.dropped or self.failure:
            print(f"Quest audit incomplete | dropped={self.dropped} | {self.failure or 'queue full or invalid data'}",
                  flush=True)


class QuestOperator:
    def __init__(self, layout, cfg, *, quest_host, mode, poses=None, camera_port=5001, telemetry_port=42123,
                 panel_device_id=None, display_poses=None, record_quest=False):
        self.layout, self.mode, self.quest_host = layout, mode, quest_host
        self.record_quest, self.recording = record_quest, None
        if panel_device_id is not None and (poses is not None or mode not in ("LIVE", "CHECK")
                or not isinstance(panel_device_id,str) or not panel_device_id.strip()):
            raise ValueError("A pinned panel device requires local-only RGB-D")
        if display_poses is not None and (not panel_device_id or display_poses.device_id != panel_device_id
                or layout.get("layout_kind") != "surveyed_panels"):
            raise ValueError("The candidate display must match the paired Quest and surveyed station")
        self.panel_device_id = panel_device_id
        self.poses = poses
        self.display_poses = display_poses
        self.check_target = None
        self._display_status = None
        self.ports = dict(camera_port=camera_port,telemetry_port=telemetry_port)
        self.fusion = cfg["fusion"]
        ref = cfg["world_reference"]
        if ref["calibration_id"] != layout["calibration_id"]:
            raise ValueError("Stack9 and camera registration differ")
        self.ots = ots_transform(ref)
        self.workcell = np.linalg.inv(self.ots)
        self.lock = threading.RLock()
        self.peer = self.device = self.board = self.scene = self.root = None
        self.subscribed = self.last_actor = self.response = self.vision = None
        self.evidence = self.prompt_revision = None
        self.paired = False
        self.code = self.token = self.feedback = ""
        self.allowed = ()
        self.review_card, self.move = {}, {}
        self.presenting = False
        self.override = None
        self.preview_fixed = False
        self.show_markers = False  # Explicit sensor diagnostics only.
        self.display_step = None
        self.twin = self.changes = self.demo_pause_after = None
        self.audit = None
        self.tickets = deque(maxlen=32)
        self.sampled_fixed = self.fixed_raw = None

    def enable_twin_preview(self):
        from .quest_twin_overlay import TwinOverlay
        self.twin = TwinOverlay()

    def twin_preview(self, payload):
        # Called from the station thread after gate validation. Never block
        # a motion heartbeat on pose tracking, encoding, logging or network IO.
        step = self.display_step
        if self.twin is not None and step:
            self.twin.running = (step[0], payload) if payload else None

    def disturbance(self, event):
        from .quest_twin_overlay import Changes
        with self.lock:
            if self.changes is None:
                self.changes = Changes()
            self.changes.add(event)
            self.write("disturbance", observation=event)

    def watch(self, scene):
        if self.scene is None and scene.layout["calibration_id"] == self.layout["calibration_id"]:
            self.scene = scene

    def transport(self, board, root, host, port):
        from .quest_stack_transport import QuestTransport
        self.board, self.root = board, Path(root)
        return QuestTransport(self, host, port)

    def write(self, kind, **values):
        # Keep the audit small. No RGB, depth, pairing code or prompt secret is stored here.
        if not self.root:
            return
        if kind=="headset_telemetry":
            if self.recording is not None and self.paired:
                message = values.get("message", {})
                if message.get("device_id")==self.device and message.get("type")=="pose":
                    from .quest_stack_record import POSE_FIELDS
                    self.recording.event("center_eye", received_at_s=values["received_at_s"],
                        sample={k:message[k] for k in POSE_FIELDS if k in message})
            return
        if self.recording is not None and kind in (
                "paired", "disconnect", "accepted", "rejected", "disturbance", "display_tracking",
                "twin_preview", "capture_rejected", "qcam_link"):
            self.recording.event(kind, **values)
        entry = dict(values, event=kind, logged_perf_s=time.perf_counter())
        if self.mode == "PREVIEW":
            entry.update(preview_only=True, mount_status="rejected", control_input=False,
                         mount_calibration_id=self.poses.spec["calibration_id"])
        elif self.display_poses is not None:
            entry.update(candidate_overlay=True, spatial_input=False, mount_status="rejected",
                         mount_calibration_id=self.display_poses.spec["calibration_id"])
        elif self.panel_device_id is not None:
            entry.update(panel_only=True, spatial_input=False)
        audit = self.audit
        if audit is not None and not audit.write(entry):
            self.feedback = "Cannot write Quest log. Check PC."

    def connect(self, socket, device):
        with self.lock:
            if self.peer is not None or socket.remote_address[0]!=self.quest_host:
                raise ValueError("Wrong or occupied Quest connection")
            if not isinstance(device,str) or not device.isascii() or not device.isprintable() or not 1<=len(device)<=64:
                raise ValueError("Invalid Quest ID")
            if self.poses and device != self.poses.device_id:
                raise ValueError("This is not the Quest bound to the OTS mount")
            if self.panel_device_id is not None and device != self.panel_device_id:
                raise ValueError("Quest ID differs from the station panel")
            self.peer, self.device = socket,device
            self.code = f"{secrets.randbelow(1000000):06d}"
            self.paired, self.subscribed, self.response = False,None,None
            self.feedback = ""
            self.write("connect",device=device)

    def disconnect(self, socket):
        with self.lock:
            if self.peer is socket:
                self.write("disconnect",device=self.device)
                self.peer = self.subscribed = self.evidence = self.response = None
                self.code = self.token = ""
                self.paired = False
                self._display_status = None
                if self.twin:
                    self.twin.invalidate()

    def subscribe(self, socket):
        with self.lock:
            if self.peer is not socket:
                raise ValueError("Connection changed")
            if self.subscribed is None:
                self.subscribed = time.perf_counter()

    def connection(self, device):
        with self.lock:
            if self.paired and self.peer is not None and self.device==device and self.subscribed is not None:
                return self.peer,self.subscribed

    def _refresh(self):
        self.tickets.clear()
        self.token = secrets.token_hex(16) if self.allowed and self.paired else ""
        self.expires = time.monotonic()+60.
        self.response = None

    def pair(self, code):
        with self.lock:
            if not self.code or self.paired or self.subscribed is None or not code.isascii() or not secrets.compare_digest(self.code,code):
                return False
            self.code, self.paired = "",True
            self.subscribed = time.perf_counter()
            self._refresh()
            self.write("paired",device=self.device)
            return True

    def review(self, card, guidance):
        hint = card.get("assistance") or {}
        question = card.get("review_request") or {}
        markers = guidance.get("markers") or ()
        category = guidance.get("category")
        # A named recheck takes priority over the previous scan's reason.
        # Its DONE button submits the named checks, never a blind rescan.
        elevated = (not question and category not in ("collaboration_recheck","collision_recheck")
                    and "ELEVATED OBSERVATION | " in str(card.get("reason","")))
        collaboration = category in ("collaboration_demo","collaboration_recheck") and not question and not elevated
        collision = category in ("collision_demo","collision_recheck") and not question and not elevated
        if elevated:
            # Older archived cards offered the cancelled transfer as a fallback.
            # Neither that source nor the destination belongs to this inspection.
            markers = [m for m in markers if m["kind"]=="concern"]
            category = "vision"
        action = guidance.get("manual_task")
        move = action or hint or card.get("selected") or {}
        if not move.get("site") or not move.get("layer") or not move.get("color"):
            move = card.get("selected") or {}
        move = dict(move)
        external = category=="external_obstacle"
        if (question and not action) or collaboration or collision or elevated or external:
            move = {}
        if move.get("source_mm") is not None:
            move["source_center_ots_m"] = [x/1000 for x in move["source_mm"]]
        if move.get("target_mm") is not None:
            move["place_center_ots_m"] = [x/1000 for x in move["target_mm"]]
        hold = card.get("hold") or {}
        if (move and not action and hint and guidance.get("manual_move") and "nominal_stack" in hold
                and all(hold.get(k)==move.get(k) for k in ("site","layer","color"))):
            # The assistance hint has no coordinates for the support. Use the
            # vetoed action, never a previous selection or an inferred site.
            move["nominal_stack"] = hold["nominal_stack"]
            move["place_center_ots_m"] = hold["target_ots_m"]
        stage = next((m["xyz_mm"] for m in markers if m["kind"]=="stage"),None)
        source = next((m["xyz_mm"] for m in markers if m["kind"]=="source"),None)
        if source is not None and move:
            move["source_center_ots_m"] = [x/1000 for x in source]
        sites = question.get("sites") or [item["site"] for item in question.get("items",())]
        named = []
        if question.get("scope")=="covered_base":
            from .stack9_shared import covered_base_item
            item = covered_base_item(question, {s["id"] for s in self.layout["sites"]})
            if action or sites != [item["site"]]:
                raise ValueError("A red/green review cannot include a manual transfer")
            category, move, markers = "covered_base", {}, ()
            source = stage = None
            named.append(dict(site=item["site"], level=1, order="red-green", xyz_mm=list(item["xyz_mm"])))
        if question.get("scope")=="measured_layer":
            item, = question["items"]
            level = item["layer"]
            measured = np.asarray(item["xyz_mm"],dtype=float)
            origin = np.asarray(question["source_mm"],dtype=float)
            if (action or type(level) is not int or not 1 <= level <= 3
                    or self.layout["layers_bottom_to_top"][level-1] != item["color"]
                    or sites != [item["site"]] or item["site"] not in {s["id"] for s in self.layout["sites"]}
                    or any(p.shape != (3,) or not np.isfinite(p).all() for p in (measured,origin))):
                raise ValueError("Expected one named measured layer and an empty-source check")
            order = item["color"]
            if "historical_support_mm" in item:
                if level != 2 or order != "green":
                    raise ValueError("Expected green above a previously verified red")
                order = "red-green"
            named.append(dict(site=item["site"], level=level, order=order, xyz_mm=measured.tolist()))
        for item in question.get("items",()):
            site = item["site"]
            if item.get("missing_layer"):
                named.append(dict(site=site,level=item["missing_layer"],order=item.get("missing_color","")))
            if question.get("scope")=="resume_inventory":
                colors = item["levels"]
                named.append(dict(site=site,level=len(colors),order="-".join(colors)))
            if question.get("scope") in ("completed_stack","release_stack"):
                named.append(dict(site=site,level=3,order="red-green-blue"))
            if question.get("scope") in ("support","support_stack","support_check"):
                named.append(dict(site=site,level=2,order="red-green"))
        if question.get("scope")=="whole_task":
            named = [dict(site=s,level=3,order="red-green-blue") for s in sites]
        manual = bool(source is not None and move.get("site") and
                      (action or guidance.get("manual_move") or category=="manual" and stage is not None))
        overlap = question.get("scope")=="measured_layer" and question.get("source_overlap") is True
        empty = None if overlap or category=="covered_base" else question.get("source_mm")
        if not question and category in ("release_rescan","stack_check"):
            empty = source
        points = []
        if not question and not manual:
            points = [m for m in markers if m["kind"]=="concern" or
                      (category=="vision" and m["kind"]=="source")]
        with self.lock:
            self.move = move
            if self.twin:
                prediction = (card.get("hold") or {}).get("prediction") or {}
                show = prediction.get("blocked") and not (question or elevated or collaboration or external)
                if collision:
                    show = show and guidance.get("show_preview") and category=="collision_demo"
                self.twin.hold = prediction.get("twin_preview") if show else None
            self.review_card = dict(category=category,sites=sites,named=named,manual_move=manual,
                                    allow_all=bool(guidance.get("allow_all")),
                                    elevated=elevated,source_overlap=overlap,
                                    collaboration=guidance if collaboration else None,
                                    external=guidance if external else None,
                                    collision=guidance if collision else None,
                                    relocation=stage if manual else None,empty_source=empty,review_points=points,
                                    site_points=[m["xyz_mm"] for m in markers if m["kind"]=="site"])
            self.feedback = ""

    def ready(self, move):
        with self.lock:
            self.review_card, self.move = {},dict(move)
            self.feedback = ""

    @contextmanager
    def waiting(self, accepted):
        """Called only after the existing stopped checks and local keyboard drain."""
        with self.lock:
            status = self.board.snapshot()["stack9"]["status"]
            allowed = {"READY":{"RESUME","RESUME ONE"}, "HUMAN_TAKEOVER":{"DONE","ALL"}}
            if not accepted or not set(accepted) <= allowed.get(status,set()) or self.allowed:
                raise ValueError("No stopped Stack9 prompt for these actions")
            self.allowed = tuple(accepted)+("CANCEL",)
            self.prompt_revision = self.board.revision
            self._refresh()
            self.presenting = True
        print("Quest | Confirm on the paired panel. After reconnect, enter P followed by its six digits here.",flush=True)
        try:
            yield
        finally:
            with self.lock:
                self.allowed, self.token, self.response = (),"",None
                self.presenting = False

    def _valid(self, socket, cmd):
        return (self.peer is socket and self.paired and self.subscribed is not None
                and any(ticket==cmd.get("object_id") and 0<=time.monotonic()-stamp<=2.0
                        for ticket,stamp in self.tickets)
                and cmd.get("type")=="stack9_command" and cmd.get("decision") in self.allowed
                and self.token and self.token==cmd.get("operation_id") and time.monotonic()<=self.expires
                and cmd.get("color_sort_session_id")==self.board.session_id
                and type(cmd.get("expected_revision")) is int
                and cmd["expected_revision"]==self.prompt_revision==self.board.revision)

    def receive(self, socket, cmd):
        with self.lock:
            if not self._valid(socket,cmd) or self.response:
                self.write("rejected",device=self.device, revision=self.board.revision)
                raise ValueError("Not paired, expired or unavailable. Check current prompt.")
            # A single rendezvous with the PC prompt, never a future action queue.
            receipt = {"received":time.monotonic(),"consumed":False}
            self.response = (socket,dict(cmd),receipt)
            if self.recording is not None:
                self.recording.event("decision_received", decision=cmd["decision"],
                                     request_id=cmd.get("request_id"), revision=self.board.revision)
            return receipt

    def expire(self, receipt):
        with self.lock:
            if self.response and self.response[2] is receipt:
                self._refresh()
            return receipt["consumed"]

    def consume(self):
        with self.lock:
            if not self.response:
                return None
            peer, cmd, receipt = self.response
            stamp = time.monotonic()
            if stamp-receipt["received"]>.5 or not self._valid(peer,cmd):
                self._refresh()
                return None
            self.response, self.token = None,""
            self.allowed = ()
            decision = cmd["decision"]
            self.last_actor = stamp, "quest/"+self.device
            receipt["consumed"] = True
            self.feedback = decision+" received. Checking station."
            self.write("accepted", decision=decision, request_id=cmd.get("request_id"),
                       device=self.device,revision=self.board.revision,cutoff=stamp,
                       color_sort_session_id=self.board.session_id)
            print("Quest | "+decision, flush=True)
            return stamp,decision

    def actor(self, cutoff):
        return self.last_actor[1] if self.last_actor and self.last_actor[0]==cutoff else "station-console"

    def recent(self):
        return tuple(self.scene.recent.copy()) if self.scene is not None else ()

    def fixed_observations(self, host_s, depth_host_s):
        if self.panel_device_id is not None:
            return []
        # Fixed RGB cohorts are in monotonic time. Quest and NatNet use QPC.
        # In Python 3.12 on Windows the two origins can differ by >100 ms.
        before = time.perf_counter()
        mono = time.monotonic()
        after = time.perf_counter()
        offset = .5*(before+after)-mono
        self.sampled_fixed = self.fixed_raw = None
        if after-before > .005:
            return []
        raw = fixed_cohort(self.recent(),self.layout,self.fusion,mono,host_s-offset,depth_host_s-offset)
        if raw is None:
            return []
        self.fixed_raw = raw
        fixed = self.sampled_fixed = dict(raw,observed_at_s=raw["observed_at_s"]+offset,
                                         monotonic_to_perf_s=offset)
        return [dict(object_id=t["object_id"],color=t["color"],
                     fixed_at_s=fixed["observed_at_s"],
                     position=point(self.workcell,np.asarray(t["xyz_mm"])*.001).tolist())
                for t in fixed["tracks"] if t.get("visible",True) and t.get("evidence")!="held_obstacle"]

    def observe(self, row):
        self.evidence = None
        if self.panel_device_id is not None or row is None or not self.connection(row["device_id"]):
            return
        try:
            fixed = self.sampled_fixed
            cohort = [fixed] if fixed is not None and any(t is self.fixed_raw for t in self.recent()) else []
            evidence = cross_check(row,cohort,self.layout,self.ots,self.fusion,time.perf_counter())
            evidence["support"] = row.get("support",[])
            if evidence["fixed_at_s"] is None:
                evidence["support"] = []
            else:
                evidence["monotonic_to_perf_s"] = fixed["monotonic_to_perf_s"]
            self.evidence = evidence
            self.write("cross_check",**evidence)
        except (ValueError, KeyError, TypeError) as exc:
            self.write("unavailable",reason=str(exc))

    def _display_health(self, state, reason=""):
        if self.display_poses is not None and state != self._display_status:
            self._display_status = state
            self.write("display_tracking",state=state,reason=reason[:180])

    def _sensing(self, phase, card, move, step=None):
        view = self.display_poses if self.display_poses is not None else self.poses
        result = dict(targets=[],markers_valid=False,local_world_id="",sensor="Waiting for RGB-D",
                      ots="WAIT" if view else "OFF")
        if self.vision is None or not self.paired:
            return result
        status = self.vision.status()
        result["sensor"] = status["message"][:55]
        if self.display_poses is not None:
            label = "local RGB-D" if status["message"]=="Quest local only / no OTS" else status["message"][:30]
            result["sensor"] = "Approx AR | "+label
        elif self.panel_device_id is not None:
            result["sensor"] = ("Panel | RGB-D local only" if status["message"] == "Quest local only / no OTS"
                                else "Panel | " + status["message"][:38])
            return result
        evidence = self.evidence
        if not view:
            return result
        now = time.perf_counter()
        try:
            transform,world = view.view(self.vision.telemetry,now,self.subscribed)
            if not world or np.shape(transform)!=(4,4) or not np.isfinite(transform).all():
                raise ValueError("Invalid headset display frame")
        except ValueError as exc:
            self._display_health("waiting",str(exc))
            if self.twin:
                self.twin.invalidate()
            return result
        self._display_health("tracked")
        fresh = (status["active"] and evidence and 0<=now-evidence["observed_at_s"]<=.5
                and world==status["world_id"]
                and all(evidence[k]==status.get(k) for k in ("device_id","session_id","world_id","sequence")))
        targets = []
        checked = self.check_target
        if phase=="SENSORS" and self.show_markers and self.mode=="PREVIEW":
            from .quest_stack_preview import preview_targets
            targets = preview_targets(self, transform, evidence if fresh else None)
        elif phase=="CHECK" and self.mode=="CHECK" and self.display_poses and checked:
            targets = marker_targets(self.layout, "READY", {}, checked, transform)
        elif phase=="RUNNING" and self.mode=="LIVE":
            display = self.display_step
            if display and step and all(step.get(k)==display[1].get(k) for k in ("object_id","site","layer","color")):
                targets = marker_targets(self.layout, phase, {}, display[1], transform, action=display[2])
                if targets and "nominal_stack" in display[1] and targets[0]["site"]==display[1]["site"]:
                    result["_predicted_landing"] = True
        elif phase in ("TAKEOVER","READY") or (phase=="SENSORS" and self.show_markers and self.mode=="SENSORS"):
            targets = marker_targets(self.layout, phase, card, move, transform)
        result.update(local_world_id=world,markers_valid=bool(targets),targets=targets,ots="LIVE")
        if self.twin:
            try:
                message = self.twin.message(self, phase, step, world, transform)
                if message:
                    result["twin"] = message
            except (ValueError, KeyError, IndexError, TypeError, ArithmeticError, np.linalg.LinAlgError, struct.error):
                self.twin.invalidate()
        if fresh:
            result["sensor"] = f"3D {status['count']} | Match {evidence['matched']} | Surface {len(evidence['support'])}"
        return result

    def snapshot(self):
        with self.lock:
            snap = self.board.snapshot()
            task = snap["stack9"]
            status = task["status"]
            available = self.paired and self.allowed and self.prompt_revision==snap["revision"]
            if available and time.monotonic()>self.expires:
                self._refresh()
            phase = {"INITIALIZING":"WAIT_START","OBSERVING":"WAIT_START","HUMAN_TAKEOVER":"VERIFYING",
                     "READY":"VERIFYING","PROCESSING":"RUNNING","AWAITING_REVIEW":"VERIFYING",
                     "PLACED":"VERIFYING"}.get(status,status)
            if self.presenting and self.allowed:
                phase = "READY" if "RESUME" in self.allowed else "TAKEOVER"
            move = self.move if self.presenting and self.allowed else {}
            title,detail,step = task_text(task,phase,self.review_card,move,layout=self.layout)
            recheck = phase=="TAKEOVER" and self.review_card.get("category") in (
                "collaboration_recheck","collision_recheck","covered_base")
            if self.panel_device_id is not None and self.display_poses is None and phase=="TAKEOVER" and not recheck:
                detail = "Use the PC image for location. Cancel if unsure. "+detail
            if self.override:
                phase,title,detail = self.override
            elif self.mode=="LIVE" and status=="OBSERVING":
                if self.scene is not None and self.scene.latest is not None:
                    phase,title,detail = "VERIFYING","Home inventory","Stay clear. Checking all 12 cubes. "+str(task.get("reason") or "")
                elif self.root and (self.root/"home"/"states.jsonl").is_file():
                    phase,title,detail = "STARTUP","Home sequence | check PC","Only the PC accepts START. Stay clear of the robot."
            elif self.mode=="DEMO":
                detail = "Practice only. No robot or physical action. "+detail
            if self.mode=="DEMO" and phase=="TAKEOVER" and not task.get("confirmation"):
                title,detail = "Practice | no motion","Try DONE and Confirm, then RESUME or RESUME ONE. No physical action."
            if self.mode=="DEMO" and phase=="RUNNING":
                title = "Simulated S2 placement"
            if phase in ("COMPLETE","CANCELLED","STOPPED","RUNNING"):
                self.feedback = ""
            sensor = self._sensing(phase,self.review_card,move,task.get("step"))
            if sensor.pop("_predicted_landing",False):
                detail += " Arrow shows predicted landing."
            collision = phase=="TAKEOVER" and self.review_card.get("collision")
            # A transient "3 loose positions updated" notice would hide the
            # client's PREDICTED CONTACT / LOW CLEARANCE label for 14 seconds.
            external = phase=="TAKEOVER" and self.review_card.get("external")
            checking_base = phase=="TAKEOVER" and self.review_card.get("category")=="covered_base"
            if self.changes and self.paired and not collision and not external and not checking_base and phase not in ("COMPLETE","CANCELLED","STOPPED"):
                notice = self.changes.message()
                if notice:
                    sensor["notice"] = notice
            if collision and not recheck and not sensor["markers_valid"]:
                detail = ("No AR. Verify stop and isolate before entry. "
                          "Use PC. Only move marked blue to clear spot. "
                          "Keep stacks intact. Withdraw before DONE. "
                          "Move once only. Cancel if unsure. Wait for READY before RESUME.")
            elif self.display_poses is not None and phase=="TAKEOVER" and not recheck:
                detail += " Approximate arrows. Verify against the PC image."
            ticket = secrets.token_hex(12) if available else ""
            if ticket:
                self.tickets.append((ticket,time.monotonic()))
            op = dict(phase=phase,title=title,detail=detail,step=step,
                      ticket=ticket, final_review=(task.get("confirmation") or {}).get("scope")=="whole_task",
                      paired=self.paired,pair_code=self.code,mode=self.mode,feedback=self.feedback,
                      allowed=list(self.allowed) if available else [],prompt_id=self.token if available else "",
                      **sensor)
            snap.update(stack9_operator=op,task_mode="stack9",
                        camera_ingress="quest_qcam" if self.paired else "")
            return snap
