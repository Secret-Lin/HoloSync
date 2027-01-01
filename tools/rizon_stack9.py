"""Camera-only preflight and operator-started Rizon transfers for three or four RGB stacks."""
import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from dataclasses import asdict
from copy import deepcopy
from datetime import datetime
from hashlib import sha256
import json
import multiprocessing as mp
import os
from pathlib import Path
import signal
import sys
import threading
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from holosync.rgb_stack9 import assess_snapshot, load_layout, cube_count, goal_scope, work_surface_offset_m
from holosync.rizon_check_target import read_target
from holosync.rizon_grasp_height import load_grasp_height
from holosync.stack9_camera import configuration, observe
from holosync.stack9_human_review import review_conflict
from holosync.stack9_home_task import HomeTask, optical_evidence, camera_centers_mm
from holosync.stack9_completion import confirmed_goal
from holosync.stack9_incremental import (Inconclusive, ReviewState, conflict_resolved, reconcile, has_named_review,
                                         record_placed, remember_unbound, retain_conflict)
from holosync.stack9_local import evaluate_local, is_placement_review, placement_feedback
from holosync.stack9_pick_plan import plan_stack9
from holosync.stack9_operator import display_transfer, preview_sink
from holosync.stack9_observation_scope import ObservationScope
from holosync.stack9_scope import TransferScope
from holosync.stack9_twin import HomeObstacleReview, UnboundObservation
from holosync.stack9_scene import StationaryScene, load_base_context, match_observed_positions, placement_seen, selection_issue
from holosync.station_init import DEFAULT_STATION, read_json, resolve_file, write_json


LAYOUT = ROOT / "configs/rgb_stack9.station01.json"
LAYOUTS = {"original": LAYOUT,
           "surveyed": ROOT/"configs/rgb_stack12.surveyed.station01.json",
           "qr": ROOT/"configs/rgb_stack12.qr.station01.json",
           "between-tags": ROOT/"configs/rgb_stack12.between_tags.reregistered.station01.json",
           "corners": ROOT/"configs/rgb_stack12.corners.station01.json",
           "outer-centers": ROOT/"configs/rgb_stack12.station01.json",
           "inset": ROOT/"configs/rgb_stack12.inset.station01.json"}


def _assess_exposure(snapshot, layout, cutoff, publish, log, *, scope=None):
    stamp = snapshot.get("observed_at_s")
    if cutoff is not None and (stamp is None or not stamp > cutoff()):
        return
    row = assess_snapshot(layout, snapshot)
    # Keep only the ray and depth decision needed by the stopped-task monitor.
    # TrackLog historically had the evidence, but the live IPC reader did not.
    by_id = {t["object_id"]: t for t in snapshot.get("tracks", ())}
    for item in row.get("tracks", ()):
        raw = by_id[item["object_id"]]
        item.update(optical_evidence(raw))
        if "quality_decision" in item and "fusion_health" in raw:
            item["fusion_health"] = raw["fusion_health"]
    ref = snapshot.get("world_context") or {}
    raw_row=dict(row, observed_at_s=stamp, frame_id=ref.get("frame_id"),
                 calibration_id=ref.get("calibration_id"))
    scoped=(scope or ObservationScope(layout)).apply(raw_row)
    # The source timestamp of a single RGB-D fit can be the depth timestamp.
    # Retain the exact colour exposure for incident capture, off the task path.
    for item in scoped.get("non_task_observations",()):
        if item.get("measurement_source")=="single_rgbd" and not item.get("image_capture_times_s"):
            views = by_id[item["object_id"]].get("camera_observations",{})
            item["image_capture_times_s"] = {
                sid:v["color_capture_at_s"] for sid,v in views.items()
                if v.get("measurement_source")=="single_rgbd" and v.get("color_capture_at_s") is not None}
    publish(scoped)
    if log is not None:
        log.write(snapshot,scoped)


async def _observe_rows(cfg, layout, cohort_log, observer, snapshot, cutoff, ready, stopped):
    """The camera owner writes the detailed logs. Never send RGB/D or graph state to motion."""
    with ExitStack() as files:
        stream = track_log = None
        if cohort_log:
            from holosync.camera_journal import CameraJournal
            from tools.rgb_stack9 import TrackLog
            journal = files.enter_context(CameraJournal(cohort_log))
            stream = journal.status
            track_log = TrackLog(journal.tracks, layout, cfg["frontend"]["mode"])
            print(f"Stack9 vision pid={os.getpid()}", file=stream, flush=True)
        task = asyncio.create_task(observer(cfg, lambda row: snapshot(row, track_log),
                                            cohort_stream=stream, fusion_after=cutoff))
        try:
            ready()
            while not stopped():
                done, _ = await asyncio.wait((task,), timeout=.05)
                if done:
                    await task
                    raise RuntimeError("Vision acquisition ended unexpectedly")
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)


def _vision_worker(tx, stop, boundary, cfg, layout, cohort_log, observer):
    # The console handles Ctrl+C and drains its camera workers cooperatively.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    parent = mp.parent_process()
    cutoff = (lambda: boundary.value) if boundary is not None else None
    with tx:
        def snapshot(row, log):
            _assess_exposure(row,layout,cutoff,lambda report: tx.send(("row", report)),log,scope=scope)

        try:
            scope=ObservationScope(layout)
            if scope.active:
                _ = scope.envelope  # Bind the survey and geometry before the first exposure.
            asyncio.run(_observe_rows(cfg, layout, cohort_log, observer, snapshot, cutoff,
                                      lambda: tx.send(("started", os.getpid())),
                                      lambda: stop.is_set() or not parent.is_alive()))
        except Exception as exc:
            tx.send(("error", f"{type(exc).__name__}: {exc}"))


class CameraFeed:
    """A local, timestamped scene. Live CLI sessions run the producer in a separate process."""
    in_transition = False
    def __init__(self, cfg, layout, *, cohort_log=None, record_only=False, isolated=False,
                 qr_preflight=False):
        self.cfg, self.layout = cfg, layout
        self.observation_scope=ObservationScope(layout)
        if not isolated and self.observation_scope.active:
            _ = self.observation_scope.envelope
        self.cohort_log = cohort_log
        self.fusion_after = float("inf") if record_only else None
        self.supervised_review = False
        self.scene = StationaryScene(layout, max_age_s=cfg["fusion"]["scene_max_age_s"])
        self.changed = threading.Condition()
        self.failure = self.vision_pid = None
        self.started = threading.Event()
        self.ctx = mp.get_context("spawn") if isolated else None
        self.qr_pipes = {}
        self.event_requests = {}
        if qr_preflight:
            if not (isolated and record_only and layout.get("layout_kind") == "dual_qr"):
                raise ValueError("QR preflight requires paused, isolated dual-QR cameras")
            from holosync.stack_qr import reference
            self.qr_codes = reference(layout,cfg["world_reference"])
            self.qr_pipes = {c["sensor_id"]:self.ctx.Pipe() for c in cfg["cameras"]}
            # Keep live IPC endpoints out of the saved, replayable configuration.
            links = {name:pair[1] for name,pair in self.qr_pipes.items()}
            self.cfg = dict(cfg,acquisition=dict(cfg["acquisition"],_qr_startup=(self.qr_codes,links)))
        self.arm_samples = None
        if isolated and cfg.get("frontend",{}).get("parallel_depth"):
            from holosync.cube_arm_evidence import ArmSamples
            self.arm_samples = ArmSamples(self.ctx)
            self.cfg = dict(self.cfg, _arm_samples=self.arm_samples)
        self.stop = self.ctx.Event() if isolated else threading.Event()
        self.boundary = self.ctx.Value("d", self.fusion_after) if isolated and record_only else None
        self.capture_clock = self.ctx.Value("d", -1.) if self.boundary is not None else None
        if self.capture_clock is not None:
            # Private to this process and its vision worker. This is a clock
            # for synchronized camera groups, not a synthetic scene snapshot.
            self.cfg = dict(self.cfg, _stack9_capture_clock=self.capture_clock)
        self.thread = threading.Thread(target=self._run, name="stack9-scene")

    def set_arm_reference(self, base_from_ots):
        if self.arm_samples is not None:
            self.arm_samples.configure(base_from_ots, self.cfg["world_reference"])

    def observe_arm_sample(self, sample):
        if self.arm_samples is not None:
            return self.arm_samples.push(sample)
        return False

    def _publish(self, row):
        with self.changed:
            # Recheck in the consumer. A Home/DONE/RESUME cut can advance while
            # an earlier exposure crosses the pipe. Never re-date that exposure.
            stamp = row["observed_at_s"]
            if self.fusion_after is not None and (stamp is None or not stamp > self.fusion_after):
                return
            first_hit = row.get("obstacle_conflicts") if not getattr(self.scene,"external_veto",None) else None
            self.scene.add(row)
            if first_hit and getattr(self, "event_requests", None):
                from holosync.stack9_event_frames import request_frames
                request_frames(self.event_requests, first_hit[0])
            self.changed.notify_all()

    def _snapshot(self, snapshot, log=None):
        cutoff = (lambda: self.fusion_after) if self.fusion_after is not None else None
        _assess_exposure(snapshot,self.layout,cutoff,self._publish,log,scope=self.observation_scope)

    def _isolated(self):
        # A single ordered pipe also conveys invalidations. A latest-only
        # mailbox could silently skip stale/conflicting evidence.
        rx, tx = self.ctx.Pipe(duplex=False)
        with rx, tx:
            from holosync.stack9_event_frames import install_requests
            cfg = dict(self.cfg, acquisition=dict(self.cfg.get("acquisition",{})))
            self.event_requests = install_requests(cfg, self.ctx)
            worker = self.ctx.Process(name="stack9-vision", target=_vision_worker, daemon=False,
                                      args=(tx, self.stop, self.boundary, cfg, self.layout,
                                            self.cohort_log, observe))
            worker.start()
            tx.close()
            try:
                while True:
                    try:
                        kind, payload = rx.recv()
                    except EOFError:
                        if self.stop.is_set():
                            break
                        raise RuntimeError("Vision worker disconnected") from None
                    if kind == "started":
                        self.vision_pid = payload
                        self.started.set()
                    elif kind == "row":
                        self._publish(payload)
                    else:
                        raise RuntimeError(payload)
            except Exception as exc:
                # Stop accepting cached evidence before waiting for the worker
                # and its camera subprocesses to finish shutting down.
                with self.changed:
                    self.failure = exc
                    self.changed.notify_all()
                raise
            finally:
                self.stop.set()
                rx.close()
                worker.join()
                worker.close()

    def _run(self):
        try:
            if self.ctx is not None:
                self._isolated()
            else:
                boundary = (lambda: self.fusion_after) if self.fusion_after is not None else None
                asyncio.run(_observe_rows(self.cfg, self.layout, self.cohort_log, observe,
                                          self._snapshot, boundary, self.started.set, self.stop.is_set))
        except Exception as exc:
            self.failure = exc
        finally:
            self.started.set()
            with self.changed:
                self.changed.notify_all()

    def __enter__(self):
        self.thread.start()
        try:
            self.started.wait()
            if self.failure:
                raise RuntimeError(f"Camera acquisition stopped: {self.failure}") from self.failure
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        for pair in self.qr_pipes.values():
            for p in pair:
                p.close()

    def verify_qr(self,seconds):
        from holosync.stack_qr import request
        if not self.qr_pipes:
            raise RuntimeError("QR requires live isolated camera workers")
        print("QR preflight | Keep both codes visible to verify the saved S1-S4 layout.",flush=True)
        began = time.monotonic()
        result=request({s:pair[0] for s,pair in self.qr_pipes.items()},self.qr_codes,
                       seconds,lambda:self.failure or not self.thread.is_alive())
        verified = time.monotonic()
        result.update(check_start_monotonic_s=began,
                      fusion_after_monotonic_s=verified if result["valid"] else None)
        if self.cohort_log:
            write_json(self.cohort_log.with_name("qr-verification.json"),result)
        if not result["valid"]:
            raise ValueError(result["reason"])
        self.begin_inventory(verified)
        print("QR A/B OK | Saved S1-S4 layout verified.",flush=True)

    def wait_recording(self, seconds):
        """Wait for one saved JPEG per worker, independently of detections or fusion."""
        folder = Path(self.cfg["acquisition"]["d1_evidence_dir"])
        pending = {c["sensor_id"] for c in self.cfg["cameras"]}
        deadline = time.monotonic() + seconds
        while pending:
            if self.failure or not self.thread.is_alive():
                raise RuntimeError(f"Camera acquisition stopped before Home: {self.failure or 'worker exited'}")
            for sensor in tuple(pending):
                # EvidenceWriter appends a line only after writing its JPEG.
                index = folder / sensor / "frames.jsonl"
                if index.is_file():
                    with index.open(encoding="utf8") as stream:
                        line = stream.readline()
                    if line.endswith("\n"):
                        image = index.parent / json.loads(line)["native_rgb"]
                        if image.is_file() and image.stat().st_size:
                            pending.remove(sensor)
            if pending:
                if time.monotonic() >= deadline:
                    raise RuntimeError("No saved RGB before Home for " + ", ".join(sorted(pending)))
                time.sleep(.05)
        if hasattr(self, "scene") and self.cfg.get("world_reference",{}).get("ots_from_workcell"):
            origins = camera_centers_mm(self.cfg)
            with self.changed:
                self.scene.rgb_origins_mm = origins
                self.scene.rgb_skew_s = self.cfg["acquisition"].get("max_camera_skew_s", 0.)
        print("RGB RECORDING | First image saved by all three cameras before Home.", flush=True)

    def begin_inventory(self, cutoff):
        with self.changed:
            if self.failure or not self.thread.is_alive():
                raise RuntimeError(f"Camera acquisition stopped: {self.failure or 'worker exited'}")
            if self.in_transition:
                raise RuntimeError("Cannot start a new inventory during a committed transfer")
            self.fusion_after = cutoff
            if getattr(self, "boundary", None) is not None:
                self.boundary.value = cutoff

    def external_obstacle(self):
        with self.changed:
            return deepcopy(self.scene.external_veto)

    def stopped_recheck(self,cutoff,*,expected=None):
        with self.changed:
            if self.in_transition:
                raise RuntimeError("No obstacle recheck during a committed transfer")
            if expected is not None and self.scene.external_veto != expected:
                return False
            if self.scene.external_veto and self.scene.external_veto["observed_at_s"] < cutoff:
                self.begin_inventory(cutoff)
                self.scene.stopped_recheck(cutoff)
            return self.scene.external_veto is None

    def begin_transition(self):
        """Keep raw acquisition alive but freeze the scene for one full work cycle."""
        with self.changed:
            if self.scene.external_veto:
                raise RuntimeError(self.scene.external_veto["reason"])
            if self.in_transition or self.boundary is None or not self.camera_alive():
                raise RuntimeError("Missing capture boundary or unavailable camera at Home departure")
            self.scene.clear_operator_support()
            self.fusion_after = self.boundary.value = float("inf")
            self.in_transition = True

    def end_transition(self, cutoff):
        """Reopen fusion after a verified station Home stop or stopped takeover."""
        with self.changed:
            if not self.in_transition:
                return
            self.scene.recent.clear()
            self.scene.exposures.clear()
            self.scene.rows.clear()
            self.scene.latest = None
            self.scene.window_reset = "waiting for new exposures after the stopped transfer"
            self.fusion_after = self.boundary.value = cutoff
            self.in_transition = False

    def stopped_placement_feedback(self, move, after=None):
        """Read-only display snapshot. DONE must still acquire a separate, fresh window."""
        with self.changed:
            rows = tuple(self.scene.recent)
            now = time.monotonic()
            if (self.failure or not self.thread.is_alive() or len(rows) != self.scene.recent.maxlen
                    or (after is not None and rows[0]["observed_at_s"] <= after)
                    or not rows[-1]["observed_at_s"] <= now <= rows[0]["observed_at_s"]+self.scene.max_age_s):
                return None
        return dict(placement_feedback(self.layout,move,rows),
                    first_exposure_s=rows[0]["observed_at_s"],last_exposure_s=rows[-1]["observed_at_s"])

    def stopped_review_scene(self):
        """Read a coherently frozen window while the controller session is closed."""
        with self.changed:
            if self.failure or not self.thread.is_alive():
                return None
            return deepcopy(self.scene)

    def set_operator_support(self, receipt):
        with self.changed:
            self.scene.clear_operator_support()
            if receipt is None:
                return True
            if self.failure or not self.thread.is_alive() or self.in_transition:
                return False
            return self.scene.accept_operator_support(receipt)

    def finish_stopped_placement(self, site):
        """Close only the pending placement. Do not plant a camera support witness."""
        with self.changed:
            self.scene.finish_stopped_placement(site)

    def adopt_reviewed_layout(self, view):
        """Use the measured column for subsequent task checks, never for camera calibration."""
        from holosync.stack9_reviewed_layout import registered_layout
        with self.changed:
            if self.in_transition or registered_layout(view) != registered_layout(self.layout):
                raise ValueError("Cannot change station geometry or update during motion")
            for before,after in zip(self.layout["sites"],view["sites"],strict=True):
                if before["surface_center_xyz"] != after["surface_center_xyz"]:
                    self.scene.invalidate_site(before["id"],"Column reference changed while stopped")
            self.layout = self.scene.layout = view

    def review_window(self, seconds, after, check_stop, geometry, pending, *, last_seen=None):
        """Freeze the same post-key exposures for association and local role checks.

        Keep observing confirmed supports during the pause. Only an actually
        measured placement may clear the pending transfer on the live scene.
        """
        deadline = time.monotonic()+seconds
        issue = "Waiting for seven fresh post-confirmation exposures"
        with self.changed:
            while True:
                check_stop()
                if self.failure or not self.thread.is_alive():
                    raise RuntimeError("Camera acquisition stopped during review")
                if self.scene.external_veto:
                    raise Inconclusive(self.scene.external_veto["reason"])
                now = time.monotonic()
                rows = self.scene.recent
                if (len(rows) == rows.maxlen and after < rows[0]["observed_at_s"]
                        and (last_seen is None or rows[-1]["observed_at_s"] > last_seen)
                        and rows[-1]["observed_at_s"] <= now <= rows[0]["observed_at_s"]+self.scene.max_age_s):
                    if not pending or self.scene.final_stacks(newer_than=after,now=now):
                        return deepcopy(self.scene), None
                    measured, reason = self.scene.intervention_placement(geometry,pending,newer_than=after,now=now)
                    if measured:
                        return deepcopy(self.scene), measured
                    issue = "Unverified release at " + pending["site"] + " | " + reason
                if now >= deadline:
                    raise Inconclusive(issue)
                self.changed.wait(min(.10, deadline-now))

    def current(self, newer_than=None, *, inventory=False, final=False):
        with self.changed:
            if self.failure:
                raise RuntimeError(f"Camera acquisition stopped: {self.failure}") from self.failure
            inspect_scene = self.scene.stationary_inventory if inventory else self.scene.stable
            if final:
                inspect_scene = self.scene.final_stacks
            return inspect_scene(newer_than=newer_than)

    def inspection(self, *, inventory=False):
        with self.changed:
            if self.failure:
                return None, dict(valid=False, retry=False, reason=f"Camera acquisition stopped: {self.failure}")
            return self.scene.inventory_inspection() if inventory else self.scene.inspection()

    def local_inspection(self, geometry, move, *, placed=False, newer_than=None, checkpoint=None,
                         review_inventory=None):
        with self.changed:
            if self.failure:
                return None, dict(valid=False, retry=False, reason=f"Camera acquisition stopped: {self.failure}")
            return self.scene.local_inspection(geometry, move, placed=placed, newer_than=newer_than,
                                               checkpoint=checkpoint,review_inventory=review_inventory)

    def begin_transfer(self, site):
        with self.changed:
            self.scene.invalidate_site(site, "robot transfer pending placement", transfer=True)

    def camera_alive(self):
        if self.in_transition:
            return (not self.failure and self.thread.is_alive() and
                    0 <= time.monotonic()-self.capture_clock.value <= self.scene.max_age_s)
        return not self.failure and self.thread.is_alive() and self.scene.latest is not None and (
            0 <= time.monotonic() - self.scene.last_timestamp <= self.scene.max_age_s)

    def wait_local(self, seconds, geometry, move, *, placed=False, after=None, cancel=None, review_inventory=None):
        deadline = time.monotonic() + seconds
        last_failure = None
        review_since = None
        with self.changed:
            while True:
                row, check = self.local_inspection(geometry, move, placed=placed, newer_than=after,
                           **({"review_inventory":review_inventory} if review_inventory else {}))
                # Keep only the latest failed window. A stale or successful frame
                # racing the stop key must not erase the observed placement issue.
                if row is None and (check.get("evidence") or {}).get("window_observations"):
                    last_failure = check
                if cancel is not None and cancel.is_set():
                    failure = last_failure or (check if row is None else {})
                    return None, dict(failure, valid=False, retry=False,
                                      reason=failure.get("reason", "Camera wait cancelled before confirmation"))
                now = time.monotonic()
                left = deadline - now
                if placed and row is None and self.supervised_review and check["retry"]:
                    # Keep ordinary brief occlusions local. A persistent
                    # positive contradiction must latch a stop, never an
                    # instruction to reach in while AUTO remains armed.
                    if is_placement_review(check["reason"]):
                        if review_since is None:
                            review_since = now
                            print("WAIT VISION | AUTO ACTIVE - KEEP OUT | checking placement", flush=True)
                        if now - review_since >= 2.:
                            return None, dict(check, retry=False, review_requested=True)
                    else:
                        review_since = None
                    if left <= 0:
                        return None, dict(check, retry=False, review_requested=True)
                if placed and row is None and check["retry"] and left <= 0 and self.camera_alive():
                    print("WAIT AT HOME | AUTO ACTIVE - KEEP OUT |", check["reason"], flush=True)
                    deadline = time.monotonic() + seconds
                    left = seconds
                if row is not None or not check["retry"] or left <= 0 or not self.thread.is_alive():
                    return row, check
                self.changed.wait(min(.25, left))

    def wait(self, seconds, *, after=None, predicate=None, cancel=None, check_stop=None, inventory=False, final=False,
             hold=False, completion_inventory=None):
        deadline = time.monotonic() + seconds
        with self.changed:
            while True:
                if check_stop is not None:
                    check_stop()
                if cancel is not None and cancel.is_set():
                    return None
                if self.scene.external_veto:
                    print(self.scene.external_veto["reason"],flush=True)
                    return None
                if inventory:
                    goal = self.current(newer_than=after, final=True)
                    if goal:
                        return goal
                row = self.current(newer_than=after, inventory=inventory, final=final)
                if final and not row and completion_inventory is not None:
                    row = confirmed_goal(self.scene,completion_inventory,after=after,now=time.monotonic())
                if row and (not predicate or predicate(row)):
                    return row
                left = deadline - time.monotonic()
                if left <= 0 and hold and self.camera_alive():
                    print("WAIT AT HOME | AUTO ACTIVE - KEEP OUT |", "Waiting for all RGB stacks." if final else
                          "Awaiting corroborated initial cube positions or stop key.", flush=True)
                    deadline = time.monotonic() + seconds
                    left = seconds
                if left <= 0 or not self.thread.is_alive():
                    return None
                self.changed.wait(min(.25, left))


def check_camera_reference(cfg, layout):
    ref = cfg["world_reference"]
    world = read_json(Path(ref["workcell_registration_report"]))
    if (cfg["frontend"]["mode"] != "rgb_multiview" or cfg["fusion_backend"] != "research"
            or ref["calibration_id"] != layout["calibration_id"]
            or world["source_measurements"].get("ots_reference_id") != layout["world_reference_id"]
            or not np.isclose(cfg["cube_size_m"], layout["cube_side_m"], rtol=0, atol=1e-9)):
        raise ValueError("The live camera layout, cube size or world revision differs")
    if layout.get("layout_kind") == "surveyed_panels":
        from holosync.workcell_registration import measurement_digest
        rig = read_json(Path(cfg["observer_rig_path"]))
        if measurement_digest(rig) != layout["layout_evidence"]["rig_sha256"]:
            raise ValueError("Camera rig differs from the surveyed station")


def _validate_qr_sites(layout):
    """Validate goal sites against the currently selected measured QR registration."""
    from holosync.stack_qr import payload_digest
    evidence = layout["layout_evidence"]["qr_reference"]
    interstice = layout.get("layout_evidence", {}).get("goal_zone", {}).get("kind") == "A-B interstice"
    registered = read_json(LAYOUTS["between-tags" if interstice else "qr"])
    if evidence != registered["layout_evidence"]["qr_reference"]:
        raise ValueError("QR registration superseded or for a different layout. Replay only.")
    reference = evidence.get("path")
    digest = evidence.get("sha256")
    if not isinstance(reference, str) or not isinstance(digest, str):
        raise ValueError("QR registration reference is missing its path or checksum")
    path = Path(reference)
    if not path.is_absolute():
        path = ROOT / path
    try:
        path.resolve().relative_to(ROOT.resolve())
    except ValueError as exc:
        raise ValueError("QR registration must be inside the project") from exc
    if not path.is_file() or sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("QR registration checksum does not match the selected observation")
    codes = read_json(path)["tags"]
    for name in ("A", "B"):
        payload_digest(codes[name])
    previous = load_layout(LAYOUT)
    n = np.asarray(previous["table_normal_xyz"])
    datum = np.asarray(previous["sites"][0]["surface_center_xyz"]) + work_surface_offset_m(layout)*n
    if [s["id"] for s in layout["sites"]] != ["S1","S2","S3","S4"]:
        raise ValueError("Unexpected QR site order")
    if interstice:
        corners_a = np.asarray(codes["A"]["corners_ots_mm"], dtype=float)
        corners_b = np.asarray(codes["B"]["corners_ots_mm"], dtype=float)
        minimum_clearance = float(layout["layout_evidence"]["goal_zone"].get(
            "minimum_centerline_clearance_mm", 15.0))

        def edge_x_at_z(start, end, z):
            if not min(start[2], end[2]) <= z <= max(start[2], end[2]):
                raise ValueError("Stack site lies outside the shared QR edge span")
            return start[0] + (z-start[2])/(end[2]-start[2])*(end[0]-start[0])

        for s in layout["sites"]:
            xyz = np.asarray(s["surface_center_xyz"], dtype=float)*1000
            z = float(s.get("gap_z_mm", -1))
            x = float(s.get("gap_x_mm", np.nan))
            if (s.get("tag_id") != "A-B-gap" or not np.isfinite(x)
                    or not np.isclose(xyz[0], x, atol=.001, rtol=0)
                    or not np.isclose(xyz[2], z, atol=.001, rtol=0)):
                raise ValueError("Stack site is missing its declared QR gap coordinate")
            left = edge_x_at_z(corners_a[2], corners_a[3], z)
            right = edge_x_at_z(corners_b[1], corners_b[0], z)
            clearance = min(xyz[0]-left, right-xyz[0]) - layout["cube_side_m"]*500
            if clearance < minimum_clearance:
                raise ValueError("Cube footprint is too close to a QR code")
            if not left < x < right:
                raise ValueError("Stack site is outside the measured QR interstice")
            expected = np.array([x, 0., z], dtype=float)
            expected[1] = datum[1]*1000 - (
                n[0]*(expected[0]-datum[0]*1000) + n[2]*(z-datum[2]*1000)
            )/n[1]
            if not np.allclose(xyz, expected, rtol=0, atol=1.e-3):
                raise ValueError("Stack goal differs from the registered QR interstice")
        return
    for i, s in enumerate(layout["sites"]):
        tag = "A" if i < 2 else "B"
        u, v = (.15 if i%2==0 else .85), (.8 if i<2 else .2)
        if s.get("tag_id")!=tag or s.get("qr_uv")!=[u,v] or "tag_corner" in s:
            raise ValueError("Unexpected QR anchor or UV")
        weights = np.array([(1-u)*(1-v), u*(1-v), u*v, (1-u)*v])
        pos = weights @ np.asarray(codes[tag]["corners_ots_mm"]) / 1000
        expected = pos-n*((pos-datum)@n)
        if not np.allclose(s["surface_center_xyz"], expected, rtol=0., atol=1.e-7):
            raise ValueError("Stack goal differs from the measured QR target")


def station_tool(layout, geometry):
    from tools.rizon_inward import station as configured_home
    ref, home = configured_home()
    robot = read_json(DEFAULT_STATION)["robot"]
    binding = read_json(resolve_file(DEFAULT_STATION.parent, robot["grasp_center_reference"]))
    if (binding.get("kind") != "operator_accepted_grasp_center" or binding.get("operator_decision") != "accepted"
            or any(binding.get(k) != ref[k] for k in ("robot_serial", "tool_id"))):
        raise ValueError("Grasp-height reference belongs to another tool or installation")
    # This historical hash identifies the measured jaw-height profile. No base transform
    # or EE-marker transform is taken from the tool record.
    ref.update({k: binding[k] for k in ("ots_reference_id", "cube_side_mm", "handeye_source_sha256")})
    table = read_target(ROOT/"grasp_check_A.csv", ref["cube_side_mm"], top_sample=5)
    n = np.asarray(table["normal_ots"])
    # Keep the gripper height calibration bound to the original probe data.
    # Shift just the support plane used for validating the site's absolute XYZ.
    origin = np.asarray(table["points_ots_mm"][0]) + 1000*work_surface_offset_m(layout)*n
    if layout.get("layout_kind") == "dual_qr":
        _validate_qr_sites(layout)
    if (abs(ref["cube_side_mm"]-1000*layout["cube_side_m"]) > 1.e-6
            or ref["ots_reference_id"] != layout["world_reference_id"]
            or not np.allclose(n, layout["table_normal_xyz"], atol=1.e-6, rtol=0)
            or any(abs((np.asarray(s["surface_center_xyz"])*1000-origin) @ n) > .01 for s in layout["sites"])):
        raise ValueError("Layout and measured gripper support plane differ")
    return home, load_grasp_height(ref, table, geometry)


def _four_site_witness(layout, s1_session):
    """Verify the original S1 trial unchanged and bind new destinations separately."""
    from holosync.rizon_s1_archive import load_stack_candidate
    from holosync.spatial import RigidTransform
    previous = load_layout(LAYOUT)
    keys=("frame","position_units","world_reference_id","station_id","calibration_id","cube_side_m",
          "table_normal_xyz","layers_bottom_to_top","observation_tolerance_m","max_stack_offset_m")
    if any(layout[k]!=previous[k] for k in keys):
        raise ValueError("Station, table or task geometry changed since the S1 witness")
    base,registration=load_stack_candidate(previous,s1_session)
    survey = ROOT/"artifacts/cube_fusion_ots/probe_fix_20261208_214251/workcell_registration.json"
    world = read_json(survey)
    if (sha256(survey.read_bytes()).hexdigest()!="2023186a8ba768f7adf0b1a89b60e180203bd1cdd9c0f179426e676cb2882503"
            or world["calibration_id"] != layout["calibration_id"]):
        raise ValueError("Board survey differs from reviewed station frame")
    transform = RigidTransform(**world["ots_from_workcell"])
    sites=layout["sites"]
    tags=[s["tag_id"] for s in sites]
    if layout.get("layout_kind") == "dual_qr":
        # The old survey establishes the OTS frame only. station_tool verifies
        # this layout against the later QR observation and operator height.
        return base,dict(registration,scope="stack12_supervised_experiment",witness_layout=LAYOUT.name,
                         new_sites_hardware_validated=False,tag_ids=tags,
                         qr_reference=layout["layout_evidence"]["qr_reference"],
                         work_surface_offset_m=work_surface_offset_m(layout),
                         site_surface_ots_m=[s["surface_center_xyz"] for s in sites])
    corners = [s.get("tag_corner") for s in sites]
    allowed = [([5,0,30,35],[None]*4), ([17,12,30,35],[None]*4),
               ([17,12,30,35],["top_left","top_right","bottom_right","bottom_left"])]
    if ((tags,corners) not in allowed or
            [s["id"] for s in sites]!=["S1","S2","S3","S4"]):
        raise ValueError("Unexpected four-site tag order")
    n=np.array(previous["table_normal_xyz"])
    datum=np.array(previous["sites"][0]["surface_center_xyz"])
    # Raw camera 1: positive board X points left and positive board Y down.
    offsets = {None:(.0275,.0275), "top_left":(.055,0.), "top_right":(0.,0.),
               "bottom_left":(.055,.055), "bottom_right":(0.,.055)}
    for s,t,corner in zip(sites,tags,corners):
        dx,dy = offsets[corner]
        pos=np.array(transform.point([dx+.0715*(t%6),dy+.0715*(t//6),0.]))
        surface=pos-n*((pos-datum)@n)
        if not np.allclose(s["surface_center_xyz"],surface,rtol=0.,atol=.00001):
            raise ValueError("Stack goal does not match registered tag " + ("corner" if corner else "center"))
    return base,dict(registration,scope="stack12_supervised_experiment",witness_layout=LAYOUT.name,
                     new_sites_hardware_validated=False,tag_ids=tags,
                     site_surface_ots_m=[s["surface_center_xyz"] for s in sites])


def motion_context(layout, geometry, *, s1_red_trial=False, s1_session=None, direct=False):
    if layout.get("layout_kind") == "surveyed_panels":
        if s1_red_trial or s1_session is not None:
            raise ValueError("Surveyed panels use the current accepted base, not a previous S1 trial")
        from holosync.stack9_station_profile import context
        return context(layout,geometry)
    if s1_red_trial:
        from holosync.rizon_s1_archive import load_s1_candidate
        base, registration = load_s1_candidate(layout)
    elif s1_session is not None and len(layout["sites"])==4:
        base, registration = _four_site_witness(layout,s1_session)
    elif s1_session is not None:
        from holosync.rizon_s1_archive import load_stack_candidate
        base, registration = load_stack_candidate(layout, s1_session)
    else:
        base, registration = load_base_context(layout)
    home, height = station_tool(layout, geometry)
    from holosync.rizon_stack9_motion import stack9_home
    home = stack9_home(layout, base, home, height)
    if direct:
        from tools.rizon_station_route import poses
        from tools.rizon_inward import check_pose
        p = poses(stack9=True,legacy_stack9=True)
        check_pose(home, p.work, .01, .001, "Unexpected station transit reference")
        home = stack9_home(layout, base, p.home, height)
    return (base, home, height), registration


def _home_ots_mm(state):
    if state is None:
        return None
    base, home, _ = state
    return 1000 * np.asarray(base.inverse().point(home.position))


def _review_window(scope, inventory, row, check):
    evidence = check.get("evidence", {})
    samples = evidence.get("window_observations") or ([row] if row is not None else [])
    hidden = evidence.get("support_memory", {}).get("used", False)
    if evidence.get("covered_base_observations"):
        # Preserve every raw obstacle in the transfer corridor. Only the
        # named bottom of this blue destination can lie in the place column.
        for site,points in evidence["covered_base_observations"].items():
            for p in points:
                region=scope.region(p["xyz_mm"])
                if region and not (region=="place" and site==evidence["site"]):
                    return scope.review(inventory,samples,hidden_base=hidden)
        for site,points in evidence.get("covered_middle_observations",{}).items():
            if site==evidence["site"] or any(scope.region(p["xyz_mm"]) for p in points):
                return scope.review(inventory,samples,hidden_base=hidden)
        samples=evidence["role_observations"]
    return scope.review(inventory, samples, hidden_base=hidden)


def inspect(layout, geometry, row, *, stable, context, s1_red_trial=False, stack9_trial=False, local_check=None,
            progress=False, focus_site=None, red_trial=None, green_trial=None, nominal_policy=None):
    scene = row or {"status": "no_fresh_scene"}
    if green_trial:
        if not progress or red_trial or s1_red_trial or focus_site not in (None,"S4"):
            raise ValueError("S4 green requires focused stopped progress review")
        focus_site = "S4"
    if s1_red_trial:
        from holosync.stack9_s1_pick import plan_s1_red
        plan = plan_s1_red(layout, scene, geometry)
        if plan["status"] == "ready" and (len(plan["moves"]) != 1 or
                any((m["site"], m["layer"], m["color"]) != ("S1", 1, "red") for m in plan["moves"])):
            raise ValueError("S1 trial requires exactly one red source and S1 layer 1")
    else:
        if nominal_policy:
            if not progress or red_trial or green_trial:
                raise ValueError("Nominal stack needs the supervised one-transfer planner")
            plan = nominal_policy.plan(layout,scene,geometry,focus_site=focus_site)
        else:
            plan = plan_stack9(layout, scene, geometry, next_only=progress, focus_site=focus_site,
                               **({"eligible_first":red_trial.eligible} if red_trial else {}))
        if red_trial and plan["status"]=="ready":
            red_trial.check_depths(plan["site_prefix_layers"])
        if green_trial and plan["status"]=="ready":
            green_trial.prepare(layout,plan)
        if not stable:
            plan.update(status="awaiting_inventory", moves=[], reasons=["Waiting for corroborated cube positions"])
        elif plan["status"] == "complete":
            plan.update(status="awaiting_goal", reasons=["Waiting for observed R/G/B layers at every site"])
        elif plan["status"] == "ready" and local_check is not None:
            home = _home_ots_mm(context[0])
            rejected = {}

            def visible(move):
                measured, check = local_check(move)
                if measured is not None:
                    scope = TransferScope(layout, geometry, move, home)
                    conflicts = _review_window(scope, scene, measured, check)["conflicts"]
                    if not conflicts:
                        return True
                    conflict = conflicts[0]
                    reason = (f"Conflicting {conflict['color']} {conflict['object_id']} "
                              f"in {conflict['region']} clearance")
                    retry = False
                else:
                    reason = check.get("reason") or "Local camera evidence unavailable"
                    retry = bool(check.get("retry")) and not is_placement_review(reason)
                    detail = reason.partition(": ")[2] if reason.startswith("local cohorts ") else reason
                    if detail.startswith(("Pick clearance", "Pick review", "Current observations contradict",
                                          "Invalid ", "The same camera handle")):
                        retry = False
                # The first candidate may be checked again in the alternative
                # search. Log its role-specific failure once without retaining
                # all seven exposures for every candidate.
                ev = check.get("evidence") or {}
                key = (move["object_id"], move["site"], move["layer"])
                rejected[key] = dict(object_id=move["object_id"], color=move["color"],
                    site=move["site"], layer=move["layer"], reason=reason, retry=retry,
                    source_mm=[round(x*1000,1) for x in move["source_center_ots_m"]],
                    stable_cohorts=ev.get("stable_cohorts"), required_cohorts=ev.get("required_cohorts"))
                return False

            if progress:
                plan["candidates"]=[m for m in plan["candidates"] if visible(m)]
                if focus_site is None and len(layout["sites"])==3 and len(plan["candidates"])>1:
                    # Retain the original nine-block max-clearance ranking
                    # where available, never require a complete suffix.
                    keys={(m["object_id"],m["site"]) for m in plan["candidates"]}
                    ranked=plan_stack9(layout,scene,geometry,eligible_first=lambda m:
                                       (m["object_id"],m["site"]) in keys)
                    if ranked["moves"]:
                        top=ranked["moves"][0]
                        plan["candidates"].sort(key=lambda m:(m["object_id"],m["site"])!=
                                                (top["object_id"],top["site"]))
                plan["moves"]=plan["candidates"][:1]
                if not plan["moves"]:
                    first = next((item for item in rejected.values() if not item["retry"]),next(iter(rejected.values())))
                    plan.update(status="awaiting_visible_transfer",
                                reasons=[f"{first['color']} -> {first['site']} L{first['layer']} | {first['reason']}"])
                if rejected:
                    plan["local_rejections"]=list(rejected.values())
            elif not visible(plan["moves"][0]):
                alternative = plan_stack9(layout, scene, geometry, eligible_first=visible)
                if alternative["status"] == "ready":
                    plan = alternative
                else:
                    # When a definite conflict ends the review, show that
                    # conflict instead of an unrelated missing exposure.
                    first = min(rejected.values(), key=lambda item: (
                        item["reason"] == "Not the proposed transfer", item["retry"]))
                    plan.update(status="awaiting_visible_transfer", moves=[],
                                reasons=[f"{first['color']} -> {first['site']} L{first['layer']} | {first['reason']}"])
                plan["local_rejections"] = list(rejected.values())
    state, binding, error = context
    motion = []
    if state and plan["status"] == "ready":
        from holosync.rizon_stack9_motion import TransferOutOfReach, build_transfer
        if progress:
            valid=[]
            for m in plan["candidates"]:
                try:
                    path=build_transfer(m,layout,*state)
                except TransferOutOfReach as exc:
                    plan.setdefault("path_rejections",[]).append(dict(move=m,reason=str(exc)))
                    continue
                except ValueError as exc:
                    error=str(exc)
                    motion=[]
                    break
                valid.append(m)
                if not motion:
                    motion=[path]
            if not error:
                plan.update(candidates=valid,moves=valid[:1])
            if not valid and not error:
                error="No current path within the station envelope | "+plan["path_rejections"][0]["reason"]
                plan.update(status="blocked",reasons=[error])
        else:
            try:
                motion = [build_transfer(move, layout, *state) for move in plan["moves"]]
            except ValueError as exc:
                error = str(exc)
    neighbors = [m[key]["distance_mm"] for m in plan["moves"]
                 for key in ("nearest_pick_neighbor", "nearest_place_neighbor") if m.get(key)]
    task = "s1_red_trial" if s1_red_trial else ("stack9_trial" if stack9_trial else "stack9")
    return dict(task=task, stack_layout=layout,
                camera_stable=stable, observed_at_s=(row or {}).get("observed_at_s"),
                minimum_transfer_center_spacing_mm=min(neighbors) if neighbors else None,
                counts=(row or {}).get("counts", {}),
                tracks=(row or {}).get("tracks", []), plan=plan, registration=binding,
                motion_blocker=error, base_waypoints_available=bool(motion),
                preflight_passed=bool(stable and not error and motion),
                base_transfers=[asdict(m) for m in motion]), motion


def locked_scene_issue(layout, geometry, before, current, move, *, s1_red_trial=False):
    issue = selection_issue(layout, geometry, before, current, move)
    if issue:
        return issue
    if s1_red_trial:
        from holosync.stack9_s1_pick import plan_s1_red
        live = plan_s1_red(layout, current, geometry)
        if live["status"] != "ready":
            return f"S1 plan {live['status']}: " + " ".join(live["reasons"])
        # Handles can change between cohorts. Rebind the live red to the locked position.
        locked = np.asarray(move["source_center_ots_m"])
        observed = np.asarray(live["moves"][0]["source_center_ots_m"])
        if np.linalg.norm(observed - locked) > min(layout["observation_tolerance_m"].values()):
            return "Current S1 red is outside the locked source tolerance"
    return None


def verify_locked_scene(layout, geometry, before, current, move, *, s1_red_trial=False):
    return locked_scene_issue(layout, geometry, before, current, move, s1_red_trial=s1_red_trial) is None


def show(report):
    counts = " ".join(f"{c[0].upper()}={report['counts'].get(c, '?')}" for c in ("red", "green", "blue"))
    if not report["camera_stable"] and "camera_check" in report:
        check = report["camera_check"]
        evidence = check.get("evidence", {})
        reason = check["reason"]
        if reason == "Inventory exposure window is stale" and evidence.get("window_hz") is not None:
            reason += (f" ({evidence['window_cohorts']} frames at {evidence['window_hz']:.1f} Hz,"
                       f" oldest {evidence['oldest_age_ms']:.0f} ms, limit {evidence['max_age_ms']:.0f} ms)")
        print(f"NOT READY | {counts} | {reason} | no stacking motion started.", flush=True)
        if "best_stable_cohorts" in evidence:
            print(f"Longest stable window {evidence['best_stable_cohorts']}/{evidence['required_cohorts']}", flush=True)
        return
    plan = report["plan"]
    if not report["preflight_passed"] and report.get("stack_layout") and plan.get("remaining_count"):
        from tools.stack9_takeover import remaining_corners
        guide = remaining_corners(report["stack_layout"], plan["site_prefix_layers"])
        if guide:
            print("OUTSIDE REACH | Only remote goal layers remain: " +
                  " | ".join(f"{i['site']} Tag {i['tag']} {' > '.join(i['remaining'])}" for i in guide["items"]) +
                  " | No entry or movement authorized.", flush=True)
    if report.get("digital_twin",{}).get("blocked"):
        print("TWIN HOLD |",report["motion_blocker"],flush=True)
        if report.get("staging_preview"):
            point=report["staging_preview"]
            dx,dz=point["offset_xz_mm"]
            print(f"PREVIEW ONLY | loose {plan['moves'][0]['color']} | table OTS mm {point['center_mm']} | "
                  f"from {point['anchor']} X {dx:+} Z {dz:+} mm. "
                  "Verify isolation locally. Recheck after any change. No entry or motion authorized.",flush=True)
        return
    if report.get("digital_twin",{}).get("status")=="no_predicted_intersection":
        print("TWIN FIRST TRANSFER | nominal joint seed | no predicted intersection | object geometry only",flush=True)
    if plan["status"] == "complete" and report["camera_stable"]:
        print("COMPLETE | S1 bottom red" if report["task"] == "s1_red_trial" else
              "COMPLETE | all sites verified R/G/B", flush=True)
    elif report["preflight_passed"]:
        if report.get("twin_pending"):
            print(f"Camera inventory | {counts} | Twin check pending for selected transfer.",flush=True)
            return
        selected=plan["moves"][0]
        detail = (f"Next {selected['color']} -> {selected['site']} L{selected['layer']} | "
                  "Only this transfer was screened." if plan.get("planning_scope") else
                  "Check reach and clearance locally.")
        print(f"PASS | {counts} | Remaining moves: {plan.get('remaining_count',len(plan['moves']))} | {detail}", flush=True)
    else:
        reasons = list(plan["reasons"])
        if report["motion_blocker"]:
            reasons.append(str(report["motion_blocker"]))
        print(f"NOT READY | {counts} | " + " | ".join(reasons or [plan["status"]]), flush=True)


def save_move(folder, number, row, move, transfer, registration):
    step = folder/f"move_{number:02d}_{move['site']}_{move['color']}"
    step.mkdir()
    write_json(step/"planned.json", dict(move=move, path=asdict(transfer),
               observed_at_s=row["observed_at_s"], registration=registration))
    print(f"Transfer {number}: {move['object_id']} {move['color']} -> {move['site']} layer {move['layer']}", flush=True)
    return step


def live_move_check(feed, layout, geometry, row, move, *, s1_red_trial=False):
    current, check = feed.inspection()
    if current is not None:
        issue = locked_scene_issue(layout, geometry, row, current, move, s1_red_trial=s1_red_trial)
        if issue:
            check.update(valid=False, retry=False, reason=issue)
    return check


class StackDispatch:
    """Keep accounted locations for obstacle screening. Pick coordinates always come from live measurements."""
    def __init__(self, feed, layout, geometry, inventory, *, home_ots_mm=None, incremental=False):
        self.feed, self.layout, self.geometry = feed, layout, geometry
        self.inventory = deepcopy(inventory)
        self.home_ots_mm = home_ots_mm
        self.holds = list(self.inventory.get("held_conflicts", ()))
        self.incremental = incremental
        self.preview_options = {"include_preview": True} if preview_sink() else {}
        self.pending_placement = None
        self.home_joint_sample = None
        self.deferred_hold = None
        self.stopped_base = None
        self.departure_review = None
        self.tol = 1000 * min(layout["observation_tolerance_m"].values())

    def stopped_state(self):
        state=deepcopy(ReviewState(self.inventory, self.pending_placement, self.holds, self.deferred_hold,
                                   home_joint_sample=self.home_joint_sample))
        if self.stopped_base:
            for hit in self.stopped_base.remote:
                retain_conflict(state.holds,deepcopy(hit),self.tol)
        return state

    def remember_review(self, check):
        evidence = check.get("evidence", {})
        observations = evidence.get("window_observations", ())
        state = ReviewState(self.inventory,self.pending_placement,self.holds)
        remember_unbound(state,observations,self.tol)

    def map_conflict(self, error, check, folder, number, stage):
        """Latch the complete optical conflict before retrying at a stopped boundary."""
        self.remember_review(check)
        item = error.observation
        retain_conflict(self.holds, item, self.tol)
        with (folder/"home-map-conflicts.jsonl").open("a", encoding="utf8") as log:
            log.write(json.dumps(dict(part=number, stage=stage, observation=item,
                                      reason=str(error), motion_authorized=False), allow_nan=False)+"\n")
        return dict(check, valid=False, retry=True, reason=self.map_reason())

    def map_reason(self):
        item = next((x for x in self.holds if x["region"] == "unbound"), None)
        if item:
            return (f"Unresolved {item['color']} observation at OTS mm "
                    f"{np.round(item['xyz_mm'],1).tolist()} | Need fresh obstacle evidence at Home")

    def inspection(self, move, *, after=None, checkpoint=None, stopped_base=None):
        row, check = self.feed.local_inspection(self.geometry, move, newer_than=after, checkpoint=checkpoint,
                         **({"review_inventory":self.inventory} if has_named_review(self.inventory) else {}))
        if row is None and not check["retry"]:
            return None, check
        if stopped_base is not None and self.holds and (stopped_base.held or stopped_base.remote):
            return None,dict(check,valid=False,retry=False,reason="Additional obstacle during base recheck")
        if stopped_base is not None and not self.holds:
            wait=stopped_base.inspect(self.layout,self.inventory,move,check,time.monotonic())
            if wait is not None:
                return None,wait
        scope = TransferScope(self.layout, self.geometry, move, self.home_ots_mm, checkpoint)
        review = _review_window(scope, self.inventory, row, check)
        check = dict(check, evidence=dict(check.get("evidence", {}), transfer_review=review))
        contradiction = review_conflict(self.layout,self.inventory,check["evidence"].get("window_observations",()))
        if (stopped_base is not None and not self.holds and not contradiction and row is not None):
            wait=stopped_base.inspect_transfer(self.layout,self.inventory,move,check,time.monotonic())
            if wait is not None:
                return None,wait
            if stopped_base.remote:
                return None,dict(check,valid=False,retry=False,reason="Additional conflict during remote stack review")
        # Retain positive obstacles across occlusion. A different candidate
        # sharing the obstructed space inherits the hold, an unrelated one does not.
        for issue in review["conflicts"]:
            retain_conflict(self.holds,dict(issue, site=move["site"]),self.tol)
        if contradiction:
            return None, dict(check,valid=False,retry=True,reason=contradiction)
        # The global map feeds the entire arm sweep. An unexplained obstacle
        # there cannot be cleared by choosing another tool corridor or by
        # disappearance alone. Apply the existing seven-frame reconciliation.
        relevant = [item for item in self.holds
                    if item["region"] == "unbound"
                    or (item.get("site") == move["site"] and item["region"] == "unaccounted_red")
                    or scope.region(item["xyz_mm"]) is not None]
        if not relevant:
            return row, check
        hold = max(relevant, key=lambda item: item["observed_at_s"])
        if row is not None and not review["conflicts"]:
            if self.incremental:
                evidence = check["evidence"]
                try:
                    fresh = reconcile(self.layout,self.inventory,evidence["window_observations"],
                                      after=hold["observed_at_s"],now=time.monotonic(),
                                      max_age_s=evidence["max_age_ms"]/1000.)
                    # A relocation must be reviewed at a stopped boundary.
                    if fresh["relocations"] or not all(conflict_resolved(x,fresh) for x in relevant):
                        fresh = None
                except Inconclusive:
                    fresh = None
            else:
                fresh = self.feed.current(newer_than=hold["observed_at_s"], inventory=True)
            if (fresh is not None and not scope.review(self.inventory, [fresh])["conflicts"]
                    and evaluate_local(self.layout, self.geometry, fresh, move)[0] is not None):
                self.holds = [item for item in self.holds if item not in relevant]
                return row, check
        review["held_conflict"] = hold
        if row is None:  # Report the actual local failure, including stale data.
            return None, check
        reason = self.map_reason() or f"Observation conflicts with {hold['region']} clearance or occupancy at {move['site']}"
        return None, dict(check, valid=False, retry=True, reason=reason)

    def record_placement(self, move, scene, check=None):
        evidence = (check or {}).get("evidence",{})
        role_scene, support = scene, None
        if evidence.get("covered_base_observations"):
            from holosync.stack9_incremental import collaboration_roles
            raw = evidence["window_observations"]
            if (not check["valid"] or evidence["scope"]!="placement"
                    or (evidence["site"],evidence["layer"]) != (move["site"],move["layer"])
                    or len(raw)!=7 or evidence["stable_cohorts"]!=7
                    or raw[-1]["observed_at_s"]!=scene["observed_at_s"]
                    or raw[-1]["tracks"]!=scene["tracks"]):
                raise ValueError("Placement does not match the reviewed camera window")
            roles, observations, middles, support = collaboration_roles(self.layout,self.geometry,self.inventory,
                                                               move,raw,placed=True)
            if (observations!=evidence["covered_base_observations"] or roles!=evidence["role_observations"]
                    or middles!=evidence.get("covered_middle_observations",{})):
                raise ValueError("Placement base evidence changed after review")
            role_scene = roles[-1]
        roles, issue = evaluate_local(self.layout, self.geometry, role_scene, move, placed=True,support=support)
        if not roles:
            raise ValueError("Cannot update accounted locations: " + issue)
        record_placed(self.inventory, move, roles[-1], scene["observed_at_s"], self.tol)
        self.pending_placement = None

    def live_candidate(self, preferred, after):
        """Rebind only the observed source and actual support under the selected role."""
        current, check = self.inspection(preferred,after=after)
        if current is None:
            return None, None, check
        source, *supports = check["evidence"]["measured_roles"]
        move = dict(preferred,object_id=source["object_id"],
                    source_center_ots_m=(np.asarray(source["xyz_mm"])/1000).tolist())
        if supports:
            normal = np.asarray(self.layout["table_normal_xyz"])
            top = np.asarray(supports[-1]["xyz_mm"])/1000
            target = np.asarray(preferred["place_center_ots_m"])
            move["place_center_ots_m"] = (top+normal*((target-top)@normal)).tolist()
            if move["layer"]==2:
                move["support_centers_ots_m"] = [top.tolist()]
            elif move["layer"]==3:
                red = supports[0]["xyz_mm"] if len(supports)==2 else check["evidence"]["support_memory"]["red_xyz_mm"]
                move["support_centers_ots_m"] = [(np.asarray(red)/1000).tolist(),top.tolist()]
            if "nominal_stack" in preferred:
                from holosync.stack9_nominal import bind_nominal_move
                # This remeasurement updates the support, never the TCP column.
                reference = np.asarray(move.pop("nominal_stack")["support_goal_ots_m"])
                move["place_center_ots_m"] = (top+normal*((reference-top)@normal)).tolist()
                try:
                    move = bind_nominal_move(self.layout,move)
                except ValueError as exc:
                    return None,None,dict(check,valid=False,retry=True,reason=str(exc))
        if evaluate_local(self.layout,self.geometry,self.inventory,move)[0] is None:
            return None,None,dict(check,valid=False,retry=True,reason="Updated local geometry lacks clearance")
        current,check = self.inspection(move,after=after)
        return current,move,check

    def choose_progress(self, confirmed, *, motion, home_sample, after, cancel, timeout, folder, number,
                        check_stop=None, red_trial=None, nominal_policy=None):
        """Veto individual proposals at Home. Never substitute after selecting a transfer."""
        from holosync.rizon_stack9_motion import TransferOutOfReach, build_transfer
        from holosync.stack9_twin import current_cubes, forecast_case, hold_detail, make_case, describe
        from tools.rizon_stack9_session import VisionReview
        deadline = time.monotonic()+timeout
        self.deferred_hold = None
        if red_trial:
            red_trial.check_depths(confirmed)
        if nominal_policy:
            plan = nominal_policy.plan(self.layout,self.inventory,self.geometry)
        else:
            plan = plan_stack9(self.layout,self.inventory,self.geometry,next_only=True,
                               **({"eligible_first":red_trial.eligible} if red_trial else {}))
        if plan["site_prefix_layers"] != confirmed or not plan.get("candidates"):
            raise VisionReview("No supported next transfer | "+" | ".join(plan["reasons"]))
        audit = folder/f"selection_{number:02d}.json"
        while not cancel.is_set():
            if check_stop:
                check_stop()
            goal = self.feed.current(newer_than=after, final=True)
            if goal is not None:
                if red_trial:
                    raise ValueError("Unexpected full stack during the red trial")
                return goal, []
            failures=[]
            wait=False
            hold=None
            for candidate in plan["candidates"]:
                if check_stop:
                    check_stop()
                if cancel.is_set():
                    raise ValueError("Stack selection cancelled")
                current,move,check=self.live_candidate(candidate,after)
                if current is None:
                    if not check["retry"]:
                        raise ValueError("Camera unavailable: "+check["reason"])
                    wait=True
                    failures.append(dict(move=candidate,reason=check["reason"],stage="camera"))
                    continue
                try:
                    path=build_transfer(move,self.layout,*motion)
                except TransferOutOfReach as exc:
                    failures.append(dict(move=move,stage="path",reason=str(exc)))
                    continue
                ev=check["evidence"]
                try:
                    cubes,_,_=current_cubes(self.layout,motion[0],self.inventory,move,ev,"candidate",time.monotonic())
                except UnboundObservation as exc:
                    retry = self.map_conflict(exc, check, folder, number, "selection")
                    wait=True
                    failures.append(dict(move=move,reason=retry["reason"],stage="obstacle_map"))
                    break
                seed=home_sample()
                if not seed and not getattr(self,"station_preview",False):
                    raise ValueError("No measured Home during transfer selection")
                prediction=forecast_case(make_case(self.layout,motion[0],move,path,number,cubes,
                                                   home_sample=seed),self.layout, **self.preview_options)
                if prediction["blocked"]:
                    failures.append(dict(move=move,stage="twin",reason=describe(prediction)))
                    if hold is None:
                        hold=hold_detail(move,"candidate",prediction,number)
                    continue
                # The station path commits this task before departure. Live
                # checks still require new safety data and measured joint seeds.
                self.departure_review = HomeObstacleReview(path, prediction)
                write_json(audit,dict(selected=move,rejected=failures,motion_authorized=False))
                return current,[move]
            if not wait or time.monotonic()>=deadline:
                self.deferred_hold=hold if not self.map_reason() else None
                write_json(audit,dict(selected=None,rejected=failures,motion_authorized=False))
                detail=self.map_reason() or (hold["reason"] if hold else failures[0]["reason"])
                raise VisionReview(f"No verified transfer among {len(failures)} choices | {detail}")
            cancel.wait(.1)
        raise ValueError("Stack selection cancelled")

    def choose(self, queue, confirmed, *, after, cancel, timeout, check_stop=None, bounded=False):
        """At a stopped/holding Home choose a locally visible, globally feasible first transfer."""
        preferred = queue[0]
        deadline = time.monotonic() + timeout
        while not cancel.is_set():
            if check_stop is not None:
                check_stop()
            goal = self.feed.current(newer_than=after, final=True)
            if goal is not None:
                return goal, []
            cutoff = max((item["observed_at_s"] for item in self.holds), default=None)
            lower_bound = after if cutoff is None else max(cutoff, after or 0.)
            # In the supervised workflow only the initial scene is counted.
            # A move made by a person is reconciled at a stopped review.
            full = None if self.incremental else self.feed.current(newer_than=lower_bound, inventory=True)
            if full is not None and match_observed_positions(self.inventory, full, self.tol) is None:
                revised = plan_stack9(self.layout, full, self.geometry)
                if revised["status"] == "ready" and revised["site_prefix_layers"] == confirmed:
                    self.inventory = deepcopy(full)
                    self.holds.clear()
                    queue = revised["moves"]
                    preferred = queue[0]
            current, move, check = self.live_candidate(preferred,after)
            if current is None and check["retry"]:
                alternate = plan_stack9(self.layout, self.inventory, self.geometry, eligible_first=lambda m:
                                        self.inspection(m, after=after)[0] is not None)
                if alternate["status"] == "ready" and alternate["site_prefix_layers"] == confirmed:
                    queue = alternate["moves"]
                    preferred = queue[0]
                    current, move, check = self.live_candidate(preferred,after)
            if current is not None:
                return current,[move,*queue[1:]]
            if not check["retry"]:
                raise ValueError("Next pick unavailable: " + check["reason"])
            if time.monotonic() >= deadline:
                latest = check.get("evidence", {}).get("last_exposure_s")
                freshness = check.get("evidence", {}).get("max_age_ms", 0) / 1000
                if latest is None or not 0 <= time.monotonic() - latest <= freshness:
                    raise ValueError("Next pick unavailable: " + check["reason"])
                if bounded:
                    from tools.rizon_stack9_session import VisionReview
                    raise VisionReview("No eligible pick and destination: " + check["reason"])
                print("WAIT AT HOME | AUTO ACTIVE - KEEP OUT | No eligible visible source and destination yet:", check["reason"], flush=True)
                deadline = time.monotonic() + timeout
            cancel.wait(.1)
        raise ValueError("Batch stopped while waiting for a visible pick")


def record_twin_hold(folder, hold, controller):
    from holosync.stack9_hold import write_notice
    event=dict(hold,controller_status=controller)
    write_json(folder/"twin-hold.json",event)
    write_notice(folder/"twin-hold.html",event,archive=controller=="OFFLINE_REPLAY")
    if hold["checkpoint"]!="preview":
        source = [round(x*1000,1) for x in hold["source_ots_m"]]
        print(f"TWIN HOLD | {hold['color']} -> {hold['site']} L{hold['layer']} | "
              f"source OTS mm {source} | {hold['reason']}",flush=True)
    print(f"Do not reach in. Verify stop and secure the station locally. No auto-resume. See {folder/'twin-hold.html'}",flush=True)


def twin_preview(args, folder, layout, context, row, report, transfers, *, geometry=None):
    if not getattr(args,"digital_twin",False) or not report["preflight_passed"]:
        return
    if args.run:
        # Dispatch may rebind a different eligible source. Screen that actual path below.
        report["twin_pending"]=True
        return
    from holosync.stack9_twin import preview, describe, hold_detail
    move=report["plan"]["moves"][0]
    options = {"include_preview": True} if preview_sink() else {}
    result=preview(layout,context[0][0],row,move,transfers[0],**options)
    if result["blocked"] and report["plan"].get("candidates"):
        from holosync.rizon_stack9_motion import build_transfer
        rejected=[dict(move=move,reason=describe(result))]
        for other in report["plan"]["candidates"][1:]:
            path=build_transfer(other,layout,*context[0])
            trial=preview(layout,context[0][0],row,other,path,**options)
            if not trial["blocked"]:
                report["plan"]["moves"]=[other]
                transfers[:]=[path]
                report["base_transfers"]=[asdict(path)]
                result=trial
                break
            rejected.append(dict(move=other,reason=describe(trial)))
        report["twin_rejections"]=rejected
    report["digital_twin"]=result
    if not result["blocked"] and options and getattr(args,"check",False):
        from holosync.stack9_operator import current_operator
        overlay = current_operator.get().twin
        if overlay.demo_requested:
            from holosync.twin_demo import demo_collision
            try:
                overlay.demo_clip = demo_collision(layout, context[0][0], row,
                                                  report["plan"]["moves"][0], transfers[0])
            except (ValueError, TypeError, KeyError, ArithmeticError):
                overlay.demo_clip = None
    if result["blocked"]:
        report.update(preflight_passed=False,motion_blocker=describe(result))
        hold=hold_detail(move,"preview",result,1)
        from holosync.stack9_relocation import staging_advice
        point=staging_advice(layout,geometry,context[0],row,hold,preview=True) if geometry else None
        if point:
            report["staging_preview"]=point
            hold["relocation"]=point
        record_twin_hold(folder,hold,
                         "OFFLINE_REPLAY" if getattr(args,"replay",None) else "NO_ROBOT_CONNECTION")


def task_handoff(twin, task, transfer, number, move, feed):
    """Check identity and availability of the committed job, not its objects."""
    if (task is None or twin.committed is None or twin.committed[0] is not task
            or twin.committed[1] != transfer or task.summary["number"] != number
            or task.move != move or task.last_conflict or twin.hold or not feed.in_transition):
        return dict(valid=False, retry=False, reason="Missing or changed Home transfer")
    if not feed.camera_alive():
        return dict(valid=False, retry=False, reason="Camera acquisition unavailable at handoff")
    return dict(valid=True, retry=False, reason="Home task bound, no work-entry inventory",
                evidence=dict(scope="home_task_handoff", home_task=dict(task.summary)))


def frozen_task_check(twin, task, transfer, number, move, feed, phase):
    """Bind every sweep, including descent, to the same stopped observation."""
    if phase not in ("power", "before_stack_next", "above_source", "down_to_source"):
        raise ValueError("Unexpected Home task phase")
    check = task_handoff(twin, task, transfer, number, move, feed)
    if check["valid"]:
        check["evidence"].update(scope="home_task_frozen", scene_policy="home_to_home", checkpoint=phase,
                                 last_exposure_s=task.summary["exposure_s"], checked_at_s=twin.clock())
    return check


def run_batch(args, folder, feed, layout, geometry, context, row, report, home_receipt, *,
              supervised=False, resume_key=None):
    from holosync.rizon_stack9_motion import build_transfer
    from tools.rizon_session import console_keys
    from tools.rizon_stack9_session import execute_stack_batch, VisionReview, station_return_active, direct_station
    from tools.stack9_takeover import StoppedReview

    number = 1
    queue = list(report["plan"]["moves"])
    confirmed = dict(report["plan"]["site_prefix_layers"])
    shared = getattr(args,"stack9_shared",None)
    placements = []
    cancel = threading.Event()
    dispatch = StackDispatch(feed, layout, geometry, row, home_ots_mm=_home_ots_mm(context[0]),
                             incremental=supervised)
    pending_until = report.get("pending_until_s") if resume_key is not None else None
    rolling = supervised and bool(getattr(args,"digital_twin",False)) and bool(report["plan"].get("planning_scope"))
    red_trial = getattr(args,"red_trial",None)
    green_trial = getattr(args,"green_trial",None)
    nominal = getattr(args,"nominal_policy",None)
    collab = getattr(args,"collaboration",None)
    if collab and not nominal:
        raise ValueError("Collaboration requires supervised nominal stacking")
    if nominal and (not rolling or green_trial or red_trial):
        raise ValueError("Nominal stack requires Digital Twin supervision")
    if not nominal and any("nominal_stack" in m for m in queue):
        raise ValueError("Unbound nominal stack task")
    if green_trial:
        if (not rolling or resume_key is None or len(queue)!=1 or args.max_moves!=1
                or red_trial or not report.get("preflight_passed")):
            raise ValueError("S4 green requires exactly one verified stopped transfer")
        green_trial.require(layout,queue[0],confirmed)
    elif any("s4_trial" in m for m in queue):
        raise ValueError("S4 trial move outside authorized trial")
    if red_trial and (not rolling or resume_key is None or not queue or not 1 <= args.max_moves <= 3):
        raise ValueError("Red trial requires an authorized, bounded, one-transfer-at-a-time resume")
    # Direct tasks use the stopped Home sample for planning. The live gate
    # still obtains a new joint packet before leaving Home.
    dispatch.station_preview = station_return_active()
    goal_confirmed = False
    reviewed_goal = None
    if getattr(args, "digital_twin", False):
        # The stopped snapshot is used only before opening a guest session.
        # Each departure also requires new joint feedback in that session.
        dispatch.home_joint_sample = (report if resume_key is not None else
                                      (home_receipt or {})).get("home_joint_sample")
        if dispatch.station_preview and not direct_station() and resume_key is None:
            dispatch.home_joint_sample = None
        if not dispatch.home_joint_sample and (direct_station() or not dispatch.station_preview):
            raise ValueError("Missing measured Home joints for live Stack9. No transfer started.")
    if resume_key is not None:
        # The exact inspected candidate was authorized, not any alternate.
        current = row
    else:
        with console_keys(single_press=True) as key:
            try:
                if rolling:
                    current,queue=dispatch.choose_progress(confirmed,motion=context[0],
                        home_sample=lambda:dispatch.home_joint_sample,after=None,cancel=cancel,timeout=args.wait_seconds,
                        folder=folder,number=1,check_stop=lambda:check_camera_stop(key),
                        **({"nominal_policy":nominal} if nominal else {}))
                else:
                    current, queue = dispatch.choose(queue, confirmed, after=None, cancel=cancel, timeout=args.wait_seconds,
                                                     check_stop=lambda: check_camera_stop(key), bounded=supervised)
            except VisionReview as exc:
                if dispatch.deferred_hold:
                    record_twin_hold(folder,dispatch.deferred_hold,"STACK_SESSION_NOT_STARTED")
                raise StoppedReview(str(exc), 0, dispatch.stopped_state()) from exc
    if not queue:
        write_json(folder/"final-scene.json", dict(complete=True, scene=current))
        if shared:
            shared.verified((current or {}).get("stack_states"))
        print("COMPLETE | all RGB stacks observed before dispatch.", flush=True)
        return 0
    move = queue[0]
    if nominal:
        nominal.require(layout,move,confirmed)
    if red_trial:
        red_trial.check_depths(confirmed)
        red_trial.require(move)
    first_transfer = build_transfer(move, layout, *context[0])
    step = save_move(folder, number, current, move, first_transfer, context[1])
    twin_enabled=getattr(args,"digital_twin",False)
    active_transfer=first_transfer
    twin=None
    from holosync.stack9_incremental import StoppedBaseReview
    stopped_base=StoppedBaseReview(pending_until) if pending_until is not None else None
    dispatch.stopped_base=stopped_base
    if twin_enabled:
        from holosync.stack9_twin import TwinGate, current_cubes, forecast_case, hold_detail, make_case
        # Home has already completed and its guest has stopped. No active heartbeat here.
        base=context[0][0]
        deadline = time.monotonic() + args.wait_seconds
        with console_keys(single_press=True) as key:
            while True:
                check_camera_stop(key)
                if pending_until is not None:
                    from tools.stack9_link import require_stopped
                    require_stopped()
                    if time.monotonic() >= pending_until:
                        raise StoppedReview("RESUME expired before live Home check",0,dispatch.stopped_state())
                _,initial=dispatch.inspection(move,stopped_base=stopped_base)
                if (initial.get("base_recheck") or {}).get("remote"):
                    with (folder/"home-base-recheck.jsonl").open("a",encoding="utf8") as log:
                        print(json.dumps(dict(initial["base_recheck"],stage="before_vm"),allow_nan=False),file=log)
                    if initial["retry"]:
                        time.sleep(.025)
                        continue
                    raise StoppedReview(initial["reason"],0,dispatch.stopped_state())
                if initial["valid"]:
                    try:
                        cubes,_,_=current_cubes(layout,base,dispatch.inventory,move,initial["evidence"],
                                                "before_vm",time.monotonic())
                        break
                    except UnboundObservation as exc:
                        if not supervised:
                            raise
                        initial=dispatch.map_conflict(exc,initial,folder,number,"before_vm")
                if not supervised or not initial.get("retry"):
                    raise ValueError("Digital Twin needs a fresh selected transfer: "+initial["reason"])
                if resume_key is not None or not dispatch.map_reason() or time.monotonic() >= deadline:
                    if resume_key is not None:
                        dispatch.remember_review(initial)
                    state = dispatch.stopped_state()
                    state.selected = deepcopy(move)
                    raise StoppedReview("Home selection needs review: "+initial["reason"],0,state)
                time.sleep(.025)
        initial_result=forecast_case(make_case(layout,base,move,first_transfer,number,cubes,
                                     home_sample=dispatch.home_joint_sample),layout, **dispatch.preview_options)
        if resume_key is None and rolling:
            dispatch.departure_review = HomeObstacleReview(first_transfer, initial_result)
        write_json(folder/"twin_01_before_vm.json",dict(cubes=cubes,prediction=initial_result))
        report.update(digital_twin=initial_result,twin_pending=False)
        if rolling:
            report["plan"]["moves"]=[move]
            report["base_transfers"]=[asdict(first_transfer)]
        if initial_result["blocked"]:
            hold=hold_detail(move,"before_vm",initial_result,number)
            report.update(preflight_passed=False,motion_blocker=hold["reason"])
            record_twin_hold(folder,hold,"STACK_SESSION_NOT_STARTED")
            write_json(folder/"command_result.json",dict(complete=False,status="NOT_STARTED",
                                                         stop_reason=hold["reason"],digital_twin=hold))
        write_json(folder/"preflight.json",dict(read_json(folder/"preflight.json"),**report),replace=True)
        if initial_result["blocked"]:
            if supervised:
                state = dispatch.stopped_state()
                state.assistance = hold
                raise StoppedReview(hold["reason"], 0, state)
            return 2
    pending = None

    use_home_task = bool(supervised and twin_enabled and dispatch.station_preview)
    if red_trial and not use_home_task:
        raise ValueError("Red trial requires verified Home-to-Home operation")
    if green_trial and not use_home_task:
        raise ValueError("S4 green trial requires verified Home-to-Home operation")
    if nominal and not use_home_task:
        raise ValueError("Nominal stack requires verified Home-to-Home operation")
    task = None

    def home_inspection(*,stopped=False):
        options={"stopped_base":stopped_base} if stopped and number==1 and stopped_base else {}
        check = dispatch.inspection(move,**options)[1]
        if resume_key is not None and number==1 and check["valid"]:
            evidence = check["evidence"]
            samples = evidence.get("role_observations",evidence["window_observations"])
            if (len(samples) != 7 or samples[0]["observed_at_s"] < row["first_exposure_s"]
                    or any(match_observed_positions(row, sample, dispatch.tol) is None for sample in samples)):
                prior = dispatch.inventory.get("collaboration_review",{}).get("report",{})
                turn = prior.get("question",{}).get("collaboration_turn",{})
                changed = (turn.get("action")=="last_blue" and turn.get("site")==move["site"]
                           and move["color"]=="blue" and move["layer"]==3)
                return dict(check, valid=False, retry=False, reason="New or conflicting observation after RESUME",
                            last_blue_changed=changed)
        return check

    def commit_task(path, index, at_work):
        nonlocal task
        if (path != active_transfer or index != number or task is not None
                or (at_work and (resume_key is None or number != 1))):
            raise ValueError("Unbound, repeated or out-of-order Home transfer")
        if red_trial:
            red_trial.check_depths(confirmed)
            red_trial.require(move)
        if green_trial:
            if number!=1 or at_work:
                raise ValueError("S4 green may only depart once from station Home")
            green_trial.require(layout,move,confirmed)
        if nominal:
            nominal.require(layout,move,confirmed)
        check = home_inspection(stopped=not at_work)
        if not check["valid"]:
            if number == 1 and pending_until is not None:
                # Remain within the same stopped station loop and deadline.
                # Never substitute the earlier READY or RESUME window.
                if check.get("base_recheck") and check.get("retry") and time.monotonic()<pending_until:
                    with (folder/"home-base-recheck.jsonl").open("a",encoding="utf8") as log:
                        print(json.dumps(check["base_recheck"],allow_nan=False),file=log)
                    return check
                return dict(check,retry=False)
            return check
        try:
            prepared = HomeTask(layout,geometry,dispatch.inventory,move,check,camera_centers={},
                                home_ots_mm=dispatch.home_ots_mm,now=time.monotonic(),number=number,
                                origin="work_resume" if at_work else "station_home")
            review = dispatch.departure_review
            retry = twin.commit_home(prepared,path,review=review)
            if retry is not None:
                with (step/"home-obstacle-review.jsonl").open("a", encoding="utf8") as log:
                    log.write(json.dumps(retry["obstacle_review"], allow_nan=False)+"\n")
                return retry
        except UnboundObservation as exc:
            # The station loop enforces the original camera deadline and
            # verified stopped receipt. No task or transition exists yet.
            if at_work or (resume_key is not None and number == 1):
                raise
            return dispatch.map_conflict(exc,check,folder,number,"commit")
        if red_trial:
            red_trial.commit(move)
        if green_trial:
            green_trial.commit(layout,move,confirmed)
        try:
            feed.begin_transition()
        except RuntimeError as exc:
            # A camera callback can arrive during the twin calculation.
            veto = feed.external_obstacle() if hasattr(feed,"external_obstacle") else None
            if veto and str(exc)==veto["reason"] and not at_work and not red_trial and not green_trial:
                return dict(valid=False,retry=False,reason=veto["reason"],external_veto=veto)
            raise
        task = prepared
        write_json(step/"home_task.json",dict(task.record(path),scene_policy="home_to_home"))
        display_transfer(path, move)
        print(f"{'RESUME' if at_work else 'HOME'} | Task {number}: {move['color']} "
              f"{move['object_id']} -> {move['site']} L{move['layer']} | Verify on return.",flush=True)
        return check

    def verify_startup():
        if not use_home_task:
            return home_inspection()
        # The physical sweep uses current encoders and the committed Home scene.
        return task_handoff(twin, task, active_transfer, number, move, feed)

    fences={}
    def review(phase):
        after=None
        if use_home_task:
            check = frozen_task_check(twin, task, active_transfer, number, move, feed, phase)
        else:
            if twin is not None and phase in ("above_source","down_to_source"):
                after=fences.setdefault((number,phase),time.monotonic())
            check = dispatch.inspection(move,checkpoint=phase,after=after)[1]
        if use_home_task and not check["valid"] and not check["retry"]:
            # A failed camera or reference change must retain its own fatal
            # cause. It is not an arm-path veto or an operator-clearable hold.
            return check
        if twin is not None:
            result = twin.poll(check,dispatch.inventory,move,active_transfer,number,phase)
            if supervised and twin.hold:
                dispatch.remember_review(check)
            return result
        return check

    def verify():
        return review("power" if number == 1 else "before_stack_next")

    def verify_descent():
        check = review("down_to_source")
        if check["valid"]:
            feed.begin_transfer(move["site"])
        return check

    def confirm_and_plan(finished):
        nonlocal goal_confirmed, reviewed_goal, demo_card, layout
        # This worker only observes and plans. The control thread keeps servicing
        # heartbeats and the stop key while fresh exposures arrive.
        dispatch.pending_placement = deepcopy(move)
        if shared:
            shared.update("VERIFYING",move=move)
        write_json(step/"command_result.json", dict(complete=True,
                   status="returned_station_home" if dispatch.station_preview else "returned_overhead",
                   requested_site=move["site"], layer=move["layer"]))
        after, check = feed.wait_local(args.wait_seconds, geometry, move, placed=True, after=finished, cancel=cancel,
                 **({"review_inventory":dispatch.inventory} if has_named_review(dispatch.inventory) else {}))
        if cancel.is_set():
            # The camera condition is released here. Write once, including when
            # cancellation arrived just as wait_local returned a matching row.
            evidence = dict(scope="placement", site=move["site"], layer=move["layer"], stable_cohorts=None)
            if not check["valid"]:
                evidence.update(check.get("evidence") or {})
            reason = "Camera wait cancelled before confirmation" if check["valid"] else check["reason"]
            write_json(step/"camera_result.json", dict(placement_seen=False, cancelled=True,
                       after_transfer_monotonic_s=finished, scene=None,
                       camera_check=dict(valid=False, retry=False, reason=reason, evidence=evidence)))
            raise ValueError("Batch stopped while awaiting camera confirmation")
        receipt = None
        if after is not None and nominal and move["layer"]==1:
            from holosync.stack9_layer_review import nominal_red_receipt
            receipt = nominal_red_receipt(layout,geometry,dispatch.inventory,move,check,after=finished)
            if not receipt:
                after = None
                check = dict(check, valid=False, review_requested=True,
                             reason="Red placement or original source needs stopped review")
        write_json(step/"camera_result.json", dict(placement_seen=bool(after), after_transfer_monotonic_s=finished,
                   scene=after, camera_check=check, **({"measured_layer":receipt} if receipt else {})))
        if green_trial:
            green_trial.observe(layout,move,(check.get("evidence") or {}).get("window_observations",()),
                                after=finished,accepted=after is not None and check["valid"],
                                reason=check.get("reason"))
        if red_trial:
            window = (check.get("evidence") or {}).get("window_observations",())
            if after is None:
                red_trial.awaiting_review(move,window)
            else:
                red_trial.record(move,window,source="camera")
        if after is None:
            if supervised and check.get("review_requested"):
                dispatch.remember_review(check)
                raise VisionReview(f"Transfer {number} placement needs review: {check['reason']}")
            raise ValueError(f"Transfer {number}: placement not confirmed by fresh camera evidence: {check['reason']}")
        placements.append(dict(part=number, site=move["site"], layer=move["layer"],
                               color=move["color"], object_id=move["object_id"]))
        confirmed[move["site"]] = move["layer"]
        tail = queue[1:]
        levels = " ".join(f"{site}={confirmed[site]}/3" for site in sorted(confirmed))
        print(f"Camera confirmed transfer {number} | {levels}", flush=True)
        dispatch.record_placement(move, after, check)
        if receipt:
            from holosync.stack9_reviewed_layout import reviewed_layout
            receipts=dispatch.inventory.setdefault("layer_reviews",{})
            receipts[move["site"]]=receipt
            layout=reviewed_layout(layout,receipts)
            feed.adopt_reviewed_layout(layout)
            dispatch.layout=twin.layout=layout
        if nominal:
            nominal.record(layout,move,check["evidence"]["measured_roles"][-1],
                           source="camera",stamp=after["observed_at_s"],observation=after)
        if collab:
            collab.placed(move,after["observed_at_s"],"camera")
        if shared:
            shared.update("PLACED",inventory=dispatch.inventory,depths=confirmed,move=move,holds=dispatch.holds)
        if collab and use_home_task:
            from holosync.stack9_resume_scene import save_placement_progress
            save_placement_progress(folder,step,number,dispatch.inventory,collab.releases,
                                    confirmed,after["observed_at_s"])
        if rolling and use_home_task:
            from holosync.stack9_boundary import after_placement, demo_pause, publish_changes
            # The same stopped Home observations can disprove a different
            # previously settled location. Never adjust the task in flight.
            evidence = check.get("evidence",{})
            if collab and move["color"]=="green" and not dispatch.holds:
                from holosync.stack9_collaboration import pending_green_check
                demo_card = pending_green_check(collab,layout,dispatch.inventory,
                                                evidence.get("window_observations",()))
                if demo_card:
                    dispatch.remember_review(check)
                    write_json(step/"demo-pause.json",demo_card)
                    raise VisionReview("Verify the remaining green at Home. Do not repeat the placement.")
            try:
                change = after_placement(layout,dispatch.inventory,evidence,after=finished,now=time.monotonic())
            except Inconclusive as exc:
                dispatch.remember_review(check)
                raise VisionReview(f"Scene changed at Home. Check the new locations. {exc}") from exc
            if change and change.events:
                dispatch.inventory = change.inventory
                publish_changes(step,shared,change,dispatch.holds,source="home_return")
                raise VisionReview("Unexpected scene change at Home. Inspect before resuming.")
            if not dispatch.holds and (args.max_moves is None or number<args.max_moves):
                demo_card = (collab.card(layout,dispatch.inventory) if collab else
                             demo_pause(shared,layout,move,evidence,confirmed))
                if demo_card:
                    write_json(step/"demo-pause.json",demo_card)
                    raise VisionReview(f"Demo pause after {demo_card['count']} verified placements")
        if rolling and any(level < 3 for level in confirmed.values()):
            if green_trial or (args.max_moves is not None and number >= args.max_moves) or (red_trial and red_trial.finished):
                return [],None,None
            current,tail=dispatch.choose_progress(confirmed,motion=context[0],home_sample=lambda:twin.home_sample,
                after=finished,cancel=cancel,timeout=args.wait_seconds,folder=folder,number=number+1,
                **({"red_trial":red_trial} if red_trial else {}),
                **({"nominal_policy":nominal} if nominal else {}))
        elif not tail:
            # A confirmed stack can only contribute to the terminal verdict
            # after the last separate physical placement check has passed.
            merge = (supervised and not dispatch.pending_placement and not dispatch.holds
                     and dispatch.inventory.get("completed_stacks"))
            final = feed.wait(args.wait_seconds, after=finished, final=True, cancel=cancel, hold=not supervised,
                              **({"completion_inventory":dispatch.inventory} if merge else {}))
            if final and final.get("scope")=="human_reviewed_goal":
                reviewed_goal = final["stack_states"]
            write_json(folder/"final-scene.json", dict(complete=bool(final), scene=final,
                       after_transfer_monotonic_s=finished))
            if final is None:
                if supervised and not cancel.is_set():
                    raise VisionReview("Final stack order not confirmed")
                raise ValueError("Final RGB stacks not confirmed by fresh camera observations")
            goal_confirmed = True
            return [], None, None
        if args.max_moves is not None and number >= args.max_moves:
            return tail, None, None
        if not rolling:
            current, tail = dispatch.choose(tail, confirmed, after=finished, cancel=cancel, timeout=args.wait_seconds,
                                            bounded=supervised)
        if not tail:
            write_json(folder/"final-scene.json", dict(complete=True, scene=current, after_transfer_monotonic_s=finished))
            goal_confirmed = True
            return [], None, None
        candidate = tail[0]
        if nominal:
            nominal.require(layout,candidate,confirmed)
        if red_trial:
            red_trial.require(candidate)
        transfer = build_transfer(candidate, layout, *context[0])
        next_step = save_move(folder, number+1, current, candidate, transfer, context[1])
        if shared:
            shared.update("PROCESSING",inventory=dispatch.inventory,depths=confirmed,
                          move=candidate,holds=dispatch.holds)
        return [candidate, *tail[1:]], transfer, next_step

    def advance():
        nonlocal pending, queue, number, move, step, active_transfer, task
        if pending is None:
            # _station_batch calls advance only after the full transfer
            # and the verified stop at observation Home.
            finished = time.monotonic()
            if use_home_task:
                if (task is None or twin.committed is not None or twin.last_part != number
                        or not feed.in_transition):
                    raise ValueError("Incomplete Home task cannot confirm a placement")
                task = None
                feed.end_transition(finished)
            pending = worker.submit(confirm_and_plan, finished)
            return None
        if not pending.done():
            return None
        queue, transfer, next_step = pending.result()
        pending = None
        if next_step is None:
            return "complete"
        number += 1
        step, move = next_step, queue[0]
        active_transfer=transfer
        return transfer

    demo_card = None
    if shared:
        shared.update("PROCESSING",inventory=dispatch.inventory,depths=confirmed,move=move,holds=dispatch.holds)
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="stack-placement") as worker:
        if twin_enabled:
            sink=preview_sink()
            twin=TwinGate(folder,layout,context[0][0],worker,live=True,
                          **({"preview_sink":sink} if sink else {}))
        try:
            result = execute_stack_batch(first_transfer, allow_enable=False, verify_scene=verify,
                                         verify_startup=verify_startup, verify_descent=verify_descent,
                                         advance=advance, folder=folder,
                                         **(dict(verify_approach=lambda: review("above_source"),
                                                 on_home_sample=twin.observe_home) if twin else {}),
                                         **(dict(new_work_session=twin.new_work_session) if twin and dispatch.station_preview else {}),
                                         **(dict(commit_task=commit_task) if use_home_task else {}),
                                         **(dict(resume_key=resume_key) if resume_key is not None else {}),
                                         home_receipt=home_receipt)
        finally:
            display_transfer()
            cancel.set()
    if twin is not None and twin.hold:
        record_twin_hold(folder,twin.hold,result.get("status","UNKNOWN"))
        result.update(complete=False,digital_twin=twin.hold)
    # The next pick can time out after its predecessor was already observed in
    # place. Keep that receipt even if the motion session never reached STACK_NEXT.
    if result.get("verified_placements", []) != placements:
        result["verified_placements"] = placements
        write_json(folder/"motion-result.json", result, replace=True)
    result["goal_confirmed"] = goal_confirmed
    if reviewed_goal:
        result["stack_states"] = reviewed_goal
    write_json(folder/"command_result.json", result)
    if not result["complete"]:
        if not (step/"command_result.json").exists():
            step_result = dict(complete=False, status=result["status"], stop_reason=result.get("stop_reason"),
                               requested_site=move["site"], layer=move["layer"])
            if result.get("transfer_number") == number:
                for field in ("controller_status_before_stop", "stop_diagnostic"):
                    if result.get(field):
                        step_result[field] = result[field]
            write_json(step/"command_result.json", step_result)
        print("Batch stopped:", result.get("stop_reason") or result["status"], flush=True)
        if green_trial:
            print("S4 | Trial ended without a verified result. No retry or further transfer.",flush=True)
            return 2
        if (use_home_task and result.get("verified_stopped_review") is True
                and result.get("status")=="NOT_STARTED" and number==result.get("transfer_number")==1
                and not red_trial and not green_trial and task is None and not feed.in_transition
                and result.get("acknowledged")==[] and result.get("verified_placements")==[]
                and (result.get("external_veto") or result.get("last_blue_changed")
                     or (result.get("remote_stack_review") and stopped_base and stopped_base.remote))
                and result.get("home_joint_sample")):
            from tools.stack9_link import require_stopped
            require_stopped()
            state = dispatch.stopped_state()
            state.home_joint_sample = result["home_joint_sample"]
            state.external_veto = deepcopy(result.get("external_veto"))
            if result.get("remote_stack_review"):
                state.selected=deepcopy(move)
            elif not state.external_veto:
                from holosync.stack9_collaboration import last_blue_card
                state.demo_pause = last_blue_card(layout,state.inventory)
                if not state.demo_pause or state.demo_pause["site"]!=move["site"]:
                    return 2
            raise StoppedReview(result["stop_reason"],0,state)
        if supervised and result.get("clean_handoff_stop") is True:
            # A separate, stopped human review may request DONE exposures.
            # This does not approve a placement or resume any motion.
            if use_home_task:
                feed.end_transition(time.monotonic())
            state = dispatch.stopped_state()
            state.demo_pause = demo_card
            if task is not None or read_json(step/"command_result.json").get("complete") is False:
                state.selected = deepcopy(move)
            if task is not None and task.last_conflict:
                state.conflict = deepcopy(task.last_conflict[1])
            elif task is not None and task.unresolved and "two-view" in result["stop_reason"].lower():
                state.conflict = deepcopy(task.unresolved)
            state.home_joint_sample = result["home_joint_sample"]
            state.assistance = None if state.conflict else result.get("digital_twin") or dispatch.deferred_hold
            raise StoppedReview.from_result(result,state)
        if supervised:
            print("RUN ENDED | No takeover. DONE / RESUME unavailable. "
                  "Keep out and verify the stop and tool state locally.", flush=True)
        return 2
    if green_trial:
        from tools.stack9_link import require_stopped
        require_stopped()
        green_trial.verify_stop(result,dispatch.pending_placement)
        print("S4 | Station Home stop verified. No further transfer.",flush=True)
        return 0
    if red_trial and red_trial.finished:
        from tools.stack9_link import require_stopped
        require_stopped()
        if (result.get("status")!="STOP_CONFIRMED" or result.get("phase")!="COMPLETE"
                or result.get("exit_code")!=0 or not result.get("station_home_sample")
                or result.get("controller_status_before_stop") or dispatch.pending_placement):
            raise ValueError("Missing clean station Home stop at end of red trial")
        print("RED | Three placements verified. Stopped at Home. No green or blue transfer.",flush=True)
        return 0
    if goal_confirmed and shared:
        shared.verified(reviewed_goal)
    if goal_confirmed and reviewed_goal:
        print("COMPLETE | Operator + cameras |", reviewed_goal,flush=True)
    elif goal_confirmed:
        print("COMPLETE | camera-confirmed R/G/B placements at every site", flush=True)
    elif resume_key is not None and report.get("single_step"):
        print("RESUME ONE | 本步已回 Home 并通过相机复核，单步授权已用完。未确认整批完成。",flush=True)
        if supervised and any(v<3 for v in confirmed.values()):
            # Return control to the stopped review loop, with no active grant.
            from tools.stack9_link import require_stopped
            require_stopped()
            if (result.get("status")!="STOP_CONFIRMED" or result.get("phase")!="COMPLETE"
                    or result.get("exit_code")!=0 or len(placements)!=1 or not result.get("home_joint_sample")
                    or result.get("controller_status_before_stop") or dispatch.pending_placement):
                raise ValueError("No clean stopped Home receipt after single transfer")
            state = dispatch.stopped_state()
            state.home_joint_sample = result["home_joint_sample"]
            raise StoppedReview("Single transfer verified. Review the remaining task at Home.",1,state)
    else:
        left=sum(3-level for level in confirmed.values()) if rolling else len(queue)
        print(f"Verified {number} transfer(s). Remaining moves: {left}", flush=True)
    return 0


def configure_image_evidence(cfg, folder, hz, layout, *, mode):
    if hz == 0:
        return
    evidence = folder/"images"
    cfg["acquisition"].update(d1_evidence_dir=str(evidence.resolve()), d1_evidence_hz=hz)
    source_root = Path(__file__).resolve().parents[1]
    sources = ("tools/rizon_stack9.py", "holosync/stack9_camera.py", "holosync/color_sort_hardware.py",
               "holosync/camera_worker.py", "holosync/d1_images.py", "holosync/cube_multiview.py",
               "holosync/camera_journal.py", "holosync/camera_rates.py",
               "holosync/stack9_progress.py", "holosync/stack9_resume_scene.py",
               "holosync/stack9_covered_base.py",
               "holosync/stack9_local.py", "holosync/stack9_scene.py", "tools/rizon_stack9_session.py",
               "holosync/stack9_human_review.py", "holosync/stack9_support_evidence.py",
               "holosync/stack9_completion.py", "holosync/stack9_cross_view.py",
               "holosync/stack9_restore.py", "holosync/stack9_checkpoint.py",
               "holosync/stack9_red_trial.py", "holosync/stack9_red_offsets.py",
               "holosync/stack9_green_trial.py", "holosync/stack9_green_checkpoint.py", "holosync/twin_s4.py",
               "holosync/stack9_nominal.py","holosync/stack9_reviewed_layout.py","holosync/stack9_layer_review.py",
               "holosync/stack9_collaboration.py","holosync/stack9_collaboration_restart.py",
               "holosync/stack9_collision_demo.py","holosync/stack9_base_recheck.py",
               "holosync/stack9_state_log.py",
               "holosync/stack9_remote_evidence.py",
               "holosync/stack9_observation_scope.py",
               "holosync/stack9_boundary.py","holosync/stack9_disturbance.py",
               "tools/stack9_takeover.py", "tools/stack9_review_notice.py",
               "holosync/stack9_shared.py", "holosync/stack9_transport.py",
               "holosync/color_sort.py", "holosync/server.py",
               "holosync/stack9_home_task.py", "tools/stack9_review_display.py",
               "holosync/stack9_incremental.py","holosync/stack9_twin.py","holosync/stack9_relocation.py",
               "holosync/stack9_column.py","holosync/stack9_pick_plan.py","holosync/stack9_scope.py","holosync/stack9_hold.py",
               "holosync/twin_body_check.py","holosync/twin_inventory.py","holosync/twin_archive.py",
               "holosync/twin_tool.py","holosync/rizon_stack9_motion.py","holosync/rgb_stack9.py",
               "holosync/stack9_console.py","tools/rizon_station_route.py","holosync/stack_qr.py",
               "holosync/twin_arm.py","robot/three_pick/session.cpp","tools/rizon_three_pick.py",
               "tools/stack9_link.py","tools/stack9_station_task.py","robot/three_pick/launch.sh","holosync/cube_arm_evidence.py",
               "holosync/home_recovery_geometry.py",
               "holosync/research_workflow.py", "holosync/research_fusion.py")
    encoding = "native RGB JPEG"
    if cfg.get("frontend", {}).get("parallel_depth"):
        sources += ("holosync/parallel_depth.py", "holosync/cube_depth_support.py")
        encoding += "; optional native optical depth PNG in mm (0 invalid)"
    rig = Path(cfg["observer_rig_path"])
    write_json(evidence/"manifest.json", dict(schema_version=1, mode=mode, requested_hz_per_camera=hz,
               started_at=datetime.now().astimezone().isoformat(), python=sys.version.split()[0],
               source_sha256={name:sha256((source_root/name).read_bytes()).hexdigest() for name in sources},
               rig_path=str(rig), rig_sha256=sha256(rig.read_bytes()).hexdigest(),
               config=cfg, layout=layout, encoding=encoding,
               frame_index="<sensor_id>/frames.jsonl", writer_counts="<sensor_id>/summary.json"))


def run(args, folder):
    geometry = read_json(DEFAULT_STATION)["robot"]["gripper_geometry"]
    layout = load_layout(LAYOUTS[getattr(args,"layout","original")])
    if getattr(args,"layout",None)=="surveyed":
        from holosync.stack9_station_profile import survey_for
        survey_for(layout)
        print("12 cubes | surveyed S1-S4 | local panel heights | Home Z 160 mm | fixed QR registration",flush=True)
    elif layout.get("layout_kind") == "dual_qr" and layout.get("layout_evidence", {}).get(
            "goal_zone", {}).get("kind") == "A-B interstice":
        print("12 cubes | S1-S4 on the 60 mm pitch centerline between QR A/B. "
              "Fixed OTS sites | work surface -1.0 mm.", flush=True)
    elif layout.get("layout_kind") == "dual_qr":
        print("12 cubes | camera 1: S1/S2 on upper QR A, S3/S4 on lower QR B, left to right. "
              "Fixed OTS sites | work surface -1.0 mm.", flush=True)
    elif len(layout["sites"])==4:
        points = {None:"center", "top_left":"top-left", "top_right":"top-right",
                  "bottom_left":"bottom-left", "bottom_right":"bottom-right"}
        print("12 cubes | camera 1 clockwise from top left | "+" ".join(
            f"{s['id']}=Tag{s['tag_id']}/{points[s.get('tag_corner')]}" for s in layout["sites"]),flush=True)
        if layout["sites"][0]["tag_id"]==5:
            print("S1/S2 outside nominal reach | anticipate manual placements after independent robot work.",flush=True)
    if not args.replay:
        if args.run and layout.get("layout_kind") == "dual_qr":
            print("Using saved S1-S4 | Live QR verification is separate (--check).", flush=True)
        cfg = configuration(rig_path=args.rgb_rig, full_view=True, frontend_mode="rgb_multiview",
                            rgb_resolution="1920x1080", layout=layout,
                            parallel_depth=not (args.s1_red_trial or args.rgb_only))
        check_camera_reference(cfg, layout)
        configure_image_evidence(cfg, folder, args.image_hz, layout, mode="run" if args.run else "check")
    try:
        state, registration = motion_context(layout, geometry, s1_red_trial=args.s1_red_trial, s1_session=args.s1_session,
                                             direct=not args.s1_red_trial)
        context = (state, registration, None)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        context = (None, None, str(exc))
    if getattr(args,"digital_twin",False):
        from holosync.stack9_twin import check_model
        if context[0] is None:
            raise ValueError("Digital Twin needs a valid motion context: "+context[2])
        check_model(layout,geometry,read_json(DEFAULT_STATION)["robot"]["configured_tcp"],context[0][2])
        origin = "measured Home joints" if args.run else "nominal joint estimate"
        print(f"TWIN ON | {origin} | Transfers only. No entry Home prediction or person tracking.",flush=True)
    if getattr(args,"nominal_stack",False):
        from holosync.stack9_nominal import NominalStack
        args.nominal_policy = NominalStack(layout,folder)
        if getattr(args,"collaboration_demo",False):
            from holosync.stack9_collaboration import CollaborationDemo
            if args.run:
                args.collaboration=CollaborationDemo(folder)
            print("COLLABORATION | Three stopped reviews: last green, three loose blues, S4 recovery. "
                  "No person detection. DONE never starts motion.",flush=True)
        print("NOMINAL STACK | Original S1-S4 commands. "
              "All red, all green, S4 blue first, then remaining blues.",flush=True)
    if getattr(args,"recheck_bases_from",None):
        from holosync.stack9_progress import load_progress
        args.base_history = load_progress(args.recheck_bases_from,layout,context[1],
                                               rig_path=Path(cfg["observer_rig_path"]))
        print("BASE RECHECK | Verify empty tool and clear Home route. All 12 cubes must match. "
              "No prior command or motion grant loaded.",flush=True)
    if getattr(args,"resume_session",None):
        from holosync.stack9_checkpoint import load_checkpoint
        if not (args.run and args.digital_twin and args.stack9_trial and not args.s1_red_trial):
            raise ValueError("Checkpoint requires a supervised stack batch")
        if getattr(args,"collaboration_demo",False):
            from holosync.stack9_collaboration_restart import load_collaboration_checkpoint, restore_progress
            args.restart = load_collaboration_checkpoint(args.resume_session,layout,context[1],
                                                        rig_path=Path(cfg["observer_rig_path"]))
            pause = args.restart.get("demo_pause") or {}
            if pause.get("kind")=="collision_demo" and not args.collision_demo:
                raise ValueError("Clearance recovery requires --collision-demo")
            restore_progress(args.restart,args.collaboration,args.nominal_policy)
            review = (f"Check {args.restart['pending']['site']} release, then verify the remaining green"
                      if args.restart.get("pending_turn") else f"Review {pause['stage']}/3")
            print(f"COLLABORATION RESTORE | {len(args.collaboration.releases)} previous placements. "
                  f"{review} at Home. Do not repeat the move.",flush=True)
        elif getattr(args,"green_s4_trial",False):
            from holosync.stack9_green_checkpoint import load_green_checkpoint
            from holosync.stack9_green_trial import GreenTrial
            args.restart = load_green_checkpoint(args.resume_session,layout,context[1],
                                                 rig_path=Path(cfg["observer_rig_path"]))
            args.green_trial = GreenTrial(layout,args.restart,folder)
            print("S4 GREEN | Original target, one move only. Verify all four red bases at Home. "
                  "No Quest or person tracking.",flush=True)
        else:
            args.restart = load_checkpoint(args.resume_session,layout,context[1],rig_path=Path(cfg["observer_rig_path"]))
        if getattr(args,"red_repeatability",False):
            from holosync.stack9_red_trial import RedTrial
            args.red_trial = RedTrial(layout,args.restart,folder)
            print("RED TRIAL | Confirm S1 first. S2-S4 red bases only, once each. Fixed targets. "
                  "Do not move cubes during review.",flush=True)
        print("RESUME SESSION | Historical locations only. START returns to Home and opens the empty tool. "
              "Fresh camera and operator checks required before a new transfer.",flush=True)
    if args.replay:
        if load_layout(args.replay/"layout.json") != layout:
            raise ValueError("Archived and current stack layouts differ")
        archived = read_json(args.replay/"config.json")
        check_camera_reference(archived, layout)
        evidence = StationaryScene(layout, max_age_s=archived["fusion"]["scene_max_age_s"])
        with (args.replay/"frames.jsonl").open(encoding="utf8") as stream:
            for line in stream:
                evidence.add(json.loads(line))
        row = None
        if evidence.last_timestamp is not None:
            if not args.s1_red_trial:
                final = evidence.final_stacks(now=evidence.last_timestamp)
                if final:
                    return record_finished_scene(folder, final, "offline_replay", args, archived, context, layout)
                row = evidence.stationary_inventory(now=evidence.last_timestamp)
            else:
                row = evidence.stable(now=evidence.last_timestamp)
        report, transfers = inspect(layout, geometry, row or evidence.latest, stable=bool(row), context=context,
                            s1_red_trial=args.s1_red_trial, stack9_trial=args.stack9_trial,
                            local_check=lambda m: evidence.local_inspection(geometry, m, now=evidence.last_timestamp),
                            progress=getattr(args,"digital_twin",False))
        twin_preview(args,folder,layout,context,row,report,transfers,geometry=geometry)
        report.update(source="offline_replay", captures=evidence.total, correct_count=evidence.correct_count,
                      parallel_depth=archived.get("frontend", {}).get("parallel_depth", False))
        inspect_evidence = evidence.inspection if args.s1_red_trial else evidence.inventory_inspection
        report["camera_check"] = inspect_evidence(now=evidence.last_timestamp)[1]
        if row and row.get("scope") == "stationary_inventory_window":
            report["inventory_evidence"] = row
        write_json(folder/"preflight.json", report)
        show(report)
        if args.s1_red_trial or args.stack9_trial or getattr(args,"digital_twin",False):
            return 0 if row and (report["plan"]["status"] == "complete" or report["preflight_passed"]) else 2
        return 0 if row and report["plan"]["status"] in ("ready","complete") else 2

    width, height, fps = cfg["cameras"][0]["color_profile"]
    depth = "parallel depth 640x360 @ 30 Hz" if cfg.get("frontend", {}).get("parallel_depth") else "RGB only"
    print(f"Stack9 RGB request | {len(cfg['cameras'])} cameras | {width}x{height} @ {fps} Hz | {depth}", flush=True)
    if args.run and not args.s1_red_trial:
        if context[2] is not None:
            raise ValueError(f"Stack9 station configuration prevents Home entry: {context[2]}")
        from tools.rizon_stack9_session import stack9_home_control, bind_station_home
        from tools.rizon_three_pick import run_home_stage
        from tools.stack9_link import batch_link

        if getattr(args,"restart",None):
            print("断点恢复 | START 后回 Home 并张开空爪。请核对回位路径并保持人员撤离。"
                  "无人员检测。抵达后等待核验，抓放须另行授权。",flush=True)
        elif getattr(args, "digital_twin", False):
            print("AUTO ACTIVE after START | Keep everyone out, including at Home and WAIT VISION. "
                  "No person detection. Cube map fixed until return to Home. "
                  "Check direct paths from Home to source and from stack to Home manually. "
                  "Only a stopped takeover can ask for DONE.", flush=True)

        recording = (CameraFeed(cfg, layout, cohort_log=folder/"camera-status.log", record_only=True, isolated=True)
                     if args.image_hz else nullcontext())
        from holosync.stack9_shared import Stack9Session
        sharing = Stack9Session(folder,layout,host=getattr(args,"share_host",None),
                                port=getattr(args,"share_port",8765),
                                threshold=cfg.get("fusion",{}).get("manual_fail_threshold",.7))
        with sharing as shared, stack9_home_control(folder), recording as feed, batch_link(
                folder, allow_enable=args.enable, single_nrt=True, open_at_home=True) as link:
            args.stack9_shared = shared
            if feed is not None:
                link.bind_camera(feed, context[0][0])
                feed.wait_recording(args.wait_seconds)
            before_home = time.monotonic()
            home = run_home_stage(folder/"home", allow_enable=args.enable, stack9_home=context[0][1],
                                  station_return=True)
            if home["stack9_authorized"]:
                bind_station_home(home,folder,context[0][1])
            after_home = time.monotonic()
            if feed is not None:
                write_json(folder/"images"/"home.json", dict(
                    home_start_monotonic_s=before_home, home_end_monotonic_s=after_home,
                    status=home["status"], stop_reason=home.get("stop_reason"),
                    fusion_after_monotonic_s=after_home if home["stack9_authorized"] else None,
                    qr_verification_required=False))
            if not home["stack9_authorized"]:
                print("Stack9 stopped during Home entry:", home.get("entry_diagnostic")
                      or home.get("stop_reason") or home["status"], flush=True)
                return 2
            if feed is not None:
                feed.begin_inventory(after_home)
            if not getattr(args,"restart",None):
                print(f"HOME REACHED | Waiting for a fresh {cube_count(layout)}-cube inventory. Esc or Ctrl+C cancels.", flush=True)
            return run_live_scene(args, folder, cfg, layout, geometry, context, home, active_feed=feed)
    return run_live_scene(args, folder, cfg, layout, geometry, context)


def check_camera_stop(key):
    while char := key():
        if char in ("\x1b", "\x03", "\r", "\n"):
            raise KeyboardInterrupt


def record_finished_scene(folder, goal, source, args, cfg, context, layout):
    write_json(folder/"preflight.json", dict(source=source, stack_layout=layout, camera_stable=True, preflight_passed=False,
               camera_check=dict(valid=True, scope=goal.get("scope",goal_scope(layout)), evidence=goal),
               mode="run" if args.run else "check" if not args.replay else "replay",
               task="stack9_trial" if args.stack9_trial else "stack9", registration=context[1],
               rgb_rig=cfg.get("observer_rig_path"), parallel_depth=cfg.get("frontend", {}).get("parallel_depth", False),
               plan=dict(status="complete", moves=[], site_prefix_layers={s:3 for s in goal["rgb_stack_exposures_s"]}),
               goal_evidence=goal))
    write_json(folder/"final-scene.json", dict(complete=True, scene=goal))
    if getattr(args,"stack9_shared",None):
        args.stack9_shared.verified()
    print("COMPLETE | cameras verified all red/green/blue stacks.", flush=True)
    return 0


def run_live_scene(args, folder, cfg, layout, geometry, context, home_receipt=None, *, active_feed=None):
    cohort_log = folder/"camera-status.log"
    supervised = bool(home_receipt is not None and getattr(args, "run", False) and getattr(args, "digital_twin", False))
    # Only an independent --check measures QR displacement. A batch uses the
    # registered OTS goals and starts fusion at the post-Home exposure fence.
    qr_preflight = bool(getattr(args, "check", False) and layout.get("layout_kind") == "dual_qr")
    with (nullcontext(active_feed) if active_feed is not None else
          CameraFeed(cfg, layout, cohort_log=cohort_log,
                     record_only=home_receipt is not None or qr_preflight, isolated=True,
                     qr_preflight=qr_preflight)) as feed:
        if active_feed is None and home_receipt is not None:
            from tools.stack9_link import current
            if current() is not None:
                current().bind_camera(feed,context[0][0])
        if qr_preflight:
            feed.verify_qr(args.wait_seconds)
        elif active_feed is None and home_receipt is not None:
            # With --image-hz 0 acquisition starts after Home. Apply the same
            # exposure fence even if the SDK delivers buffered frames.
            feed.begin_inventory(time.monotonic())
        if getattr(args,"restart",None):
            from tools.stack9_takeover import supervise
            if not supervised or not home_receipt.get("stack9_authorized"):
                raise ValueError("Checkpoint review requires the verified Home entry")
            report = dict(task="stack9_trial",source="live_checkpoint_review",mode="run",stack_layout=layout,
                          registration=context[1],preflight_passed=False,motion_authorized=False,
                          checkpoint_source=args.restart["source"],motion_blocker="RESUME INVENTORY")
            write_json(folder/"preflight.json",report)
            return supervise(args,folder,feed,layout,geometry,context,home_receipt,None,report,
                             batch=run_batch,inspect=inspect,record_hold=record_twin_hold,
                             checkpoint=args.restart)
        history = getattr(args,"base_history",None)
        if history:
            from holosync.stack9_resume_scene import wait_recheck
            if home_receipt is None:
                layout,row = wait_recheck(feed,args.wait_seconds,layout,history)
            else:
                from tools.rizon_session import console_keys
                with console_keys(single_press=True) as key:
                    layout,row = wait_recheck(feed,args.wait_seconds,layout,history,
                                              check_stop=lambda: check_camera_stop(key))
                    check_camera_stop(key)
        elif args.s1_red_trial:
            row = feed.wait(args.wait_seconds)
        elif home_receipt is None:
            row = feed.wait(args.wait_seconds, inventory=True)
        else:
            from tools.rizon_session import console_keys

            # Only post-Home exposures enter fusion, even when recording the approach.
            with console_keys(single_press=True) as key:
                row = feed.wait(args.wait_seconds, check_stop=lambda: check_camera_stop(key), inventory=True,
                                hold=not supervised)
                check_camera_stop(key)
        if history:
            feed.adopt_reviewed_layout(layout)
            if supervised:
                args.collaboration.releases = deepcopy(history["releases"])
                args.collaboration.event("bases_rechecked",source=history["source"],
                                         levels=history["levels"],observed_at_s=row["observed_at_s"])
            print("BASE RECHECK OK | 12 current positions |",history["levels"],flush=True)
            if row.get("resume_observations"):
                print("HOLD SUPPORT |",", ".join(row["resume_observations"]),
                      "| Recheck before placing blue. Other green tasks may proceed.",flush=True)
        if row and row.get("scope") == goal_scope(layout):
            return record_finished_scene(folder, row, "live_rgb_multiview", args, cfg, context, layout)
        diagnostic = None
        scene = row
        if row is None:
            # Take the decision and its evidence from the same acquisition instant.
            row, diagnostic = feed.inspection(inventory=not args.s1_red_trial)
            evidence = diagnostic.get("evidence", {})
            scene = row or dict(status="no_fresh_scene", counts=evidence.get("counts", {}),
                                tracks=evidence.get("tracks", []), observed_at_s=evidence.get("last_exposure_s"))
        preview = None if args.run else lambda m: feed.local_inspection(geometry, m)
        report, transfers = inspect(layout, geometry, scene, stable=bool(row), context=context,
                                    s1_red_trial=args.s1_red_trial, stack9_trial=args.stack9_trial, local_check=preview,
                                    progress=getattr(args,"digital_twin",False),
                                    **({"nominal_policy":args.nominal_policy} if getattr(args,"nominal_policy",None) else {}))
        twin_preview(args,folder,layout,context,row,report,transfers,geometry=geometry)
        if diagnostic is not None:
            report["camera_check"] = diagnostic
        if row and row.get("scope") == "stationary_inventory_window":
            report["inventory_evidence"] = row
        if history:
            from holosync.stack9_reviewed_layout import registered_layout
            report.update(stack_layout=registered_layout(layout),base_recheck_source=history["source"],
                          rechecked_layers=history["levels"])
        report["parallel_depth"] = cfg.get("frontend", {}).get("parallel_depth", False)
        write_json(folder/"preflight.json", dict(report, source="live_rgb_multiview", mode="run" if args.run else "check",
                   rgb_rig=cfg.get("observer_rig_path", str(args.rgb_rig.resolve()) if args.rgb_rig else "active_station")))
        show(report)
        shared = getattr(args,"stack9_shared",None)
        if shared and row:
            plan = report["plan"]
            shared.update("READY" if report["preflight_passed"] else "OBSERVING",inventory=row,
                          depths=plan.get("site_prefix_layers") or None,
                          move=next(iter(plan.get("moves",())),None))
        if supervised and row and report["plan"]["status"] != "complete":
            from tools.stack9_takeover import supervise
            return supervise(args,folder,feed,layout,geometry,context,home_receipt,row,report,
                             batch=run_batch,inspect=inspect,record_hold=record_twin_hold)
        if not row:
            return 2
        if report["plan"]["status"] == "awaiting_goal":
            if home_receipt is not None:
                with console_keys(single_press=True) as key:
                    final = feed.wait(args.wait_seconds, final=True, hold=True, check_stop=lambda: check_camera_stop(key))
                write_json(folder/"final-scene.json", dict(complete=bool(final), scene=final))
                if final is not None:
                    report["plan"].update(status="complete", reasons=[])
                    report.update(source="live_rgb_multiview", mode="run", goal_evidence=final,
                                  rgb_rig=cfg.get("observer_rig_path"))
                    write_json(folder/"preflight.json", report, replace=True)
                    if shared:
                        shared.verified()
                    return 0
            return 2
        if report["plan"]["status"] == "complete":
            if shared:
                shared.verified()
            return 0
        if not args.run:
            from holosync.stack9_operator import display_preflight
            display_preflight(report)
            return 0 if report["preflight_passed"] else 2
        if not report["preflight_passed"]:
            return 2
        if not args.s1_red_trial:
            return run_batch(args, folder, feed, layout, geometry, context, row, report, home_receipt)
        from tools.rizon_stack9_session import execute_station_single
        from holosync.stack9_scene import single_red_outcome
        move = report["plan"]["moves"][0]
        step = save_move(folder, 1, row, move, transfers[0], context[1])
        result = execute_station_single(transfers[0], allow_enable=args.enable, folder=step,
                                  verify_scene=lambda: live_move_check(feed, layout, geometry, row, move,
                                                                      s1_red_trial=True))
        write_json(step/"command_result.json", result)
        if not result["complete"]:
            print("Transfer stopped. Inspect the workcell before starting a new session.")
            return 2
        finished = time.monotonic()
        after = feed.wait(args.wait_seconds, after=finished, predicate=lambda current: placement_seen(layout, row, current, move))
        last_scene = after or feed.current(newer_than=finished)
        outcome = single_red_outcome(layout, row, last_scene, move)
        write_json(step/"camera_result.json", dict(placement_seen=bool(after), after_transfer_monotonic_s=finished,
                   scene=last_scene, red_measurement=outcome))
        if outcome is not None:
            print("S1 red measurement | final OTS XYZ mm", np.round(outcome["observed_xyz_mm"],1).tolist(),
                  f"| planar error {outcome['planar_error_mm']:.1f} mm"
                  f" | signed height error {outcome['height_error_mm']:+.1f} mm")
        if after is None:
            print("Placement not confirmed by fresh camera evidence.")
            return 2
        print("Verified 1 transfer | S1 bottom red observed | trial finished.")
        return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Live cameras and offline arm geometry, including live QR verification for QR layouts. No VM or motion.")
    mode.add_argument("--replay", type=Path, help="Inspect an existing camera capture; no devices")
    mode.add_argument("--run", action="store_true", help="Full batch: START returns the empty tool to Home, opens it while stopped, then starts camera inventory with saved goals. No live QR scan.")
    p.add_argument("--enable", action="store_true",
                   help="Allow drive enable if needed. Full Stack9 still requires START + Enter for the entire run.")
    p.add_argument("--digital-twin",action="store_true",
                   help="One Home scene per complete pick and place. Verify on return. Stopped review via DONE, RESUME ONE or RESUME. No human sensing.")
    trial = p.add_mutually_exclusive_group()
    trial.add_argument("--s1-red-trial", action="store_true",
                   help="Only the observed red near S1 to its bottom layer using the frozen historical base correction")
    trial.add_argument("--stack9-trial", action="store_true",
                       help="Supervised stacking trial with the historical base and the S1 run in --s1-session")
    p.add_argument("--s1-session", type=Path, metavar="FOLDER",
                   help="Successful live S1 single-cube session used to check the trial tool and base correction")
    p.add_argument("--resume-session",type=Path,metavar="FOLDER",
                   help="Restore a stopped task with new Home evidence, named DONE and separate RESUME or RESUME ONE")
    p.add_argument("--recheck-bases-from",type=Path,metavar="SESSION",
                   help="Replay verified placements and require a matching fresh Home inventory before continuing")
    p.add_argument("--red-repeatability",action="store_true",
                   help="After named S1 confirmation measure only S2-S4 red base landings at the registered sites.")
    p.add_argument("--s4-green-trial",dest="green_s4_trial",action="store_true",
                   help="Recover the completed red trial and measure one green at the original S4 XY.")
    p.add_argument("--nominal-stack",action="store_true",
                   help="Fresh surveyed batch, original S1-S4 XY, predicted load shift and S4 blue first")
    p.add_argument("--collaboration-demo",action="store_true",
                   help="Surveyed demo with three stopped human turns, optional --resume-session and separate RESUME")
    p.add_argument("--collision-demo",action="store_true",
                   help="Inspect the obstructed loose blue before considering other blue picks")
    p.add_argument("--share-host", metavar="IP",
                   help="Bind the read-only color_sort_snapshot service to this local IP during a batch")
    p.add_argument("--share-port", type=int, default=8765,help="Stack9 observer WebSocket port (default 8765)")
    p.add_argument("--rgb-rig", type=Path, metavar="FILE",
                   help="Use this registered RGB camera rig for this live check or run")
    p.add_argument("--rgb-only", action="store_true",
                   help="Disable parallel measured depth in a live Stack9 check or run. S1 red already uses RGB only.")
    p.add_argument("--layout",choices=tuple(LAYOUTS),default="original",
                   help="surveyed: station01 measured panels and observation Home. between-tags: archived QR A/B. "
                        "qr: two sites per QR, surface 1 mm below survey. "
                        "corners: registered tag corners 17/12/30/35. "
                        "outer-centers and inset: alternative center-based comparisons.")
    p.add_argument("--max-moves", type=int, help="Optional test limit across sessions. Default: verify the goal state.")
    p.add_argument("--wait-seconds", type=float, default=25., help="Camera warmup / placement confirmation timeout")
    p.add_argument("--image-hz", type=float,
                   help="Native RGB samples per camera per second (batch --run defaults to 2, otherwise 0; 0 disables)")
    a = p.parse_args(argv)
    if a.collision_demo and not (a.run and a.collaboration_demo and a.digital_twin):
        p.error("--collision-demo requires --run --collaboration-demo --digital-twin")
    if a.collaboration_demo:
        if a.max_moves is not None:
            p.error("--collaboration-demo requires a batch without a move limit")
        a.nominal_stack=True
    if a.share_host is not None and (not a.run or a.s1_red_trial):
        p.error("--share-host requires a Stack9 batch --run")
    if not 1 <= a.share_port <= 65535:
        p.error("--share-port must be 1..65535")
    if a.digital_twin and a.s1_red_trial:
        p.error("--digital-twin requires the Stack9 batch workflow, not --s1-red-trial")
    if a.image_hz is None:
        a.image_hz = 2. if a.run and not a.s1_red_trial else 0.
    if not 0 <= a.image_hz <= 30 or (a.replay and a.image_hz):
        p.error("--image-hz must be 0..30 and positive rates require --check or --run")
    if (a.enable or a.max_moves is not None) and not a.run:
        p.error("--enable and --max-moves require --run")
    if a.s1_red_trial and a.max_moves not in (None, 1):
        p.error("--s1-red-trial permits exactly one transfer")
    if a.layout=="surveyed":
        if a.s1_session is not None or not a.stack9_trial or not a.digital_twin:
            p.error("Surveyed Stack9 requires --stack9-trial --digital-twin and no historic --s1-session")
    elif a.stack9_trial != (a.s1_session is not None):
        p.error("Use --stack9-trial together with --s1-session FOLDER")
    if a.recheck_bases_from and (not a.collaboration_demo or a.resume_session or (a.run and not a.image_hz)):
        p.error("--recheck-bases-from needs --collaboration-demo without --resume-session and recording in run mode")
    if a.resume_session and not (a.run and a.stack9_trial and a.digital_twin and a.image_hz>0):
        p.error("--resume-session needs --run --stack9-trial --digital-twin with image recording")
    if a.red_repeatability:
        if not a.resume_session or a.layout!="surveyed" or a.max_moves not in (None,3):
            p.error("--red-repeatability requires --layout surveyed and --resume-session, with a three-pick limit")
        a.max_moves = 3
    if a.green_s4_trial:
        if (not a.resume_session or a.layout!="surveyed" or a.max_moves not in (None,1)
                or a.red_repeatability or a.s1_red_trial):
            p.error("--s4-green-trial requires a stopped red session, --layout surveyed and one move")
        a.max_moves = 1
    if a.nominal_stack and (a.layout!="surveyed" or not (a.run or a.check)
                            or (a.resume_session and not a.collaboration_demo)
                            or a.green_s4_trial or a.red_repeatability or a.s1_red_trial):
        p.error("--nominal-stack requires surveyed --check or --run. Only a collaboration turn may resume.")
    if a.replay and (a.rgb_rig is not None or a.rgb_only):
        p.error("--replay reads already fused captures; --rgb-rig and --rgb-only are live camera options")
    if not 0 < a.wait_seconds < float("inf"):
        p.error("--wait-seconds must be finite and positive")
    if a.layout!="original" and (not a.digital_twin or a.s1_red_trial):
        p.error("Four-site layouts require --digital-twin in batch mode")
    if a.max_moves is not None and a.max_moves < 1:
        p.error("--max-moves must be positive")
    if a.s1_red_trial:
        a.max_moves = 1
    folder = ROOT/"artifacts/rgb_stack9"/("pick_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    folder.mkdir(parents=True)
    print("Session:", folder, flush=True)
    try:
        try:
            result = run(a, folder)
            if getattr(a,"collaboration",None):
                a.collaboration.finish(result==0)
        except (KeyboardInterrupt, Exception):
            ledger = getattr(a,"red_trial",None) or getattr(a,"green_trial",None) or getattr(a,"collaboration",None)
            if ledger:
                try:
                    ledger.finish(False)
                except Exception as log_error:
                    print(f"Could not finalize trial log: {log_error}", file=sys.stderr)
            raise
        if a.green_s4_trial and hasattr(a,"green_trial"):
            return a.green_trial.finish(result==0)
        if a.red_repeatability and hasattr(a,"red_trial"):
            return a.red_trial.finish(result==0)
        return result
    except KeyboardInterrupt:
        print("Stopped by operator.")
        return 130
    except (OSError, RuntimeError, KeyError, TypeError, ValueError) as exc:
        # Preserve the original exception even when no batch receipt could
        # be written, for example if selection failed after a clean Home stop.
        import traceback
        try:
            (folder/"host-error.log").write_text(traceback.format_exc(), encoding="utf8")
        except OSError:
            pass
        print(f"Stacking stopped: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
