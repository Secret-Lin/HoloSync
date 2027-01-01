"""Operator-owned camera-guided pick/place sessions for station01."""
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
import math
from pathlib import Path
import time

import numpy as np

from holosync.spatial import RigidTransform
from holosync.stack9_console import write_motion_message
from holosync.stack9_state_log import MotionAudit, MotionStateLog
from holosync.stack9_operator import display_action
from holosync.rizon_stack9_motion import Transfer
from holosync.station_init import DEFAULT_STATION, read_json, station_edit, write_json
from tools.rizon_home_first import angle
from tools.rizon_inward import check_pose, xyz
from tools.rizon_keyboard import KeyboardOperator, KeyboardTrial
from tools.rizon_session import console_keys
from tools.stack9_link import session_command
from tools.rizon_three_pick import LAUNCH, ROOT, STACK9_BATCH_FEATURE, STACK9_SPEED_NOTICE, run_session
from tools.rizon_vm import guest_address, ssh_command


# Only the live combined entry holds this lock across all motion phases.
_home_control_folder = ContextVar("stack9_home_control_folder", default=None)
_control_root = ContextVar("stack9_control_root", default=None)
_resume_request = ContextVar("stack9_resume_request", default=None)
_station_home = ContextVar("stack9_station_home", default=None)


def station_return_active():
    return _station_home.get() is not None


def direct_station():
    from tools import stack9_link
    link = stack9_link.current()
    return bool(link and link.single_nrt)


def review_pose_name():
    """Location in the last stop receipt. RESUME must verify it again."""
    station = _station_home.get()
    if station is None:
        return "overhead Home"
    return "work transition" if station["stopped_at_work"] and not direct_station() else "station Home"


def bind_station_home(receipt, folder, work):
    from tools.rizon_station_route import session_poses, verified_route
    folder = Path(folder).resolve()
    p = session_poses()
    if (_control_root.get()!=folder or _home_control_folder.get()!=folder or station_return_active()
            or not receipt.get("stack9_authorized")
            or not verified_route(receipt,folder/"home",p,False)):
        raise ValueError("No active and verified station Home entry")
    check_pose(work,p.home if direct_station() else p.work,.01,.001,"Unexpected grasp reference")
    sample=receipt["home_joint_sample"] if direct_station() else None
    from tools.stack9_link import current
    if getattr(current(),"open_at_home",False):
        from tools.stack9_home_open import open_after_home
        opening=open_after_home(folder,receipt,p)
        sample=opening["home_joint_sample"]
    _station_home.set(dict(initial=receipt, last_home=receipt, last_work=sample, stopped_at_work=False))


class VisionReview(ValueError):
    """A deliberate review request. Never convert transport/drive errors into this."""


@contextmanager
def stack9_home_control(folder):
    with station_edit(ROOT / "artifacts/rizon_sessions/rizon_control_or_probe"):
        token = _home_control_folder.set(Path(folder).resolve())
        root = _control_root.set(Path(folder).resolve())
        resume = _resume_request.set(None)
        station = _station_home.set(None)
        try:
            yield
        finally:
            _station_home.reset(station)
            _resume_request.reset(resume)
            _control_root.reset(root)
            _home_control_folder.reset(token)


def release_to_operator(receipt, folder, home):
    """Revoke an unused Home authorization even for an initial pre-VM veto."""
    folder = Path(folder).resolve()
    if _control_root.get() != folder:
        raise ValueError("No control lock for this handoff")
    if _home_control_folder.get() is not None:
        if _home_control_folder.get() != folder or not _verified_home(receipt, folder, home):
            raise ValueError("No clean stopped Home for intervention")
    _home_control_folder.set(None)
    _resume_request.set(None)


@contextmanager
def fresh_resume(folder, transfer, *, one=False, pending_until=None):
    """Bind the first transfer to this attempt. A deadline never grants more moves."""
    folder = Path(folder).resolve()
    if (_control_root.get() != folder.parent or _home_control_folder.get() is not None
            or _resume_request.get() is not None or transfer.home != transfer.overhead_home):
        raise ValueError("Resume requires the held station lock and an expired START")
    if one or pending_until is not None:
        now = time.monotonic()
        if pending_until is None or not now < pending_until <= now + StackOperator.camera_wait_s:
            raise ValueError("RESUME expired or missing its key-time deadline")
    key = object()
    token = _resume_request.set((key, folder, transfer, one, pending_until))
    try:
        yield key
    finally:
        _resume_request.reset(token)


def _verified_home(receipt, folder, home):
    if station_return_active():
        from tools.rizon_station_route import session_poses, verified_route
        p=session_poses()
        expected=p.home if direct_station() else p.work
        return (receipt is _station_home.get()["initial"] and verified_route(receipt,folder/"home",p,False)
                and receipt["stack9_authorized"] and math.dist(home.position,expected.position)<1e-5
                and abs(sum(x*y for x,y in zip(home.rotation,expected.rotation)))>1.-1.e-10)
    return (isinstance(receipt, dict) and receipt.get("mode") == "home-only"
            and receipt.get("home_profile") == "stack9-overhead"
            and receipt.get("target_tcp_base_m_xyzw") == [*home.position, *home.rotation]
            and receipt.get("home_stage_folder") == str(folder/"home")
            and receipt.get("complete") is True and receipt.get("stack9_authorized") is True
            and receipt.get("start_confirmed") is True and receipt.get("phase") == "COMPLETE"
            and receipt.get("status") == "STOP_CONFIRMED")


def _claim_home_start(receipt, folder, transfer):
    folder = Path(folder).resolve()
    if _home_control_folder.get() != folder:
        raise ValueError("Home handoff requires this run's active, unused control lock")
    if transfer.home != transfer.overhead_home or not _verified_home(receipt, folder, transfer.home):
        raise ValueError("Home handoff lacks this run's confirmed arrival and Stack9 authorization")
    _home_control_folder.set(None)


class StackOperator(KeyboardOperator):
    guest_feature = "CAMERA_STACK_V1"
    camera_wait_s = 3.
    start_prompt = ("Verify empty jaws, current support, transfer corridor and stop access. "
                    "START + Enter authorizes this one pick/place, including jaw power, close and release.")

    def __init__(self, trial, transfer, verify_scene, emit, record, *, allow_enable=False, record_check=None,
                 verify_startup=None, verify_descent=None, verify_approach=None):
        super().__init__(trial, emit, record, allow_enable=allow_enable)
        self.transfer = transfer
        self.verify_scene = verify_scene
        self.verify_descent = verify_descent
        self.verify_approach = verify_approach
        self.verify_startup = verify_scene if verify_startup is None else verify_startup
        self.next_index = 0
        self.part_number = 1
        self.record_check = record_check
        self.camera_wait_since = None
        self.camera_wait_reason = ""
        self.camera_checkpoint = None
        self.on_home_sample = None

    def _publish_home_sample(self):
        if self.on_home_sample is None:
            return
        sample = getattr(self,"state_joint_sample",None)
        if sample is None or sample["seq"] != self.seq:
            raise ValueError("Missing current Stack9 Home joint sample")
        check_pose(self.actual, self.transfer.overhead_home, 2., 1.,
                   "Joint seed requires measured overhead Home")
        self.on_home_sample(self.home_observation(sample))

    def home_observation(self, sample):
        return sample

    def action_target(self, action):
        return RigidTransform(action.position_base_m, self.target.rotation)

    def controller_stop_context(self):
        context = super().controller_stop_context()
        transfer = self.transfer
        action = None
        if self.next_index < len(transfer.actions) and transfer.actions[self.next_index].command == self.expected:
            action = transfer.actions[self.next_index]
        context.update(transfer_number=self.part_number, site=transfer.site, layer=transfer.layer,
                       color=transfer.color, object_id=transfer.object_id,
                       action_index=self.next_index if action is not None else None,
                       action_name=action.name if action is not None else None,
                       last_acknowledged_jaw_command=next((c for c in reversed(self.completed)
                                                          if c in ("OPEN", "CLOSE")), None))
        return context

    def validate_start(self, tcp):
        candidates = (self.transfer.home, self.transfer.overhead_home)
        nearest = min(candidates, key=lambda pose: math.dist(pose.position, tcp.position))
        check_pose(tcp, nearest, 2., 1., "Start from measured Home or the previous overhead return")

    def confirm_scene(self, checkpoint, now, *, allow_wait=False):
        # Separate evidence deadlines. Connection setup and controller settling
        # may not consume the next checkpoint's three seconds of live review.
        if checkpoint != self.camera_checkpoint:
            self.camera_checkpoint = checkpoint
            self.camera_wait_since = None
            self.camera_wait_reason = ""
        try:
            startup = checkpoint in ("before_vm", "before_enable", "before_start")
            if startup:
                reading = self.verify_startup()
            elif checkpoint == "above_source" and self.verify_approach is not None:
                reading = self.verify_approach()
            elif checkpoint == "down_to_source" and self.verify_descent is not None:
                reading = self.verify_descent()
            else:
                reading = self.verify_scene()
            if isinstance(reading, (bool, np.bool_)):
                reading = dict(valid=bool(reading), retry=False,
                               reason="matched" if reading else "selection differs or observation is stale")
            if (not isinstance(reading, dict) or type(reading.get("valid")) is not bool
                    or type(reading.get("retry")) is not bool or not isinstance(reading.get("reason"), str)):
                raise ValueError("Invalid camera check response")
        except (OSError, RuntimeError, TypeError, ValueError, KeyError) as exc:
            reading = dict(valid=False, retry=False, reason=f"camera check failed: {exc}")
        reason = reading["reason"]
        elapsed = now - self.camera_wait_since if self.camera_wait_since is not None else 0.

        def record(event, detail):
            if self.record_check is not None:
                checked_part = self.part_number + (1 if checkpoint == "before_stack_next" else 0)
                self.record_check(dict(seq=self.seq, time=now, part=checked_part, checkpoint=checkpoint, event=event,
                                       waited_s=elapsed, reason=detail, observation=reading))

        handoff = (self.verify_approach is not None and getattr(self, "from_home_stage", False)
                   and checkpoint in ("power", "before_stack_next", "above_source"))
        startup_review = (checkpoint in ("before_vm", "before_start") and allow_wait
                          and getattr(self, "station_transfer", False)
                          and getattr(self, "from_home_stage", False) and self.verify_approach is not None
                          and not self.resuming and not self.start_confirmed and not self.completed)
        evidence = reading.get("evidence", {})
        frozen = evidence.get("scope") == "home_task_frozen"
        label = "Digital Twin (Home scene)" if frozen else "Camera check"
        if not reading["valid"] and (not allow_wait or not reading["retry"]):
            record("refused", reason)
            if handoff and reason.startswith("TWIN HOLD |"):
                raise VisionReview(f"{label} {checkpoint}: {reason}")
            raise ValueError(f"{label} {checkpoint}: {reason}")
        age = evidence.get("age_ms")
        live_batch_wait = (getattr(self, "from_home_stage", False) and age is not None
                           and 0 <= age <= evidence.get("max_age_ms", -1))
        if (self.camera_wait_since is not None and elapsed >= self.camera_wait_s and live_batch_wait
                and (handoff or startup_review)):
            detail = self.camera_wait_reason if reading["valid"] else reason
            record("review", detail)
            raise VisionReview(f"Camera check {checkpoint} needs review after {elapsed:.2f} s: {detail}")
        if (self.camera_wait_since is not None and elapsed >= self.camera_wait_s
                and (not live_batch_wait or self.verify_approach is not None or checkpoint=="before_vm")):
            detail = self.camera_wait_reason if reading["valid"] else reason
            record("timeout", detail)
            raise ValueError(f"{label} {checkpoint} timed out after {elapsed:.2f} s: {detail}")
        if reading["valid"]:
            record("matched", reason)
            if self.camera_wait_since is not None:
                self.emit(f"{label} {checkpoint} matched after {elapsed:.2f} s.")
            self.camera_wait_since = None
            self.camera_wait_reason = ""
            return True
        if self.camera_wait_since is None:
            self.camera_wait_since = now
            record("waiting", reason)
            self.emit(f"{label} | {checkpoint} | checking path from measured joints" if frozen else
                      f"Waiting for fresh local evidence before {checkpoint}: {reason}"
                      if not self.verify_approach or reason == "Digital Twin checking planned sweep"
                      else f"WAIT VISION | AUTO ACTIVE - KEEP OUT | {checkpoint}: {reason}")
        self.camera_wait_reason = reason
        return False

    def done(self, line, now):
        if not self.pending or line != f"PK DONE {self.pending} {self.expected}":
            raise ValueError("Unexpected camera stack acknowledgment")
        operation = self.expected
        if operation == "ENABLE":
            return super().done(line, now)
        if operation == "START":
            if (not self.reference or self.start_checks != 3 or self.start_confirmed
                    or self.reference["sample_seq"] != self.seq):
                raise ValueError("Missing measured startup reference")
            p = self.reference["tcp_m_xyzw"]
            self.target = RigidTransform(p[:3], p[3:])
            self.validate_start(self.target)
            self.start_confirmed = True
            self.trial.phase = "TRANSFER"
        else:
            action = self.transfer.actions[self.next_index]
            if operation != action.command:
                raise ValueError("Action does not match transfer plan")
            if operation in ("POWER", "OPEN", "CLOSE"):
                self.blocked_until = now + .5
            self.next_index += 1
        self.completed.append(operation)
        self.pending = self.expected = None
        self.emit(line)

    def at_return(self, now, pong):
        self.trial.phase = "COMPLETE"
        return "STOP"

    def state(self, line, row, now, char=""):
        fields = line.split()
        if len(fields) != 11 or fields[:3] != ["PK", "STATE", str(self.seq+1)]:
            raise ValueError("Invalid stack state sequence")
        self.seq += 1
        mode = fields[3]
        flange = list(map(float, fields[4:]))
        if not all(map(math.isfinite, flange)) or abs(math.hypot(*flange[3:])-1.) > .001:
            raise ValueError("Malformed measured flange pose")
        self.actual = RigidTransform(flange[:3], flange[3:]).compose(self.trial.tool)
        sample = getattr(self,"state_joint_sample",None)
        # The host sees sampled feedback. tcp_deg compares the measured pose
        # with the segment endpoint, not the guest's 5 ms interpolated command.
        attitude = {}
        if mode == "MOVING" and self.target is not None:
            attitude = dict(nominal_error_deg=angle(self.actual,self.transfer.home),
                            tcp_deg=angle(self.actual,self.target))
        self.record(dict(seq=self.seq, time=now, phase=self.trial.phase, command=self.expected,
                         part=self.part_number, action_index=self.next_index, tcp_base_m=vars(self.actual),
                         **attitude,
                         **({"joint_sample": sample} if sample is not None else {})))
        pong = f"PONG {self.seq}"
        if self.trial.phase == "START":
            if not self.pending:
                self.validate_start(self.actual)
                if mode == "IDLE":
                    self._publish_home_sample()
                if char in ("\r", "\n"):
                    self.confirm_scene("before_" + self.confirmation.lower(), now)
            return self.startup(mode, flange, now, char, pong)
        if (not self.start_confirmed or self.trial.phase != "TRANSFER" or
                mode != ("MOVING" if self.expected in ("STACK_UP", "STACK_DOWN", "STACK_ACROSS") else "ACTIVE")):
            raise ValueError("Unexpected stack control state")
        if self.pending or now < self.blocked_until:
            return pong
        check_pose(self.actual, self.target, 2., 1., "TCP did not reach the previous transfer endpoint")
        # Update during idle PONGs while awaiting cameras too. A descent check
        # at the source must retain the last actual Home seed for that path.
        if self.next_index in (0, 3, len(self.transfer.actions)):
            self._publish_home_sample()
        if self.next_index == len(self.transfer.actions):
            return self.at_return(now, pong)
        action = self.transfer.actions[self.next_index]
        check_now = action.name in ("power", "down_to_source") or (
            action.name == "above_source" and self.verify_approach is not None)
        if check_now and not self.confirm_scene(action.name, now, allow_wait=True):
            return pong
        args = ""
        if action.position_base_m is not None:
            self.target = self.action_target(action)
            args = " " + " ".join(f"{v:.12f}" for v in self.target.position)
        self.emit(f"{self.transfer.color} -> {self.transfer.site} layer {self.transfer.layer} | {action.name}")
        request = self.request(action.command, args)
        display_action(self.transfer, action.name)
        return request


class BatchStackOperator(StackOperator):
    guest_feature = STACK9_BATCH_FEATURE
    start_prompt = (STACK9_SPEED_NOTICE + "\n"
                    "Verify empty jaws, the workcell, all transfer corridors and stop access. "
                    "START + Enter authorizes this stacking run through camera-confirmed placements.")

    def __init__(self, *args, advance, from_home_stage=False, **kwargs):
        super().__init__(*args, **kwargs)
        if from_home_stage and self.allow_enable:
            raise ValueError("Home handoff cannot re-enable drives")
        self.from_home_stage = from_home_stage
        self.advance = advance
        self.next_transfer = None
        self.waiting_at_return = False
        self.verified_placements = []
        self.resuming = False
        self.handoff_reason = None
        self._idle_review_seq = None

    def idle_review_proven(self):
        """Host prerequisites only. The guest must independently confirm STOP."""
        sample = getattr(self, "state_joint_sample", None)
        return bool(self._idle_review_seq == self.seq and self.seq > 0 and sample
                    and sample.get("seq") == self.seq and self.trial.phase == "HANDOFF_STOP"
                    and self.handoff_reason and self.camera_checkpoint == "before_start"
                    and self.from_home_stage and getattr(self, "station_transfer", False)
                    and self.verify_approach is not None and not self.resuming
                    and not self.start_confirmed and not self.start_checks and self.reference is None
                    and self.switch_at is None and self.mode_switch_ms is None
                    and self.pending is None and self.expected is None and not self.completed
                    and not self.enable_requested and self.next_index == 0)

    def state(self, line, row, now, char=""):
        try:
            return super().state(line, row, now, char)
        except VisionReview as exc:
            # This branch requests a stop, never authorizes takeover by itself.
            # The guest has not received START or any IO in this work phase.
            if (self.trial.phase == "START" and self.camera_checkpoint == "before_start"
                    and line.split()[3] == "IDLE" and self.transfer.home == self.transfer.overhead_home
                    and len(self.history) == 7 and self.history[-1][0]-self.history[0][0] >= .15):
                check_pose(self.actual, self.transfer.home, 2., 1., "Startup review requires measured work pose")
                self.handoff_reason = str(exc)
                self.trial.phase = "HANDOFF_STOP"
                self._idle_review_seq = self.seq
                if not self.idle_review_proven():
                    raise ValueError("Cannot verify idle pre-start handoff") from exc
                self.emit("STOP REQUESTED | Pre-start vision review. Keep out. Await controller confirmation.")
                return "STOP"
            # Only deliberate visual holds at a verified empty overhead return
            # or before the first horizontal approach are eligible. No low
            # poses, active IO commands, or inferred controller stops.
            jaw = next((x for x in reversed(self.completed) if x in ("OPEN","CLOSE")), None)
            if (not self.from_home_stage or self.verify_approach is None or not self.start_confirmed
                    or self.trial.phase != "TRANSFER" or self.pending or self.expected is not None
                    or line.split()[3] != "ACTIVE" or self.transfer.home != self.transfer.overhead_home
                    or self.next_index not in (0, 3, len(self.transfer.actions))
                    or (jaw != "OPEN" and not (self.next_index == 0 and jaw is None))):
                raise
            check_pose(self.actual, self.transfer.overhead_home, 2., 1., "Review requires measured Home")
            self.handoff_reason = str(exc)
            self.trial.phase = "HANDOFF_STOP"
            self.emit("STOP REQUESTED | Vision review. Keep out. Await controller confirmation.")
            return "STOP"

    def validate_start(self, tcp):
        if self.from_home_stage:
            check_pose(tcp, self.transfer.home, 2., 1., "TCP moved away from Home before stacking")
        else:
            super().validate_start(tcp)

    def confirm_startup(self, enabling, now, char, pong):
        if not self.from_home_stage:
            return super().confirm_startup(enabling, now, char, pong)
        # No confirmation prompt here. Enter, Esc and Ctrl+C remain stop keys.
        if char in ("\r", "\n", "\x03", "\x1b"):
            return "STOP"
        if enabling or self.confirmation != "START":
            raise ValueError("Unexpected drive enable after Home")
        if not self.confirm_scene("before_start", now, allow_wait=not self.resuming):
            return pong
        if self.resuming:
            self.emit("RESUME VERIFIED | TCP at work transition, task checked. AUTO ACTIVE - KEEP OUT.")
        else:
            self.emit("HOME HANDOFF | TCP stable at work transition. "
                      "Continuing under the operator's original START.")
        return None

    def at_return(self, now, pong):
        # Called only with a fresh ACTIVE state, settled TCP and no pending command.
        if getattr(self,"station_transfer",False):
            # Only the work portion is complete. Do not issue a placement receipt
            # until the separately verified Home return and fresh camera window.
            return super().at_return(now,pong)
        if not self.waiting_at_return:
            self.waiting_at_return = True
            self.emit(f"Transfer {self.part_number} returned overhead | waiting for fresh camera placement.")
        if self.next_transfer is None:
            next_step = self.advance()
            if next_step is None:
                return pong
            finished = isinstance(next_step, str) and next_step == "complete"
            if not finished and not isinstance(next_step, Transfer):
                raise ValueError("Expected a camera-confirmed next transfer or completion")
            self.verified_placements.append(dict(part=self.part_number, site=self.transfer.site,
                                                 layer=self.transfer.layer, color=self.transfer.color,
                                                 object_id=self.transfer.object_id))
            if finished:
                return super().at_return(now, pong)
            # The task owns the number of transfers. Even after a confirmed
            # placement, the next source must pass its own camera and pose checks.
            self.next_transfer = next_step
        check_pose(self.actual, self.next_transfer.overhead_home, 2., 1.,
                   "Next camera transfer must start at the measured overhead return")
        if not self.confirm_scene("before_stack_next", now, allow_wait=True):
            return pong
        return self.request("STACK_NEXT")

    def done(self, line, now):
        if self.expected != "STACK_NEXT":
            return super().done(line, now)
        if (not self.pending or line != f"PK DONE {self.pending} STACK_NEXT" or self.next_transfer is None
                or not self.waiting_at_return or self.next_index != len(self.transfer.actions)):
            raise ValueError("Unexpected camera stack continuation acknowledgment")
        self.transfer = self.next_transfer
        self.next_transfer = None
        self.waiting_at_return = False
        self.part_number += 1
        # At the preceding return the jaws are powered and open. Guest resumes at raise_at_home.
        self.next_index = 2
        self.completed.append("STACK_NEXT")
        self.pending = self.expected = None
        self.emit(line)
        self.emit(f"Transfer {self.part_number}: {self.transfer.color} -> {self.transfer.site} layer {self.transfer.layer}")


def execute_transfer(transfer, *, allow_enable=False, verify_scene, folder):
    """One explicitly started move. verify_scene must read live memory and return promptly."""
    return _execute(transfer, allow_enable, verify_scene, folder, advance=None)


def execute_station_single(transfer, *, allow_enable=False, verify_scene, folder):
    """One S1 experiment. The CLI evaluates placement from post-return images."""
    from tools.rizon_station_route import poses, run_route, verified_route
    folder = Path(folder)
    p = poses()
    if (transfer.site, transfer.color, transfer.layer) != ("S1", "red", 1):
        raise ValueError("Single-trial authorization is only for S1 bottom red")
    check_pose(transfer.home, p.work, .01, .001, "Unexpected S1 work transition")
    if transfer.home != transfer.overhead_home:
        raise ValueError("S1 requires the high work transition")
    with stack9_home_control(folder):
        home = run_route(folder/"home", scope="single", allow_enable=allow_enable)
        if home.get("scope") != "single" or not verified_route(home, folder/"home", p, False):
            return dict(home, complete=False, stop_reason="S1 Home entry not confirmed")
        _home_control_folder.set(None)
        _station_home.set(dict(initial=home, stopped_at_work=False))
        return _station_batch(transfer, folder, lambda: "complete", verify_scene, verify_scene,
                              verify_scene, verify_scene, None, None, False, single=True)


def execute_stack_batch(initial_transfer, *, allow_enable=False, verify_scene, advance, folder, verify_startup=None,
                        home_receipt=None, verify_descent=None, verify_approach=None, resume_key=None,
                        on_home_sample=None, new_work_session=None, commit_task=None):
    """Run one START through confirmed placements. advance() must be nonblocking.

    At overhead return, advance() yields None while waiting, then either a Transfer
    selected from the confirmed scene or 'complete'. A failed placement raises ValueError.
    The combined entry supplies its in-memory Home receipt while holding stack9_home_control.
    """
    if not callable(advance):
        raise ValueError("Batch requires a camera placement callback")
    if on_home_sample is not None and not callable(on_home_sample):
        raise ValueError("Expected a Home joint observation callback")
    if commit_task is not None and (not station_return_active() or not all(map(callable, (
            commit_task, verify_startup, verify_approach, verify_descent, verify_scene, on_home_sample)))):
        raise ValueError("Home task requires the station route and all live interlocks")
    if resume_key is not None:
        claim = _resume_request.get()
        _resume_request.set(None)
        if (not claim or claim[0] is not resume_key or claim[1:3] != (Path(folder).resolve(), initial_transfer)
                or home_receipt is not None or allow_enable
                or not all(map(callable, (verify_scene, verify_startup, verify_approach, verify_descent)))):
            raise ValueError("Missing, changed or already consumed RESUME")
        if claim[4] is not None and time.monotonic() >= claim[4]:
            raise ValueError("RESUME expired before departure checks")
        if claim[3]:
            # Still run the ordinary retreat, Home and camera-confirmation
            # callbacks. No callback may extend this grant to a second pick.
            confirmation = advance
            def advance():
                following = confirmation()
                if following is not None and following != "complete":
                    raise ValueError("RESUME ONE cannot authorize another transfer")
                return following
        if station_return_active():
            return _station_batch(initial_transfer,folder,advance,verify_startup,verify_scene,
                                  verify_approach,verify_descent,on_home_sample,new_work_session,True,
                                  commit_task=commit_task, pending_until=claim[4])
        return _execute(initial_transfer, False, verify_scene, folder, advance, verify_startup,
                        from_home_stage=True, verify_descent=verify_descent,
                        verify_approach=verify_approach, resuming=True, on_home_sample=on_home_sample)
    if home_receipt is not None:
        if allow_enable or not callable(verify_startup):
            raise ValueError("The Home handoff requires a fresh inventory and already operational drives")
        _claim_home_start(home_receipt, folder, initial_transfer)
    if station_return_active():
        if home_receipt is None or allow_enable:
            raise ValueError("Station batch requires the current Home authorization")
        return _station_batch(initial_transfer,folder,advance,verify_startup,verify_scene,
                              verify_approach,verify_descent,on_home_sample,new_work_session,False,
                              commit_task=commit_task)
    return _execute(initial_transfer, allow_enable, verify_scene, folder, advance, verify_startup,
                    from_home_stage=home_receipt is not None, verify_descent=verify_descent,
                    verify_approach=verify_approach, on_home_sample=on_home_sample)


def _station_batch(transfer, folder, advance, verify_startup, verify_scene, verify_approach,
                   verify_descent, on_home_sample, new_work_session, resuming, *, single=False,
                   commit_task=None, pending_until=None):
    """Each live Stack9 task has one NRT interval and independently checked phase references."""
    from tools import stack9_link
    from tools.stack9_station_task import run_task, verified_task_home
    link=stack9_link.current()
    continuous=bool(not single and link and link.single_nrt)
    if commit_task is not None and not continuous:
        raise ValueError("A committed Home task requires the single-NRT guest. No split-mode fallback.")
    from tools.rizon_station_route import session_poses, run_route, verified_route
    folder=Path(folder)
    p=session_poses()
    actions=[]
    placements=[]
    index=0
    scope = "single" if single else "stack"

    def stop_key(key):
        while ch:=key():
            if ch in ("\r","\n","\x1b","\x03"):
                raise KeyboardInterrupt

    def save(result):
        out=dict(result,acknowledged=list(actions),verified_placements=list(placements),
                 transfer_number=index,route="station-home",mode="station-s1" if single else "camera-stack-batch")
        write_json(folder/"motion-result.json",out)
        return out

    while True:
        index+=1
        part=folder/f"station_{index:02d}"
        check_pose(transfer.home,p.home if continuous else p.work,.01,.001,"Wrong transfer Home")
        if transfer.home!=transfer.overhead_home:
            raise ValueError("Station transfer must start and end at the same overhead reference")
        with console_keys(single_press=True) as key:
            deadline = time.monotonic() + StackOperator.camera_wait_s
            remote_wait = None
            if pending_until is not None:
                deadline = min(deadline,pending_until)
            while True:
                stop_key(key)
                expired = False
                if pending_until is not None:
                    stack9_link.require_stopped()
                    expired = time.monotonic() >= deadline
                    if expired and remote_wait is None:
                        return save(dict(complete=False,status="NOT_STARTED",stop_reason="RESUME expired before Home commit"))
                station = _station_home.get()
                if station["stopped_at_work"] and (not resuming or index != 1):
                    raise ValueError("Unexpected prior work stop")
                if expired:
                    # No further task preparation once permission has expired.
                    check = dict(remote_wait,valid=False,retry=False)
                else:
                    check = (commit_task(transfer, index, station["stopped_at_work"])
                             if commit_task else verify_startup())
                if check["valid"] is True:
                    break
                review = check.get("base_recheck") or {}
                remote = bool(pending_until is not None and resuming and transfer.color=="blue"
                              and transfer.layer==3 and review.get("remote") is True
                              and review.get("until_s")==pending_until and review.get("held")
                              and all(h.get("region")=="unbound" and h.get("color")=="red"
                                      and h.get("remote_site") and h["remote_site"]!=transfer.site
                                      for h in review["held"]))
                remote_wait = check if remote else None
                if remote and time.monotonic() >= deadline:
                    check = dict(check,retry=False)
                if check.get("retry") is not True:
                    veto = check.get("external_veto")
                    home = station.get("last_home")
                    external = (veto and check.get("reason")==veto.get("reason")
                                and veto.get("hit",{}).get("blocked") is True)
                    changed = (not veto and resuming and check.get("last_blue_changed") is True
                               and transfer.color=="blue" and transfer.layer==3)
                    if ((external or changed or remote)
                            and continuous and commit_task and index==1 and not actions and not placements
                            and not station["stopped_at_work"] and station.get("last_work") and home
                            and link.expected=={"station-task"}):
                        # There was no BEGIN. Reuse the real, stopped Home receipt
                        # only to open a review. Never manufacture a motion receipt.
                        stack9_link.require_stopped()
                        verified = (verified_task_home(home,p) if home.get("station_home_sample")
                                    else verified_route(home,home["home_stage_folder"],p,False))
                        if verified:
                            return save(dict(complete=False,status="NOT_STARTED",stop_reason=check["reason"],
                                             verified_stopped_review=True, external_veto=veto,
                                             **({"remote_stack_review":review} if remote else {}),
                                             last_blue_changed=changed,
                                             home_joint_sample=station["last_work"]))
                    return save(dict(complete=False,status="NOT_STARTED",stop_reason=check["reason"]))
                if time.monotonic() >= deadline:
                    if remote:
                        continue  # use the verified NOT_STARTED path, never a synthetic handoff
                    evidence=check.get("evidence") or {}
                    age=evidence.get("age_ms")
                    station=_station_home.get()
                    home=station.get("last_home")
                    if (not single and verify_approach is not None and not station["stopped_at_work"]
                            and age is not None and 0 <= age <= evidence.get("max_age_ms",-1)
                            and home and (verified_task_home(home,p) if home.get("station_home_sample")
                                          else verified_route(home,home["home_stage_folder"],p,False))):
                        return save(dict(complete=False,clean_handoff_stop=True,phase="HANDOFF_STOP",
                                  status=home["status"],exit_code=home["exit_code"],start_confirmed=True,
                                  stop_reason=("Before leaving Home: " if continuous else "Before work entry: ")+check["reason"],
                                  home_joint_sample=station["last_work"],
                                  station_home_sample=home.get("station_home_sample",home["home_joint_sample"])))
                    return save(dict(complete=False,status="NOT_STARTED",stop_reason=check["reason"]))
                time.sleep(.025)
            stop_key(key)
        if pending_until is not None:
            stack9_link.require_stopped()
            if time.monotonic() >= deadline:
                return save(dict(complete=False,status="NOT_STARTED",stop_reason="RESUME expired before departure"))
        if continuous:
            station=_station_home.get()
            at_work=station["stopped_at_work"]
            station["stopped_at_work"]=False
            work=run_task(part/"work",p,transfer,index,verify_startup=verify_startup,
                          verify_scene=verify_scene,verify_approach=verify_approach,
                          verify_descent=verify_descent,on_home_sample=on_home_sample,
                          new_work_session=new_work_session,at_work=at_work,resuming=resuming and index==1)
            actions.extend(work.get("acknowledged",[]))
            if not work["complete"]:
                station["stopped_at_work"]=work.get("clean_handoff_stop") is True
                return save(work)
            stack9_link.require_stopped()
            if not verified_task_home(work,p):
                return save(dict(work,complete=False,stop_reason="Missing station task return receipt"))
            returned=work
            sample=work["home_joint_sample"]
            final_home=work["station_home_sample"]
        else:
            approach = None
            if _station_home.get()["stopped_at_work"]:
                # A supervised veto before horizontal departure can leave the
                # empty tool at the work pose. Only a new RESUME can start there.
                _station_home.get()["stopped_at_work"]=False
            else:
                approach=run_route(part/"entry",to_work=True,authorized=True,scope=scope)
                if not verified_route(approach,part/"entry",p,True):
                    cause=approach.get("stop_reason") or approach.get("status")
                    return save(dict(approach,complete=False,stop_reason=f"Work entry not confirmed | {cause}"))
            if new_work_session:
                new_work_session()
            work=_execute(transfer,False,verify_scene,part/"work",advance,verify_startup,
                          from_home_stage=True,verify_descent=verify_descent,verify_approach=verify_approach,
                          resuming=resuming and index==1,on_home_sample=on_home_sample,station_part=index)
            commands=work.get("acknowledged",[])
            actions.extend(commands)
            if not work["complete"]:
                # No work session ran. The only stop proof in this case is this
                # specific, immediately preceding work-entry receipt. Never reuse
                # it for a new segment, a resume from work, or a failed transport.
                if (not single and approach and verify_approach is not None
                        and work.get("pre_work_camera_review") is True and not commands
                        and work.get("phase") == "before_vm" and work.get("status") == "NOT_STARTED"
                        and approach.get("scope") == "stack" and approach.get("stack9_authorized") is True
                        and verified_route(approach,part/"entry",p,True)
                        and not approach.get("lateral_fault") and not approach.get("orientation_fault")):
                    _station_home.get()["stopped_at_work"] = True
                    return save(dict(complete=False, clean_handoff_stop=True, phase="HANDOFF_STOP",
                                     stop_source="work-entry", work_status=work["status"],
                                     status=approach["status"], exit_code=approach["exit_code"],
                                     start_confirmed=approach["start_confirmed"], stop_reason=work["stop_reason"],
                                     home_joint_sample=approach["home_joint_sample"]))
                # A fault never starts a return. A clean optical hold is already at
                # the work transition. RESUME must be able to tell the two apart.
                _station_home.get()["stopped_at_work"]=work.get("clean_handoff_stop") is True
                return save(work)
            expected=["START"]+[a.command for a in transfer.actions]
            if (work.get("status")!="STOP_CONFIRMED" or work.get("phase")!="COMPLETE"
                    or work.get("exit_code")!=0 or not work.get("start_confirmed")
                    or commands!=expected or work.get("controller_status_before_stop")
                    or not work.get("home_joint_sample")):
                return save(dict(work,complete=False,stop_reason="Incomplete work receipt. No Home travel."))
            sample=work["home_joint_sample"]
            v=sample["tcp_base_m_xyzw"]
            check_pose(RigidTransform(v[:3],v[3:]),p.work,2.,.35,"Return to work transition not confirmed")
            returned=run_route(part/"home",authorized=True,scope=scope)
            if (not verified_route(returned,part/"home",p,False) or returned.get("origin")!="work"):
                cause=returned.get("stop_reason") or returned.get("status")
                return save(dict(returned,complete=False,stop_reason=f"Station Home return not confirmed | {cause}"))
            if single:
                return save(dict(work,station_home_sample=returned["home_joint_sample"]))
            final_home=returned["home_joint_sample"]
        _station_home.get().update(last_home=returned,last_work=sample)
        # advance submits confirmation with a time fence taken in this process,
        # strictly after the stopped camera-clear Home packet.
        with console_keys(single_press=True) as key:
            try:
                while True:
                    stop_key(key)
                    following=advance()
                    if following is not None:
                        break
                    time.sleep(.01)
            except VisionReview as exc:
                return save(dict(complete=False,clean_handoff_stop=True,phase="HANDOFF_STOP",
                        status="STOP_CONFIRMED",exit_code=0,start_confirmed=True,stop_reason=str(exc),
                        home_joint_sample=sample,station_home_sample=final_home))
        placements.append(dict(part=index,site=transfer.site,layer=transfer.layer,
                               color=transfer.color,object_id=transfer.object_id))
        if following=="complete":
            return save(dict(work,station_home_sample=final_home))
        if not isinstance(following,Transfer):
            raise ValueError("Invalid next task after Home")
        # Only the displayed first move is timed from the RESUME key. The
        # next one was planned after a verified return and gets a fresh gate.
        pending_until=None
        transfer=following


def _execute(transfer, allow_enable, verify_scene, folder, advance, verify_startup=None, *, from_home_stage=False,
             verify_descent=None, verify_approach=None, resuming=False, on_home_sample=None,
             station_part=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    trial = KeyboardTrial(read_json(DEFAULT_STATION)["robot"]["configured_tcp"])
    guard = nullcontext() if from_home_stage else station_edit(ROOT / "artifacts/rizon_sessions/rizon_control_or_probe")
    with guard, MotionAudit(folder) as log, MotionStateLog(folder/"motion-states.jsonl") as trace:
        log.prepare("motion-console.log","camera-checks.jsonl","host-timing.jsonl")
        def emit(msg):
            write_motion_message(log, msg)
        args = (trial, transfer, verify_scene, emit, trace)
        options = dict(allow_enable=allow_enable, verify_startup=verify_startup, verify_descent=verify_descent,
                       verify_approach=verify_approach,
                       record_check=lambda item: log.jsonl("camera-checks.jsonl",item))
        if advance is None:
            op = StackOperator(*args, **options)
        else:
            op = BatchStackOperator(*args, **options, advance=advance, from_home_stage=from_home_stage)
            if station_part is not None:
                op.part_number=station_part
                op.station_transfer=True
            op.resuming = resuming
            op.on_home_sample = on_home_sample
            op.wrench_path = folder / "motion-wrench.jsonl"
        try:
            # Wait for a positive result before establishing a work segment.
            # The link may be open, but no drive enable or IO is issued here.
            if not op.confirm_scene("before_vm", time.perf_counter(), allow_wait=from_home_stage and not resuming):
                with console_keys(single_press=True) as key:
                    while True:
                        while char := key():
                            if char in ("\r","\n","\x1b","\x03"):
                                raise KeyboardInterrupt
                        time.sleep(.025)
                        if op.confirm_scene("before_vm", time.perf_counter(), allow_wait=True):
                            break
        except ValueError as exc:
            emit(str(exc))
            result = dict(complete=False, status="NOT_STARTED", phase="before_vm", stop_reason=str(exc),
                          acknowledged=[], requested_site=transfer.site, layer=transfer.layer)
            if isinstance(exc, VisionReview):
                result.update(pre_work_camera_review=True)
            write_json(folder/"motion-result.json", result)
            return result
        label = "ONE TRANSFER" if advance is None else "ONE START FOR STACKING | first transfer"
        emit(f"{label} | {transfer.color} {transfer.object_id} -> {transfer.site}, layer {transfer.layer}.")
        if from_home_stage:
            emit(f"Home handoff | required work transition TCP {xyz(transfer.home)} mm, in Rizon base.")
        else:
            emit(f"Entry at Home {xyz(transfer.home)} or overhead {xyz(transfer.overhead_home)} mm, in Rizon base.")
        emit("Ctrl+C/Esc or Enter outside confirmation stops. An abort leaves the valve in its last state.")
        mode = "camera-stack" if advance is None else "camera-stack-batch"
        command = LAUNCH + mode + (" --enable" if allow_enable else "")
        with console_keys(single_press=True) as key:
            result = run_session(session_command(command, guest_address, ssh_command), op, lambda _: None, key, emit)
        result.update(acknowledged=list(op.completed), requested_site=transfer.site, layer=transfer.layer)
        if advance is not None:
            result.update(mode="camera-stack-batch", transfer_number=op.part_number,
                          verified_placements=op.verified_placements,
                          start_authorization="resume" if resuming else ("home_stage" if from_home_stage else "stack_console"))
        write_json(folder/"motion-result.json", result)
        if "controller_status_before_stop" in result:
            print(f"Pre-stop controller snapshot: {folder/'motion-result.json'} | controller_status_before_stop",flush=True)
        return result
