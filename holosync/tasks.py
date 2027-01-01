"""Versioned two-person task authorization, separate from shared object poses.

This is a task/intent gate for local experiments, not a real-time robot safety
controller or an authenticated identity provider. All calls are serialized by
the transport. Only server-side code can set the clock or spatial context.
"""
from copy import deepcopy
import json
import math
import time
from uuid import uuid4

from .scene import SceneError
from .spatial import RigidTransform


class TaskError(SceneError):
    pass


TERMINAL = {"completed", "cancelled", "failed", "invalidated"}


def _text(value, name, maximum=128):
    if not isinstance(value, str) or not 1 <= len(value) <= maximum:
        raise TaskError(f"{name} must be 1..{maximum} characters")
    return value


def _revision(value, name):
    if type(value) is not int or value < 0:
        raise TaskError(f"{name} must be a nonnegative integer")
    return value


def _number(value, name, lower=None, upper=None):
    if isinstance(value, bool):
        raise TaskError(f"{name} must be finite")
    try:
        result = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise TaskError(f"{name} must be finite") from exc
    if not math.isfinite(result) or (lower is not None and result < lower) or (upper is not None and result > upper):
        raise TaskError(f"{name} is outside the allowed range")
    return result


class TaskBoard:
    def __init__(self, clock=time.monotonic, participants=None, session_id=None,
                 frame_id="simulation_world_z_up", world_revision=1,
                 calibration_revision=1, max_observation_age_s=1.0):
        self.clock = clock
        self.participants = dict(participants or {"human-a": "operator", "human-b": "inspector", "robot-sim": "robot"})
        if not self.participants or any(role not in {"operator", "inspector", "robot"} for role in self.participants.values()):
            raise TaskError("participants must map device IDs to operator/inspector/robot roles")
        for name in self.participants:
            _text(name, "participant", 64)
        self.session_id = _text(session_id or str(uuid4()), "task_session_id")
        self.frame_id = _text(frame_id, "frame_id", 64)
        self.world_revision = _revision(world_revision, "world_revision")
        self.calibration_revision = _revision(calibration_revision, "calibration_revision")
        self.max_observation_age_s = _number(max_observation_age_s, "max_observation_age_s", .01, 30)
        self.board_revision = 0
        self.tasks = {}
        self._commands = {}
        self._last_time = -math.inf

    def _now(self):
        now = _number(self.clock(), "server clock")
        if now < self._last_time - 1e-9:
            raise TaskError("server task clock moved backwards")
        self._last_time = now
        return now

    def _bump(self, task, now):
        task["task_revision"] += 1
        task["updated_at"] = now
        self.board_revision += 1

    def _clear_approvals(self, task):
        task["operator_ready"] = False
        task["operator_expires_at"] = None
        task["inspector_confirmed"] = False
        task["inspector_expires_at"] = None

    def expire(self):
        now = self._now()
        changed = False
        for task in self.tasks.values():
            if task["status"] in TERMINAL or task["status"] == "paused":
                continue
            expired = now >= task["deadline"] or any(
                expiry is not None and now >= expiry
                for expiry in (task["operator_expires_at"], task["inspector_expires_at"]))
            if expired:
                task["status"] = "paused"
                task["reason"] = "task_or_confirmation_expired"
                self._clear_approvals(task)
                self._bump(task, now)
                changed = True
        return changed

    def snapshot(self):
        self.expire()
        return {"type": "task_snapshot", "task_session_id": self.session_id,
                "frame_id": self.frame_id, "world_revision": self.world_revision,
                "calibration_revision": self.calibration_revision,
                "board_revision": self.board_revision, "server_time": self._now(),
                "tasks": deepcopy(list(self.tasks.values()))}

    def _check_context(self, command):
        expected = {"task_session_id": self.session_id, "frame_id": self.frame_id,
                    "world_revision": self.world_revision, "calibration_revision": self.calibration_revision}
        for key, value in expected.items():
            if command.get(key) != value or (key.endswith("revision") and type(command.get(key)) is not int):
                raise TaskError(f"stale or missing {key}; request task_snapshot")

    def _observation_time(self, command, now):
        observed = _number(command.get("observation_time"), "observation_time")
        age = now - observed
        if age > self.max_observation_age_s or age < -.05:
            raise TaskError("observation timestamp is stale or in the future")
        return observed

    @staticmethod
    def _lease(command, now, deadline):
        ttl = _number(command.get("ttl_s", 10), "ttl_s", .05, 30)
        return min(deadline, now + ttl)

    def _ready_state(self, task):
        if task["status"] != "executing":
            task["status"] = "ready" if task["operator_ready"] and task["inspector_confirmed"] else "proposed"
        task["reason"] = None

    def apply(self, device_id, command):
        self.expire()
        now = self._now()
        role = self.participants.get(device_id)
        if role is None:
            raise TaskError("device is not an authorized task participant")
        if not isinstance(command, dict):
            raise TaskError("task command must be an object")
        command_id = _text(command.get("command_id"), "command_id")
        # A request may be retried with a new transport request_id, but its
        # operation, context and original observation must remain identical.
        payload = {k: v for k, v in command.items() if k != "request_id"}
        fingerprint = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        key = (device_id, command_id)
        if key in self._commands:
            old_fingerprint, task_id = self._commands[key]
            if old_fingerprint != fingerprint:
                raise TaskError("command_id was already used with a different payload")
            replay = deepcopy(self.tasks[task_id])
            replay["idempotent_replay"] = True
            # Return current state after expiry/context invalidation, never a
            # cached 'executing' state that could restart an expired task.
            return replay
        if len(self._commands) >= 8192:
            raise TaskError("task command history limit reached; start a new server session")
        self._check_context(command)
        action = command.get("type")
        expected_revision = _revision(command.get("expected_task_revision"), "expected_task_revision")
        if action == "task_propose":
            if role != "operator":
                raise TaskError("only the operator can propose a task")
            if expected_revision != 0:
                raise TaskError("a new task requires expected_task_revision=0")
            if any(t["status"] not in TERMINAL for t in self.tasks.values()):
                raise TaskError("an active task already exists; cancel it before proposing another")
            if len(self.tasks) >= 100:
                raise TaskError("task limit reached")
            if command.get("operator_ready") is not True:
                raise TaskError("operator must report fixture readiness")
            observed = self._observation_time(command, now)
            target = command.get("target")
            if not isinstance(target, dict):
                raise TaskError("target must be a measured pose")
            transform = RigidTransform(target.get("position"), target.get("rotation"))
            marker_id = _text(command.get("marker_id"), "marker_id", 64)
            deadline = self._lease(command, now, math.inf)
            task = {"task_id": str(uuid4()), "task_revision": 0, "task_session_id": self.session_id,
                    "frame_id": self.frame_id, "world_revision": self.world_revision,
                    "calibration_revision": self.calibration_revision,
                    "status": "proposed", "reason": None, "operator": device_id, "inspector": None,
                    "robot": None, "target": {"position": list(transform.position), "rotation": list(transform.rotation)},
                    "marker_id": marker_id, "operator_observation_time": observed,
                    "operator_ready": True, "operator_expires_at": deadline,
                    "inspector_confirmed": False, "inspector_expires_at": None,
                    "created_at": now, "deadline": deadline, "robot_feedback": None}
            self.tasks[task["task_id"]] = task
        else:
            task_id = _text(command.get("task_id"), "task_id")
            if task_id not in self.tasks:
                raise TaskError("task not found")
            # Validate and mutate a private candidate so a rejected command
            # cannot partly change readiness or confirmation evidence.
            task = deepcopy(self.tasks[task_id])
            if expected_revision != task["task_revision"]:
                raise TaskError("stale task revision; request task_snapshot")
            if task["status"] in TERMINAL:
                raise TaskError("task is terminal")
            if action not in {"task_pause", "task_cancel"}:
                if now >= task["deadline"]:
                    raise TaskError("task deadline expired; cancel and propose a new task")
                if task["calibration_revision"] != self.calibration_revision or task["world_revision"] != self.world_revision:
                    raise TaskError("task spatial context was invalidated")
            if action == "task_ready":
                if role != "operator" or device_id != task["operator"]:
                    raise TaskError("only this task's operator can report readiness")
                if command.get("operator_ready") is not True:
                    raise TaskError("use task_pause when fixture readiness is lost")
                observed = self._observation_time(command, now)
                task["operator_observation_time"] = observed
                task["operator_ready"] = True
                task["operator_expires_at"] = self._lease(command, now, task["deadline"])
                self._ready_state(task)
            elif action == "task_confirm":
                if role != "inspector" or device_id == task["operator"]:
                    raise TaskError("a different inspector must confirm the task")
                if command.get("visual_alignment") is not True or command.get("touch_confirm") is not True:
                    raise TaskError("inspector needs both visual alignment and tactile confirmation")
                observed = self._observation_time(command, now)
                task["inspector"] = device_id
                task["inspector_observation_time"] = observed
                task["inspector_confirmed"] = True
                task["inspector_expires_at"] = self._lease(command, now, task["deadline"])
                self._ready_state(task)
            elif action == "task_robot_accept":
                if role != "robot":
                    raise TaskError("only a robot executor can accept a task")
                self._observation_time(command, now)
                if task["status"] != "ready" or not task["operator_ready"] or not task["inspector_confirmed"]:
                    raise TaskError("task needs current confirmations from both humans")
                if task["operator"] == task["inspector"]:
                    raise TaskError("two different humans are required")
                task["robot"] = device_id
                task["status"] = "executing"
                task["reason"] = None
            elif action == "task_robot_feedback":
                if role != "robot" or device_id != task["robot"]:
                    raise TaskError("only the accepting robot can report execution")
                if task["status"] != "executing":
                    raise TaskError("robot feedback requires an executing task")
                observed = self._observation_time(command, now)
                status = command.get("status")
                if status not in {"executing", "completed", "paused", "failed"}:
                    raise TaskError("invalid robot feedback status")
                force = _number(command.get("force_n", 0), "force_n", -10000, 10000)
                task["robot_feedback"] = {"status": status, "force_n": force, "observation_time": observed}
                task["status"] = status
                task["reason"] = str(command.get("reason", ""))[:256] or None
                if status in {"paused", "failed"}:
                    self._clear_approvals(task)
            elif action in {"task_pause", "task_cancel"}:
                if device_id not in {task["operator"], task["inspector"], task["robot"]} and role != "inspector":
                    raise TaskError("only task participants can pause or cancel")
                task["status"] = "paused" if action == "task_pause" else "cancelled"
                task["reason"] = str(command.get("reason", action))[:256]
                self._clear_approvals(task)
            else:
                raise TaskError("unknown task command")
        self._bump(task, now)
        self.tasks[task["task_id"]] = task
        self._commands[key] = (fingerprint, task["task_id"])
        return deepcopy(task)

    def disconnect(self, device_id):
        now = self._now()
        changed = False
        for task in self.tasks.values():
            if task["status"] not in TERMINAL and task["status"] != "paused" and device_id in {task["operator"], task["inspector"], task["robot"]}:
                task["status"] = "paused"
                task["reason"] = "participant_disconnected:" + device_id
                self._clear_approvals(task)
                self._bump(task, now)
                changed = True
        return changed

    def set_context(self, *, frame_id=None, world_revision=None, calibration_revision=None):
        """Trusted local hook only. A changed world/calibration invalidates tasks."""
        frame = self.frame_id if frame_id is None else _text(frame_id, "frame_id", 64)
        world = self.world_revision if world_revision is None else _revision(world_revision, "world_revision")
        calibration = self.calibration_revision if calibration_revision is None else _revision(calibration_revision, "calibration_revision")
        if world < self.world_revision or calibration < self.calibration_revision:
            raise TaskError("context revisions cannot decrease")
        if (frame, world, calibration) == (self.frame_id, self.world_revision, self.calibration_revision):
            return False
        if frame != self.frame_id and world == self.world_revision:
            raise TaskError("changing frame requires a new world revision")
        self.frame_id, self.world_revision, self.calibration_revision = frame, world, calibration
        now = self._now()
        self.board_revision += 1
        for task in self.tasks.values():
            if task["status"] not in TERMINAL:
                task["status"] = "invalidated"
                task["reason"] = "spatial_context_changed"
                self._clear_approvals(task)
                self._bump(task, now)
        return True
