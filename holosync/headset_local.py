"""Single-headset perception session in that headset's stationary local world.

No OTS identity registration is fabricated. A time-qualified native sensor-world
binding is required before observations can reach the board. The color task is
explicitly perception-only: no placement geometry or robot motion is configured.
"""
from __future__ import annotations

from collections import deque
from copy import deepcopy
import ipaddress
import math
import time
from websockets.asyncio.server import ServerConnection
from websockets.protocol import State

from .calibration import fit_device_clock
from .color_sort import ColorSortBoard, ColorSortError
from .server import CollaborationServer

FRAME = "headset_local_world"


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def context_key(context):
    return (context.device_id, context.world_id, context.revision, context.bound_device_time_s)


class HeadsetTelemetry:
    """Pure UDP message validation and bounded four-stamp clock fitting."""
    def __init__(self, host, device_id=None, *, max_pose_age=.5, max_rtt=.05,
                 max_clock_residual=.005, clock_timeout=5.):
        self.host = str(ipaddress.ip_address(host))
        self.device_id = device_id
        self.max_pose_age, self.max_rtt = max_pose_age, max_rtt
        self.max_clock_residual, self.clock_timeout = max_clock_residual, clock_timeout
        self.pose = None
        self.received_at = None
        self.pending = {}
        self.samples = deque(maxlen=60)
        self.fit = None
        self.last_sync = None
        self.reason = "Waiting for HL2 telemetry with sensor-world binding"

    def _source(self, source):
        try: return str(ipaddress.ip_address(source)) == self.host
        except ValueError: return False

    def _identity(self, message):
        return (message.get("device_id"), message.get("session_id"), message.get("world_id"))

    def accept_pose(self, message, source, now):
        if not self._source(source) or not isinstance(message, dict) or message.get("protocol_version") != 1 or message.get("type") != "pose":
            return False
        identity = self._identity(message)
        if any(not isinstance(v, str) or not 1 <= len(v) <= 128 for v in identity): return False
        if self.device_id is not None and identity[0] != self.device_id: return False
        if not finite(now) or not finite(message.get("query_time")) or not finite(message.get("local_time")): return False
        if type(message.get("sequence")) is not int or message["sequence"] < 1: return False
        if type(message.get("sensor_world_revision")) is not int or message["sensor_world_revision"] < 0:
            self.reason = "HL2 app lacks sensor-world metadata; source update/build required"
            return False
        bound = message.get("sensor_world_bound_time")
        if not finite(bound) or bound < 0 or bound > message["query_time"] + .001: return False
        if type(message.get("tracking_valid")) is not bool or type(message.get("sensor_world_ready")) is not bool: return False
        if message.get("sensor_world_ready") and (message.get("sensor_world_id") != identity[2]
                or message["sensor_world_revision"] < 1 or bound <= 0): return False
        if self.pose is not None:
            old_identity = self._identity(self.pose)
            if identity == old_identity and message["sequence"] <= self.pose["sequence"]: return False
            # QPC belongs to the boot, not the app. Delayed old-world datagrams
            # cannot roll the bound world back after a new one was observed.
            if message["query_time"] <= self.pose["query_time"]: return False
        key = (*identity, message["sensor_world_revision"], bound)
        old_key = None if self.pose is None else (*self._identity(self.pose), self.pose["sensor_world_revision"], self.pose["sensor_world_bound_time"])
        if key != old_key:
            self.pending.clear(); self.samples.clear(); self.fit = None; self.last_sync = None
        self.device_id = identity[0]
        self.pose, self.received_at = deepcopy(message), now
        if not message["tracking_valid"] or not message["sensor_world_ready"]:
            self.reason = "Headset tracking or sensor-world binding unavailable"
        elif self.fit is not None:
            self.reason = ("Sensor context and clock ready" if now - self.last_sync <= self.clock_timeout
                           else "No recent clock synchronization result")
        elif len(self.samples) < 5:
            self.reason = "Waiting for clock synchronization"
        return True

    def reply(self, message, source, received, sent):
        if not self._source(source) or self.pose is None or message.get("protocol_version") != 1 or message.get("type") != "sync_request": return None
        if self._identity(message) != self._identity(self.pose): return None
        request, stamp = message.get("request_id"), message.get("device_send")
        if not isinstance(request, str) or not 1 <= len(request) <= 128 or request in self.pending: return None
        if not all(finite(v) for v in (stamp, received, sent)) or stamp < 0 or sent < received: return None
        self.pending = {key: value for key, value in self.pending.items() if received - value["host_send"] <= 5}
        if len(self.pending) >= 64: return None
        row = {"device_send": stamp, "host_receive": received, "host_send": sent}
        self.pending[request] = row
        return {"type": "sync_reply", "request_id": request, **row}

    def accept_sync(self, message, source, now):
        if not self._source(source) or self.pose is None or message.get("protocol_version") != 1 or message.get("type") != "sync_result": return False
        if self._identity(message) != self._identity(self.pose): return False
        pending = self.pending.pop(message.get("request_id"), None)
        if pending is None or not finite(now) or now - pending["host_send"] > 5: return False
        if message.get("device_send") != pending["device_send"]: return False
        # Use our recorded host stamps. The echo can have Unity JSON rounding,
        # but a materially different echo is rejected, never used as a new time.
        if any(not finite(message.get(k)) or abs(message[k] - pending[k]) > .002 for k in ("host_receive", "host_send")): return False
        end = message.get("device_receive")
        if not finite(end) or end < pending["device_send"]: return False
        rtt = (end - pending["device_send"]) - (pending["host_send"] - pending["host_receive"])
        if not 0 <= rtt <= self.max_rtt: return False
        self.samples.append({**pending, "device_receive": end})
        self.last_sync = now
        self.fit = None
        if len(self.samples) < 5 or self.samples[-1]["device_send"] - self.samples[0]["device_send"] < 2: return True
        try:
            result = fit_device_clock(list(self.samples), self.max_rtt)
            if result["residual_rms_seconds"] > self.max_clock_residual: raise ValueError("clock residual too large")
            self.fit = result; self.reason = "Sensor context and clock ready"
        except ValueError as error: self.reason = str(error)
        return True

    def mapper(self, now):
        if self.fit is None or self.last_sync is None or now - self.last_sync > self.clock_timeout:
            raise ValueError("Clock unavailable or expired; no arrival-time fallback")
        scale, offset = self.fit["scale"], self.fit["offset"]
        def convert(stamp):
            if not finite(stamp): raise ValueError("Nonfinite capture clock")
            return scale * stamp + offset
        return convert

    def context(self, now, *, require_clock=True):
        from .hl2_rgbd import HL2WorldContext
        p = self.pose
        if p is None or self.received_at is None or not 0 <= now - self.received_at <= self.max_pose_age:
            raise ValueError("Headset telemetry unavailable or stale")
        if not p["tracking_valid"] or not p["sensor_world_ready"] or p.get("sensor_world_id") != p["world_id"]:
            raise ValueError("Headset tracking or sensor-world binding unavailable")
        if require_clock:
            observed = self.mapper(now)(p["local_time"])
            if not -.05 <= now - observed <= self.max_pose_age:
                raise ValueError("Headset pose capture time is stale or future")
        return HL2WorldContext(p["device_id"], p["world_id"], p["sensor_world_revision"],
                              p["sensor_world_bound_time"], self.received_at, True, True)


class HeadsetPerceptionBoard(ColorSortBoard):
    def __init__(self, context=None, *, camera_ingress=None, **kwargs):
        super().__init__(frame_id=FRAME, targets={}, **kwargs)
        self.context = context
        self.available = False
        self.camera_ingress = camera_ingress
        self.observation_method = ""

    def snapshot(self):
        result = super().snapshot()
        context = self.context
        if self.camera_ingress:
            result["camera_ingress"] = self.camera_ingress
            result["observation_method"] = self.observation_method if self.available and result["scene_fresh"] else ""
        result.update(task_mode="perception_only", placement_configured=False, complete=False)
        result["world_context"] = {"mode": "headset_local", "frame_id": FRAME,
            "device_id": context.device_id if context else "", "local_world_id": context.world_id if context else "",
            "sensor_world_revision": context.revision if context else -1,
            "units": "m", "coordinate_convention": "right_handed_y_up", "tracking_valid": self.available}
        if result["observed_at_s"] is None: result["observed_at_s"] = 0.
        if result["scene_age_s"] is None: result["scene_age_s"] = 1e9
        if not self.available:
            result.update(scene_fresh=False, tracks=[], progress={color: 0 for color in self.COLORS})
        return result


class HeadsetLocalServer(CollaborationServer):
    """Trusted local RGB-D adapter plus session-fenced human UI commands."""
    def __init__(self, recorder, *, cube_size=.03, sensor_id="hl2-rgbd", clock=time.perf_counter,
                 capture_while_connected=False, camera_ingress=None):
        if not finite(cube_size) or not .01 <= cube_size <= .15: raise ValueError("Measured cube size must be 10..150 mm")
        super().__init__()
        self.recorder, self.sensor_id = recorder, sensor_id
        self.capture_while_connected = capture_while_connected
        self.color_subscribed_at = {}
        self.options = dict(clock=clock, camera_ingress=camera_ingress, cube_size=cube_size, fusion_radius_m=min(.018, .3 * cube_size),
            expected_camera_ids=[sensor_id], scene_max_age_s=.75, position_filter_captures=1)
        self.color_sort = HeadsetPerceptionBoard(**self.options)

    def get_device_connection(self, device_id: str) -> ServerConnection | None:
        """Current color subscriber for this telemetry identity, for fencing an in-flight capture."""
        socket = self.clients.get(device_id)
        if device_id in self.color_sort_subscribers and socket is not None and socket.state is State.OPEN:
            return socket
        return None

    def on_client_connection(self, device, socket, state):
        context = self.color_sort.context
        if state == "color_subscribed":
            self.color_subscribed_at[device] = self.options["clock"]()
        elif state == "disconnected":
            self.color_subscribed_at.pop(device, None)
        if state == "disconnected" and self.capture_while_connected and context and context.device_id == device:
            self.set_available(False)
        peer = socket.remote_address
        self.recorder.write("task_connection", state=state, device_id=device, connection_id=str(socket.id),
                            peer_host=peer[0] if peer else None, peer_port=peer[1] if peer else None)
        print(f"Task WebSocket {state}: {device}", flush=True)

    def bind_context(self, context):
        previous = self.color_sort.context
        if previous is None or context_key(previous) != context_key(context):
            self.color_sort = HeadsetPerceptionBoard(context, **self.options)
            self.recorder.write("headset_world_changed", context=self.color_sort.snapshot()["world_context"],
                                color_sort_session_id=self.color_sort.session_id)
            return True
        return False

    def set_available(self, available):
        self.color_sort.available = bool(available)

    def submit_frame(self, context, frame, detections):
        from .hl2_rgbd import HL2TimingRejected
        current = self.color_sort.context
        if current is None or context_key(current) != context_key(context): raise ValueError("Headset context changed during capture")
        if (frame.device_id, frame.world_id, frame.world_revision) != (context.device_id, context.world_id, context.revision):
            raise ValueError("RGB-D frame does not match current headset context")
        now = self.options["clock"]()
        if not finite(frame.observed_at_s):
            raise ValueError("RGB-D capture time unavailable")
        age = now - frame.observed_at_s
        if age < 0:
            raise HL2TimingRejected(f"RGB-D capture is {-1000 * age:.1f} ms in the future at submission")
        if age > .5:
            raise HL2TimingRejected(f"RGB-D capture age at submission {1000 * age:.1f} ms exceeds 500 ms")
        if frame.device_time_s < context.bound_device_time_s or frame.pv_device_time_s < context.bound_device_time_s:
            raise ValueError("RGB-D capture precedes the sensor-world binding")
        command = {"sensor_id": self.sensor_id, "frame_id": FRAME, "observed_at_s": frame.observed_at_s,
                   "detections": detections}
        self.color_sort.submit_observations("local-" + self.sensor_id + "-adapter", command)
        self.color_sort.available = True
        self.recorder.write("anonymous_observations", message=command, world_context=self.color_sort.snapshot()["world_context"])

    def authorize_color_command(self, device, command):
        self.recorder.write("client_command", device_id=device, command=command)
        if command.get("type") == "color_sort_snapshot": return
        if command.get("type") == "color_observations":
            adapter = "Quest camera" if self.color_sort.camera_ingress == "quest_qcam" else "HL2 RGB-D"
            raise ColorSortError(f"Only the local {adapter} adapter may submit observations")
        context = self.color_sort.context
        if context is None or device != context.device_id: raise ColorSortError("Other clients are read-only in the single-headset test")
        if command.get("color_sort_session_id") != self.color_sort.session_id: raise ColorSortError("Read the current color_sort_session_id")
        self.color_sort.poll()
        if command.get("type") in {"color_operation_start", "color_manual_feedback", "color_recover"} or (
                command.get("type") == "color_operation_review" and command.get("decision") == "resume"):
            if not self.color_sort.snapshot()["scene_fresh"]: raise ColorSortError("Fresh headset observations required")

    async def send(self, socket, message):
        if message.get("type") in {"color_ack", "error"}: self.recorder.write("server_message", message=message)
        await super().send(socket, message)

    async def broadcast_color_sort(self):
        self.recorder.write("backend_snapshot", snapshot=self.color_sort.snapshot())
        await super().broadcast_color_sort()
