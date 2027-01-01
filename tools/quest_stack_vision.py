"""Optional, measured-only Quest camera input to the Stack9 runner.

No robot, tracker or task state is owned here. The event loop owns the camera,
clock and pose binding. One background worker handles only the latest image.
"""
from __future__ import annotations

import asyncio
from contextlib import suppress
from copy import deepcopy
import math
import threading
import time

import cv2
import numpy as np
from PIL import Image

from holosync.color_sort_rgb import color_masks_u8
from holosync.headset_local import context_key
from holosync.hl2_rgbd import detect_frame
from holosync.quest_rgbd import SENSOR_ID, QuestTelemetry, decode_frame, detect_quest
from tools.run_hl2_color_sort import TelemetryProtocol
from tools.run_quest_color_sort import ConsoleOnly, QuestCamera


MAX_AGE_S = .5  # Same exposure fence as capture_times(). Rig matching is stricter.


def surface_support(frame, pose, side, candidates):
    """Test fixed-camera hypotheses against the native Quest samples.

    The headset can see too few points to fit an independent cube. Check the
    visible shell of each upright candidate instead. No interpolated depth,
    RGB size estimate, invented centre or independent observation is produced.
    """
    if not candidates or pose is None or frame.metadata.get("depth_format") != 3:
        return []
    masks = color_masks_u8(frame.rgb)
    ids = [c.get("object_id") for c in candidates]
    if (not all(isinstance(key, str) and key for key in ids) or len(ids) != len(set(ids))
            or any(c.get("color") not in masks for c in candidates)):
        return []
    centers = np.asarray([c["position"] for c in candidates], float)
    if centers.shape != (len(ids), 3) or not np.isfinite(centers).all():
        return []
    valid = np.flatnonzero(np.isfinite(frame.depth) & (frame.depth > 0))
    transform = pose.workcell_from_world @ frame.world_from_depth
    origin = transform[:3, 3]
    measured = frame.points_optical.reshape(-1, 3)[valid] @ transform[:3, :3].T + origin
    # Allow unknown yaw between inscribed and circumscribed horizontal radii.
    # Exclude back faces and samples that could support two adjacent layers.
    tolerance = .12 * side
    radial_limit = math.sqrt(.5) * side + tolerance
    vertical_limit = .5 * side + tolerance
    owners = np.zeros(len(valid), int)
    groups = []
    for center in centers:
        zone = np.flatnonzero((np.abs(measured[:, 0]-center[0]) <= radial_limit)
                              & (np.abs(measured[:, 1]-center[1]) <= radial_limit)
                              & (np.abs(measured[:, 2]-center[2]) <= vertical_limit))
        delta = measured[zone] - center
        radial = np.linalg.norm(delta[:, :2], axis=1)
        to_camera = origin - center
        visible = ((radial <= radial_limit)
                   & (np.maximum(radial, abs(delta[:, 2])) >= .5 * side - tolerance)
                   & (delta @ to_camera > .1 * side * np.linalg.norm(to_camera)))
        samples = zone[visible]
        owners[samples] += 1
        groups.append(samples)
    supported = []
    for candidate, samples, center in zip(candidates, groups, centers):
        samples = samples[owners[samples] == 1]
        color = candidate["color"]
        selected = samples[masks[color].ravel()[valid[samples]] != 0]
        if len(selected) < 6 or len(selected) < .70 * len(samples):
            continue
        # A thin chromatic streak is insufficient evidence of an observed face.
        points = measured[selected]
        spread = np.linalg.svd(points-points.mean(axis=0), compute_uv=False) / math.sqrt(len(points))
        if spread[1] < .04 * side:
            continue
        supported.append(dict(object_id=candidate["object_id"], color=color,
                              measurement_source="quest_rgbd_surface",
                              samples=len(selected), visible_samples=len(samples),
                              color_fraction=len(selected)/len(samples),
                              median_center_range_m=float(np.median(np.linalg.norm(points-center, axis=1)))))
        if "fixed_at_s" in candidate:
            supported[-1]["fixed_at_s"] = candidate["fixed_at_s"]
    return supported


def detect_stack_frame(payload, side, context, observed, received, rgb, depth, pose, camera_pose=None):
    """Decode DPT2, fit cubes and express their centres in the Z-up workcell.

    If OTS was unavailable, use the standalone local detector and discard all
    coordinates. Its quality statistics remain useful for commissioning.
    """
    if pose is None:
        frame, cubes = detect_quest(payload, side, context, observed, received, rgb, depth,
                                    camera_world_pose=camera_pose)
        return frame, [dict(color=c["color"], quality=c["quality"]) for c in cubes]
    frame = decode_frame(payload, context, observed, received, rgb, depth,
                         camera_world_pose=camera_pose)
    cubes = detect_frame(frame, side, pose.workcell_from_world, allow_upright_columns=True)
    origin = (pose.workcell_from_world @ frame.world_from_depth)[:3, 3]
    # Same conservative angular and range floors as cube_depth_support.
    # This prior is for corroboration only, not an empirical Quest calibration.
    frame.metadata["covariance_model"] = "rgbd_floor_prior_uncalibrated"
    for cube in cubes:
        ray = np.asarray(cube["position"]) - origin
        distance = float(np.linalg.norm(ray))
        if not math.isfinite(distance) or distance <= 0:
            raise ValueError("Invalid measured Quest cube range")
        ray /= distance
        across = max(.13 * side, distance / frame.focal_px)
        axial = max(.30 * side, across)
        cov = across**2 * np.eye(3) + (axial**2 - across**2) * np.outer(ray, ray)
        cube.update(sensors=[SENSOR_ID], measurement_source="single_rgbd",
                    depth_capture_at_s=pose.depth_host_s, covariance_m2=cov.tolist())
    return frame, cubes


class _Receiver(QuestCamera):
    """Reuse the standalone QCAM framing and strict exposure/subscription gates."""

    idle_s = 4.0  # QCAM data only. No changes to motion, pairing or depth gates.

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.stats = dict(connections=0, disconnects=0, idle_closes=0, received=0,
                          bytes_received=0, with_depth_flag=0, validated=0,
                          depth_status={}, last_rejection=None, last_sequence=None)
        self.last_frame = None
        if self.service.recording is not None:
            self.service.recording.summary["qcam"] = self.stats

    def event(self, state, **fields):
        self.recorder.write("qcam_link", state=state, received=self.stats["received"],
                            validated=self.stats["validated"], **fields)

    async def receive(self, reader, writer):
        if self.service.closing:
            writer.close()
            return
        if self.writer is not None or writer.get_extra_info("peername")[0] != self.telemetry.host:
            return await super().receive(reader, writer)
        self.stats["connections"] += 1
        self.last_frame = time.perf_counter()
        self.event("connected")
        try:
            await super().receive(reader, writer)
        finally:
            self.stats["disconnects"] += 1
            self.event("closed", shutdown=self.service.closing)
            self.last_frame = None

    def frame_received(self, size, *, sequence=None, status=None, depth=False):
        s = self.stats
        self.last_frame = time.perf_counter()
        s["last_received_perf_s"] = self.last_frame
        s["received"] += 1
        s["bytes_received"] += size
        s["with_depth_flag"] += int(depth)
        s["last_sequence"] = sequence
        counts = s["depth_status"]
        key = str(status)[:64]
        if len(counts) >= 32 and key not in counts:
            key = "other"
        counts[key] = counts.get(key, 0) + 1

    def check_idle(self):
        # A silent half-open stream would also reject replacement connections.
        # Unity's existing receive loop observes EOF and reconnects on its own.
        if (self.service.closing or self.last_frame is None or self.writer is None
                or self.writer.is_closing()):
            return
        elapsed = time.perf_counter() - self.last_frame
        if elapsed >= self.idle_s:
            self.stats["idle_closes"] += 1
            self.event("idle_close", idle_s=elapsed, last_sequence=self.stats["last_sequence"])
            self.notice("Quest camera idle. Waiting for automatic reconnect.")
            self.writer.close()

    def enqueue_capture(self, packet, meta):
        # QuestCamera calls this synchronously after capture_times().
        # The next UDP pose may arrive even before a waiting worker wakes. Bind
        # both exposure poses here, while the validated clock fit is still current.
        _, _, _, _, context, _, received, rgb, depth, _, _ = packet
        # tx is set before serialization and WriteAsync. The second span includes
        # socket buffering, Wi-Fi and PC receive scheduling, not just wire time.
        tx = meta["transmit_device_time_s"]
        timing = {}
        if -.002 <= tx-rgb <= .502:
            timing = dict(rgb_to_tx_ms=1000*(tx-rgb), depth_to_tx_ms=1000*(tx-depth),
                          tx_to_receive_ms=1000*(received-self.telemetry.mapper(received)(tx)))
        session = self.telemetry.pose["session_id"]
        pose, reason = None, "No Quest marker calibration"
        if self.service.poses is not None:
            try:
                pose = self.service.poses.resolve(self.telemetry, context, rgb, depth, received)
            except ValueError as error:
                reason = str(error)
        if pose is None:
            # A prior fit may still be running in the worker. Do not let its
            # old transform reappear after a failed registration.
            self.service._last_unbound = received
            self.service._inactive("Quest local only / no OTS", reason)
        self.stats["validated"] += 1
        self.pending = packet, session, pose, reason, timing
        archive = self.service.recording
        if archive is not None:
            try:
                archive.capture(packet, meta, self.telemetry, session, pose, reason,
                                self.service.display_poses)
            except Exception as exc:
                # An optional recording cannot reject or invalidate a live detection.
                archive.capture_failed(exc)

    def notice(self, reason, *, waiting=True):
        # An invalid newer frame must also invalidate any older in-flight fit.
        self.invalidate()
        text = reason.lower()
        if not text.startswith(("quest camera tcp connected", "quest camera idle")):
            self.stats["last_rejection"] = reason[:240]
        if "clock" in text or "telemetry" in text:
            label = "Waiting for Quest clock / pose"
        elif "depth" in text:
            label = "Waiting for measured depth"
        elif "task" in text:
            label = "Waiting for Quest panel"
        else:
            label = "Waiting for Quest RGB-D"
        self.service._inactive(label, reason)


class QuestStackVision:
    """Async stack camera adapter, with thread-safe status for the task UI.

    device_connection(device_id) returns (websocket, subscription_perf_s) or
    None. publish(row) is synchronous and nonblocking. publish(None) revokes
    the previous result. poses is an open QuestStackPose or None for diagnostics.
    fixed_observations(rgb_host_s, depth_host_s) optionally supplies contemporaneous
    fixed-camera candidates. All callbacks run on the receiving event loop.
    """

    def __init__(self, bind, quest_host, poses, cube_size_m, *, device_connection, publish,
                 camera_port=5001, telemetry_port=42123, recorder=None, fixed_observations=None,
                 recording=None, display_poses=None):
        if not math.isfinite(cube_size_m) or cube_size_m <= 0:
            raise ValueError("Quest requires a positive cube edge in metres")
        self.bind, self.camera_port, self.telemetry_port = bind, camera_port, telemetry_port
        self.poses, self.publish, self.device_connection = poses, publish, device_connection
        self.fixed_observations = fixed_observations
        self.recording, self.display_poses = recording, display_poses
        self.closing = False
        self.telemetry = QuestTelemetry(quest_host, poses.device_id if poses is not None else None)
        self.recorder = recorder if recorder is not None else ConsoleOnly()
        self.camera = _Receiver(self, self.telemetry, self.recorder, cube_size_m)
        self.color_subscribed_at = {}  # QuestCamera reads this after get_device_connection.
        self._lock = threading.Lock()
        self._latest = None
        self._last_unbound = -math.inf
        self._state = dict(active=False, message="Waiting for Quest RGB-D", reason="",
                           device_id=self.telemetry.device_id, world_id=None, session_id=None,
                           workcell_from_world=None, count=0, supported=0, observed_at_s=None)

    async def __aenter__(self):
        self.udp, _ = await asyncio.get_running_loop().create_datagram_endpoint(
            lambda: TelemetryProtocol(self.telemetry, self.recorder),
            local_addr=(self.bind, self.telemetry_port))
        try:
            self.tcp = await asyncio.start_server(self.camera.receive, self.bind, self.camera_port)
        except BaseException:
            self.udp.close()
            raise
        self._worker = asyncio.create_task(self._process(), name="quest-stack-rgbd")
        return self

    async def __aexit__(self, *args):
        self.closing = True
        self.udp.close()
        self.tcp.close()
        self._worker.cancel()
        if self.camera.writer is not None:
            self.camera.writer.close()
        await self.camera.closed.wait()
        await self.tcp.wait_closed()
        with suppress(asyncio.CancelledError):
            await self._worker

    def status(self):
        with self._lock:
            row = deepcopy(self._state)
        stamp = row["observed_at_s"]
        age = None if stamp is None else time.perf_counter() - stamp
        row.update(age_ms=None if age is None else round(age*1000, 1),
                   accepted=self.camera.accepted, dropped=self.camera.dropped)
        if row["active"] and not 0 <= age <= MAX_AGE_S:
            row.update(active=False, message="Quest RGB-D stale", workcell_from_world=None, count=0, supported=0)
        return row

    def get_device_connection(self, device_id):
        current = self.device_connection(device_id)
        if not current or not getattr(current[0], "remote_address", None):
            return None
        socket, stamp = current
        if not math.isfinite(stamp) or socket.remote_address[0] != self.telemetry.host:
            return None
        self.color_subscribed_at[device_id] = stamp
        return socket

    def set_available(self, available):
        # Called by QuestCamera on connection changes and sensor toggles.
        if not available:
            self._inactive("Waiting for Quest RGB-D")

    def _inactive(self, message, reason="", **fields):
        with self._lock:
            self._state.update(active=False, message=message, reason=reason,
                               workcell_from_world=None, count=0, supported=0)
            self._state.update(fields)
        if self._latest is not None:
            self._latest = None
            self.publish(None)

    def _revalidate(self, generation, socket, context, observed, received, session, pose):
        now = time.perf_counter()
        if not 0 <= now - observed <= MAX_AGE_S:
            raise ValueError("Quest exposure expired")
        if (generation != self.camera.generation
                or self.get_device_connection(context.device_id) is not socket
                or self.color_subscribed_at[context.device_id] > observed
                or context_key(self.telemetry.context(now)) != context_key(context)
                or self.telemetry.pose["session_id"] != session):
            raise ValueError("Quest subscription, session or world changed")
        if pose is not None:
            if received <= self._last_unbound:
                raise ValueError("Newer Quest frame lost OTS registration")
            self.poses.validate(pose.audit, now)

    async def _fit(self, bound):
        packet, session, pose, reason, timing = bound
        generation, socket, use_depth, payload, context, observed, received, rgb, depth, status, camera_pose = packet
        if not use_depth:
            raise ValueError("Measured Quest RGB-D required")
        fence = generation, socket, context, observed, received, session, pose
        self._revalidate(*fence)
        fit_start = time.perf_counter()
        frame, cubes = await asyncio.to_thread(detect_stack_frame, payload, self.camera.cube_size,
            context, observed, received, rgb, depth, pose, camera_pose)
        timing.update(receive_to_fit_ms=1000*(fit_start-received),
                      fit_ms=1000*(time.perf_counter()-fit_start))
        self._revalidate(*fence)
        identity = dict(device_id=context.device_id, session_id=session, world_id=context.world_id,
                        observed_at_s=observed, sequence=frame.sequence)
        frame.metadata.update(rgb_pose_source="sdk_world" if camera_pose is None else "center_eye+lens",
                              depth_status=status, rgb_device_s=rgb, depth_device_s=depth)
        row = dict(**identity, sensor_id=SENSOR_ID, received_at_s=received, metadata=frame.metadata,
                   detections=cubes, timing=timing)
        if pose is None:
            self.camera.dropped += 1
            self.recorder.write("quest_rgbd_local_only", reason=reason, **row)
            self._inactive("Quest local only / no OTS", reason, **identity, count=len(cubes))
            return
        transform = np.asarray(pose.workcell_from_world).tolist()
        fixed = self.fixed_observations(pose.rgb_host_s, pose.depth_host_s) if self.fixed_observations else []
        support = []
        if fixed:
            support = await asyncio.to_thread(surface_support, frame, pose, self.camera.cube_size, fixed)
            self._revalidate(*fence)
        row.update(workcell_from_world=transform, rgb_host_s=pose.rgb_host_s,
                   depth_host_s=pose.depth_host_s, audit=pose.audit, support=support)
        self.recorder.write("quest_rgbd_workcell", **row)
        self._revalidate(*fence)
        self._latest = fence
        with self._lock:
            self._state.update(**identity, active=True, message=f"RGB-D + OTS | {len(cubes)} fit, {len(support)} supported",
                               reason="", count=len(cubes), supported=len(support), workcell_from_world=transform)
        self.publish(row)
        self.camera.accepted += 1

    async def _process(self):
        camera = self.camera
        try:
            while True:
                try:
                    await asyncio.wait_for(camera.wake.wait(), timeout=.05)
                except TimeoutError:
                    camera.check_idle()
                    if self._latest is not None:
                        try:
                            self._revalidate(*self._latest)
                        except ValueError as error:
                            self._inactive("Quest RGB-D stale", str(error))
                    continue
                camera.wake.clear()
                packet, camera.pending = camera.pending, None
                if packet is None:
                    continue
                try:
                    await self._fit(packet)
                except (ValueError, OSError, cv2.error, Image.DecompressionBombError) as error:
                    camera.dropped += 1
                    self._inactive("Quest RGB-D rejected", str(error))
                    self.recorder.write("capture_rejected", reason=str(error))
        finally:
            self._inactive("Quest RGB-D offline")
