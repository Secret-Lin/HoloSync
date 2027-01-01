"""Run a single real Quest camera and the HoloSync task panel on the same PC."""
import argparse
import asyncio
from contextlib import AsyncExitStack
from datetime import datetime
import ipaddress
import json
import math
from pathlib import Path
import re
import struct
import sys
import time

import cv2
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from websockets.asyncio.server import serve
from holosync.color_sort_hardware import JsonlRecorder
from holosync.headset_local import HeadsetLocalServer, context_key
from holosync.quest_rgbd import (SENSOR_ID, QuestTelemetry, capture_times, detect_quest,
                                detect_quest_rgb, detect_quest_with_preview)
from tools.preview_quest_camera import MAX_MESSAGE
from tools.run_hl2_color_sort import TelemetryProtocol


class ConsoleOnly:
    def write(self, kind, **values):
        pass


def headset_depth_status(meta, number):
    # Older Quest builds omit this optional diagnostic. Never use it to admit a frame.
    if type(meta.get("frame_id")) is not int or meta["frame_id"] != number:
        return "unmatched_frame"
    status = meta.get("depth_status")
    if isinstance(status, str) and re.fullmatch(r"[a-z][a-z0-9_]{0,47}", status):
        return status
    return "not_reported"


class LiveDepthWindow:
    """Sample accepted frames for display, independently of the detection rate."""

    def __init__(self, cube_size):
        from holosync.quest_depth_overlay import QuestDepthOverlay
        from tools.preview_color_cubes import PreviewWindow

        self.window = PreviewWindow("HoloSync | Quest measured depth")
        self.window.root.minsize(550, 76)
        self.overlay = QuestDepthOverlay()
        self.cube_size = cube_size
        self.latest = None
        self.generation = 0
        self.next_sample = 0.
        self.enabled = True
        self.display_shape = None
        self.wait_reason = ""
        for button, event_type in ((1, cv2.EVENT_LBUTTONDOWN), (3, cv2.EVENT_RBUTTONDOWN)):
            self.window.image_label.bind(f"<Button-{button}>",
                lambda event, code=event_type: self.click(event, code))
        self.waiting()

    def click(self, event, code):
        if self.display_shape is not None:
            h, w = self.display_shape
            self.overlay.on_mouse(code, int(event.x * w / event.widget.winfo_width()),
                                  int(event.y * h / event.widget.winfo_height()))

    def clear(self):
        self.generation += 1
        self.latest = None

    def wants_frame(self, now):
        if not self.enabled or now < self.next_sample:
            return False
        self.next_sample = now + .20
        return True

    def publish(self, projection, sequence, observed_at, *, counts, skew_ms):
        self.latest = (self.generation, projection, sequence, observed_at, counts, skew_ms)

    def waiting(self):
        self.window.waiting("Waiting for a fresh measured RGB-D frame"
                            + (f"   |   {self.wait_reason}" if self.wait_reason else "") + "   |   Esc to stop")
        self.display_shape = None
        self.overlay.on_mouse(cv2.EVENT_RBUTTONDOWN, 0, 0)

    async def run(self, finished):
        shown_generation = -1
        shown_until = 0.
        shown_reason = self.wait_reason
        while self.window.pump():
            packet, self.latest = self.latest, None
            if packet is not None:
                generation, projection, sequence, observed, counts, skew_ms = packet
                if time.perf_counter() < observed + .75:
                    view = await asyncio.to_thread(self.overlay.render, projection.rgb, projection.depth_z_rgb,
                                                   sequence=sequence, cube_size_m=self.cube_size)
                    if generation == self.generation and time.perf_counter() < observed + .75:
                        status = (f"Fitted cubes   R {counts[0]}    G {counts[1]}    B {counts[2]}"
                                  f"       |       RGB-depth time gap {skew_ms:.0f} ms       |       Esc to stop")
                        self.window.show(cv2.cvtColor(view, cv2.COLOR_BGR2RGB), status)
                        self.display_shape = view.shape[:2]
                        shown_generation, shown_until = generation, observed + .75
            if ((self.display_shape is not None and
                 (shown_generation != self.generation or time.perf_counter() >= shown_until))
                    or (self.display_shape is None and shown_reason != self.wait_reason)):
                self.waiting()
                shown_reason = self.wait_reason
            await asyncio.sleep(.025)
        self.enabled = False
        finished.set()


class TimedDepthRecording:
    """A finite clip, timed from a qualified frame and written outside the detector."""

    def __init__(self, writer, seconds, delay, finished, *, record_source=False):
        self.writer, self.seconds, self.delay = writer, seconds, delay
        self.record_source = record_source
        self.finished = finished
        self.ready_at = self.deadline = self.timer = None
        self.next_sample = 0.
        self.pending = self.worker = self.error = None
        self.replaced = 0

    def wants_frame(self, now):
        return (not self.finished.is_set() and now >= self.next_sample
                and (self.ready_at is None or now >= self.ready_at)
                and (self.deadline is None or now < self.deadline))

    def publish(self, projection, sequence, observed_at, *, counts, skew_ms, rgb_device_s=None, depth_device_s=None,
                source_packet=None, rgb_camera_world_pose=None):
        now = time.perf_counter()
        if self.finished.is_set() or (self.deadline is not None and observed_at >= self.deadline):
            return
        if self.ready_at is None:
            self.ready_at = observed_at + self.delay
            if self.delay:
                print(f"Quest RGB-D ready. Get into position: {self.delay:g} s before recording.", flush=True)
        if observed_at < self.ready_at or now < self.next_sample:
            return
        if self.deadline is None:
            self.deadline = observed_at + self.seconds
            self.timer = asyncio.get_running_loop().call_later(max(0., self.deadline - now), self.finished.set)
            print(f"Recording for {self.seconds:g} s. Keep looking at the workbench.", flush=True)
            recording_sound(done=False)
        self.next_sample = now + .25
        if self.pending is not None:
            self.replaced += 1
        measurements = dict(counts=counts, skew_ms=skew_ms, rgb_device_s=rgb_device_s, depth_device_s=depth_device_s)
        if rgb_camera_world_pose is not None:
            measurements["rgb_camera_world_pose"] = rgb_camera_world_pose
        if self.record_source:
            measurements["source_packet"] = source_packet
        self.pending = (projection, sequence, observed_at, measurements)
        if self.worker is None or self.worker.done():
            self.worker = asyncio.create_task(self._write_pending())

    async def _write_pending(self):
        try:
            while self.pending is not None:
                frame, self.pending = self.pending, None
                projection, sequence, observed_at, measurements = frame
                await asyncio.to_thread(self.writer.write, projection, sequence, observed_at, **measurements)
        except Exception as error:
            self.error, self.pending = error, None
            self.finished.set()

    def interrupt(self):
        if self.deadline is not None:
            self.finished.set()
        else:
            self.ready_at = None

    async def close(self):
        if self.timer is not None:
            self.timer.cancel()
        if self.worker is not None:
            await self.worker
        if self.error is not None:
            raise OSError(f"Could not save Quest recording to {self.writer.folder}: {self.error}") from self.error


def recording_sound(*, done):
    if sys.platform == "win32":
        import winsound
        try:
            winsound.MessageBeep(winsound.MB_ICONASTERISK if done else winsound.MB_OK)
        except RuntimeError:
            pass  # The workbench PC may have no active audio device.


class QuestCamera:
    def __init__(self, service, telemetry, recorder, cube_size, *, allow_rgb=False, rgb_only_mode=False, preview=None):
        self.service, self.telemetry, self.recorder = service, telemetry, recorder
        self.cube_size, self.allow_rgb = cube_size, allow_rgb
        self.rgb_only_mode = rgb_only_mode
        self.preview = preview
        self.clip = None
        self.writer = self.pending = None
        self.generation = 0
        self.wake = asyncio.Event()
        self.closed = asyncio.Event()
        self.closed.set()
        self.last_notice = None
        self.last_print = 0.
        self.accepted = self.dropped = 0

    def enqueue_capture(self, packet, meta):
        """One replaceable slot. Adapters may bind metadata before the next UDP event."""
        self.pending = packet

    def frame_received(self, size, *, sequence=None, status=None, depth=False):
        """Optional diagnostics before exposure filtering. Never implies acceptance."""

    def notice(self, reason, *, waiting=True):
        now = time.perf_counter()
        if self.preview is not None:
            self.preview.wait_reason = reason if waiting else ""
        if (self.last_notice != reason and now - self.last_print > 1) or now - self.last_print > 5:
            print(f"{reason} | accepted={self.accepted} dropped={self.dropped}", flush=True)
            self.last_notice, self.last_print = reason, now

    def invalidate(self):
        self.generation += 1
        self.pending = None
        self.service.set_available(False)
        if self.preview is not None:
            self.preview.clear()
        if self.clip is not None:
            self.clip.interrupt()

    async def receive(self, reader, writer):
        if writer.get_extra_info("peername")[0] != self.telemetry.host or self.writer is not None:
            writer.close()
            await writer.wait_closed()
            return
        self.writer = writer
        connected_at = time.perf_counter()
        self.closed.clear()
        self.invalidate()
        meta = None
        enabled = True
        last_number = -1
        try:
            self.notice("Quest camera TCP connected; waiting for frames")
            while True:
                length, kind = struct.unpack(">II", await reader.readexactly(8))
                if not 4 < length <= MAX_MESSAGE or kind not in (1, 2) or (kind == 2 and length > 8192):
                    raise ValueError("Invalid camera framing")
                payload = await reader.readexactly(length - 4)
                if kind == 2:
                    command = json.loads(payload)
                    if not isinstance(command, dict):
                        raise ValueError("Invalid camera control")
                    meta = command if command.get("cmd") == "holosync_camera_frame" else None
                    if command.get("cmd") == "sensor_toggle":
                        enabled = command.get("active") is True
                        self.invalidate()
                    continue
                bound_meta, meta = meta, None
                if not enabled:
                    self.frame_received(len(payload), status="stream_disabled")
                    continue
                if len(payload) < 136 or payload[:4] != b"QCAM":
                    raise ValueError("Missing QCAM header")
                number = struct.unpack_from("<Q", payload, 8)[0]
                if not bound_meta or number <= last_number:
                    self.frame_received(len(payload), sequence=number, status="unbound_or_repeat")
                    self.notice("Missing per-frame binding or repeated QCAM frame; check installed Quest version")
                    continue
                last_number = number
                received = time.perf_counter()
                depth_status = headset_depth_status(bound_meta, number)
                try:
                    has_depth = (struct.unpack_from("<i", payload, 132)[0] & 1) != 0
                    self.frame_received(len(payload), sequence=number, status=depth_status, depth=has_depth)
                    if not has_depth and not (self.allow_rgb or self.rgb_only_mode):
                        raise ValueError(f"RGB received without qualified depth (strict RGB-D mode) | depth_status={depth_status}")
                    context, observed, rgb, depth = capture_times(bound_meta, number, self.telemetry,
                        received, rgb_only=not has_depth, rgb_only_mode=self.rgb_only_mode)
                    socket = self.service.get_device_connection(context.device_id)
                    if socket is None or socket.remote_address[0] != self.telemetry.host:
                        raise ValueError("Waiting for this Quest task panel to connect")
                    if observed < max(connected_at, self.service.color_subscribed_at[context.device_id]):
                        raise ValueError("Camera capture predates the current TCP or task subscription")
                    camera_pose = self.telemetry.rgb_camera_world_pose(bound_meta, payload, rgb)
                    if self.pending is not None:
                        self.dropped += 1
                    use_depth = has_depth and not self.rgb_only_mode
                    self.enqueue_capture((self.generation, socket, use_depth, payload, context, observed, received,
                                          rgb, depth, depth_status, camera_pose), bound_meta)
                    self.wake.set()
                except ValueError as error:
                    self.dropped += 1
                    self.recorder.write("capture_rejected", sequence=number, reason=str(error), depth_status=depth_status)
                    self.notice(str(error))
                await asyncio.sleep(0)
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        except (OSError, ValueError) as error:
            self.notice(f"Camera connection closed: {error}")
        finally:
            self.invalidate()
            self.writer = None
            writer.close()
            self.closed.set()

    async def process(self):
        while True:
            await self.wake.wait()
            self.wake.clear()
            packet, self.pending = self.pending, None
            if packet is None:
                continue
            generation, socket, use_depth, payload, context, observed, received, rgb_time, depth_time, depth_status, camera_pose = packet
            if time.perf_counter() - observed > .5:
                self.dropped += 1
                continue
            try:
                inputs = (payload, self.cube_size, context, observed, received, rgb_time, depth_time)
                projection = None
                now = time.perf_counter()
                for_preview = use_depth and self.preview is not None and self.preview.wants_frame(now)
                for_clip = use_depth and self.clip is not None and self.clip.wants_frame(now)
                if for_preview or for_clip:
                    frame, detections, projection = await asyncio.to_thread(detect_quest_with_preview, *inputs,
                                                                           camera_world_pose=camera_pose)
                elif self.rgb_only_mode:
                    frame, detections = await asyncio.to_thread(detect_quest_rgb, *inputs, rgb_only_mode=True,
                                                                camera_world_pose=camera_pose)
                else:
                    detect = detect_quest if use_depth else detect_quest_rgb
                    frame, detections = await asyncio.to_thread(detect, *inputs, camera_world_pose=camera_pose)
                async with self.service.lock:
                    if (generation != self.generation or self.service.get_device_connection(context.device_id) is not socket
                            or context_key(self.telemetry.context(time.perf_counter())) != context_key(context)):
                        raise ValueError("Camera, task connection, or tracked world changed during detection")
                    changed = self.service.bind_context(context)
                    if changed:
                        if self.preview is not None:
                            self.preview.clear()
                        if self.clip is not None:
                            self.clip.interrupt()
                    self.service.submit_frame(context, frame, detections)
                    counts = tuple(sum(d["color"] == color for d in detections) for color in ("red", "green", "blue"))
                    if for_clip:
                        self.clip.publish(projection, frame.sequence, observed, counts=counts,
                                          skew_ms=abs(rgb_time - depth_time) * 1000,
                                          rgb_device_s=rgb_time, depth_device_s=depth_time, source_packet=payload,
                                          rgb_camera_world_pose=camera_pose)
                    if for_preview:
                        self.preview.publish(projection, frame.sequence, observed, counts=counts,
                                             skew_ms=abs(rgb_time - depth_time) * 1000)
                    elif not use_depth and self.preview is not None:
                        self.preview.clear()
                    method = frame.metadata["observation_method"]
                    pose_source = "sdk_world" if camera_pose is None else "center_eye+lens"
                    frame.metadata["rgb_pose_source"] = pose_source
                    if camera_pose is not None:
                        raw_y = struct.unpack_from("<f", payload, 68)[0]
                        if math.isfinite(raw_y):
                            frame.metadata["raw_minus_used_y_m"] = raw_y - camera_pose[1]
                    self.service.color_sort.observation_method = method
                    self.recorder.write("rgbd_pair" if use_depth else "rgb_size_estimate", sequence=frame.sequence,
                        received_at_s=received, observed_at_s=observed, rgb_device_s=rgb_time,
                        depth_device_s=depth_time if use_depth else None, metadata=frame.metadata, depth_status=depth_status)
                    await self.service.broadcast_color_sort()
                self.accepted += 1
                count_text = f"red={counts[0]} green={counts[1]} blue={counts[2]}"
                report_depth_status = not use_depth and not self.rgb_only_mode
                pose_text = f"pose={pose_source}"
                if "raw_minus_used_y_m" in frame.metadata:
                    pose_text += f" rawY-usedY={frame.metadata['raw_minus_used_y_m']*1000:+.0f}mm"
                self.notice(f"{method} | {count_text} | {pose_text}" + (f" | depth_status={depth_status}" if report_depth_status else ""),
                            waiting=report_depth_status)
            except (ValueError, OSError, cv2.error, Image.DecompressionBombError) as error:
                self.dropped += 1
                self.recorder.write("capture_rejected", reason=str(error))
                self.notice(str(error))

    async def heartbeat(self):
        while True:
            async with self.service.lock:
                try:
                    context = self.telemetry.context(time.perf_counter())
                    changed = self.service.bind_context(context)
                    if changed or self.service.get_device_connection(context.device_id) is None:
                        if self.preview is not None:
                            self.preview.clear()
                        if self.clip is not None:
                            self.clip.interrupt()
                except ValueError as error:
                    self.service.set_available(False)
                    if self.preview is not None:
                        self.preview.clear()
                    self.notice(str(error))
                self.service.color_sort.poll()
                await self.service.broadcast_color_sort()
            await asyncio.sleep(.1)


async def run(args):
    cube_size = args.cube_size_mm / 1000
    rgb_only_mode = getattr(args, "rgb_only", False)
    recording = {"cube_size_m": cube_size, "quest_host": args.quest_host, "mode": "headset_local",
        "task_mode": "perception_only", "rgb_size_estimate": args.rgb_size_estimate, "rgb_only": rgb_only_mode}
    async with AsyncExitStack() as resources:
        recorder = JsonlRecorder(args.output, recording, clock=time.perf_counter) if args.output else ConsoleOnly()
        if args.output:
            resources.callback(recorder.close)
        state = QuestTelemetry(args.quest_host)
        service = HeadsetLocalServer(recorder, cube_size=cube_size, sensor_id=SENSOR_ID,
                                     capture_while_connected=True, camera_ingress="quest_qcam")
        camera = QuestCamera(service, state, recorder, cube_size, allow_rgb=args.rgb_size_estimate,
                             rgb_only_mode=rgb_only_mode)
        udp, _ = await asyncio.get_running_loop().create_datagram_endpoint(lambda: TelemetryProtocol(state, recorder),
            local_addr=(args.bind, args.telemetry_port))
        resources.callback(udp.close)
        await resources.enter_async_context(await serve(service.handle, args.bind, args.port, max_size=65536,
            max_queue=16, ping_interval=10, ping_timeout=10, close_timeout=2))
        tcp = await resources.enter_async_context(await asyncio.start_server(camera.receive, args.bind, args.camera_port))
        finished = asyncio.Event()
        clip_folder = None
        if getattr(args, "record_seconds", None) is not None:
            from holosync.quest_depth_recording import QuestDepthWriter
            clip_folder = args.record_dir or ROOT / "artifacts" / "quest_depth_clips" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            writer = QuestDepthWriter(clip_folder, cube_size)
            camera.clip = TimedDepthRecording(writer, args.record_seconds, args.record_delay, finished,
                                              record_source=getattr(args, "record_source", False))
            resources.push_async_callback(camera.clip.close)
            if camera.clip.record_source:
                print("Recording the original SDK depth grid and projection data for each saved frame.", flush=True)
            print(f"Quest recording: {clip_folder}\nWaiting for a qualified measured RGB-D frame.", flush=True)
        if getattr(args, "preview", False):
            from tkinter import TclError
            try:
                camera.preview = LiveDepthWindow(cube_size)
            except TclError as error:
                raise OSError(f"Could not open the Quest depth window: {error}") from error
            resources.callback(camera.preview.window.close)
        print(f"Single Quest {args.quest_host} | ws://{args.bind}:{args.port} | camera TCP {args.camera_port}"
              f" | clock UDP {args.telemetry_port}", flush=True)
        if rgb_only_mode:
            print("RGB-only arrow test: positions estimated from cube size and RGB. Select Next track on the Quest.",
                  flush=True)
        else:
            print("Depth mode: " + ("measured RGB-D; allow known-size RGB estimate when depth unavailable"
                  if args.rgb_size_estimate else "qualified measured RGB-D only"), flush=True)
        print("No target geometry. No automatic placement success. "
              + (f"Event log: {args.output}" if args.output else "No event log.") + " Ctrl+C stops.", flush=True)
        recorder.write("session_started")
        try:
            if args.duration is not None:
                timer = asyncio.get_running_loop().call_later(args.duration, finished.set)
                resources.callback(timer.cancel)
            async with asyncio.TaskGroup() as tasks:
                background = [tasks.create_task(camera.process()), tasks.create_task(camera.heartbeat())]
                if camera.preview is not None:
                    background.append(tasks.create_task(camera.preview.run(finished)))
                try:
                    await finished.wait()
                finally:
                    for task in background:
                        task.cancel()
        finally:
            tcp.close()
            if camera.writer is not None:
                camera.writer.close()
                await camera.closed.wait()
            service.set_available(False)
            recorder.write("session_stopped", final_snapshot=service.color_sort.snapshot())
    if clip_folder is not None:
        print(f"Saved {writer.count} measured frames to {clip_folder} (storage backlog: {camera.clip.replaced} skipped).",
              flush=True)
        if writer.count:
            recording_sound(done=True)
        return clip_folder if writer.count else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bind", required=True, help="This PC's Wi-Fi IPv4")
    parser.add_argument("--quest-host", required=True, help="Exact headset Wi-Fi IPv4")
    parser.add_argument("--cube-size-mm", type=float, default=30.)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--camera-port", type=int, default=5001)
    parser.add_argument("--telemetry-port", type=int, default=42123)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--rgb-size-estimate", action="store_true", help="Allow isolated known-size cube silhouette fits when no qualified depth is available")
    modes.add_argument("--rgb-only", action="store_true", help="Use RGB, camera pose and cube size for all arrow positions, including frames carrying depth")
    parser.add_argument("--preview", action="store_true", help="Open a live RGB and measured-depth inspection window. Closing it stops the test.")
    parser.add_argument("--record-seconds", type=float, help="Record a measured RGB-D clip, then open paused replay")
    parser.add_argument("--record-source", action="store_true",
                        help="Also keep each sampled frame's original QCAM packet with the SDK depth grid and projection metadata")
    parser.add_argument("--record-delay", type=float, default=10., help="Preparation seconds after the first qualified frame (default: 10)")
    parser.add_argument("--record-dir", type=Path, help="New clip directory (default: artifacts/quest_depth_clips/<timestamp>)")
    parser.add_argument("--no-replay", action="store_true", help="Save the clip and exit without opening the player")
    parser.add_argument("--duration", type=float)
    parser.add_argument("--output", type=Path, help="Optional new folder for JSON event logs (no images)")
    args = parser.parse_args()
    try:
        if args.rgb_only and (args.preview or args.record_seconds is not None):
            raise ValueError("--preview and --record-seconds inspect measured depth; use --rgb-only alone for the headset arrow test")
        args.bind, args.quest_host = str(ipaddress.IPv4Address(args.bind)), str(ipaddress.IPv4Address(args.quest_host))
        if not 10 <= args.cube_size_mm <= 150 or any(not 1 <= p <= 65535 for p in (args.port, args.camera_port, args.telemetry_port)):
            raise ValueError("Expected measured cube size 10..150 mm and valid ports")
        if args.duration is not None and not 0 < args.duration < float("inf"):
            raise ValueError("Expected finite positive duration")
        if args.record_seconds is not None and not 0 < args.record_seconds < float("inf"):
            raise ValueError("Expected finite positive recording duration")
        if not 0 <= args.record_delay < float("inf"):
            raise ValueError("Expected finite non-negative recording delay")
        if args.record_dir and args.record_seconds is None:
            raise ValueError("--record-dir requires --record-seconds")
        if args.record_source and args.record_seconds is None:
            raise ValueError("--record-source requires --record-seconds")
        clip_folder = asyncio.run(run(args))
        if clip_folder is not None and not args.no_replay:
            from tools.replay_quest_depth import replay
            replay(clip_folder)
    except KeyboardInterrupt:
        pass
    except (ValueError, OSError) as error:
        parser.exit(2, f"Quest workflow stopped: {error}\n")


if __name__ == "__main__":
    main()
