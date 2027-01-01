"""Optional, bounded, write-only Stack9 Quest archive. Never feeds the controller."""
from __future__ import annotations

import json
from pathlib import Path
import queue
import shutil
import struct
import threading
import time

import numpy as np
from scipy.spatial.transform import Rotation

from .quest_rgbd import OPTICAL_TO_UNITY, UNITY_TO_PROTOCOL
from .quest_stack_pose import _eye, _matrix
from tools.preview_quest_camera import QCAM, parse_frame


PANEL_FIELDS = ("phase", "title", "detail", "step", "final_review", "mode", "feedback", "allowed",
                "sensor", "ots", "local_world_id", "markers_valid", "targets", "notice", "twin")
POSE_FIELDS = ("type", "device_id", "session_id", "world_id", "sensor_world_revision", "pose_frame_id",
               "pose_time_semantics", "tracking_valid", "query_time", "local_time", "position_unity",
               "rotation_unity_xyzw", "sequence")
RESERVE_BYTES = 2 * 1024**3


def _line(row):
    return json.dumps(row, allow_nan=False, ensure_ascii=False, separators=(",", ":")) + "\n"


def _json(path, value):
    path.write_text(_line(value), encoding="utf-8")


def _matrix_at(heads, t):
    pose, _ = _eye(heads, [row[0] for row in heads], t)
    return _matrix(pose)


def _poses(row, camera, heads, registered, resolver):
    # Unity centre eye and the calibrated lens are different origins. All exported
    # matrices use the project's right-handed convention. Camera axes are right/down/forward.
    local = np.eye(4)
    local[:3, :3] = UNITY_TO_PROTOCOL @ Rotation.from_quat(camera[3:]).as_matrix() @ OPTICAL_TO_UNITY
    local[:3, 3] = UNITY_TO_PROTOCOL @ camera[:3]
    row["world_from_rgb_optical"] = local.tolist()
    eyes = {}
    for name in ("rgb", "depth"):
        try:
            eyes[name] = _matrix_at(heads, row[name+"_device_s"])
            row["world_from_eye_at_"+name] = eyes[name].tolist()
        except (ValueError, KeyError, IndexError) as exc:
            row["eye_issue_"+name] = str(exc)
    if resolver is not None:
        registered = resolver()
    if registered is None:
        return
    ots = registered.ots_from_world
    row.update(ots_from_world=ots.tolist(), ots_from_rgb_optical=(ots @ local).tolist(),
               workcell_from_world=registered.workcell_from_world.tolist(), pose_audit=registered.audit)
    for name, transform in (("rgb", ots), ("depth", registered.depth_ots_from_world)):
        if transform is not None and name in eyes:
            row["ots_from_eye_at_"+name] = (transform @ eyes[name]).tolist()
    if registered.depth_ots_from_world is not None:
        row["ots_from_world_at_depth"] = registered.depth_ots_from_world.tolist()


def read_qcam(folder, row):
    """Return the exact transmitted QCAM packet for existing offline decoders."""
    root = Path(folder).resolve()
    paths = [(root / row[k]).resolve() for k in ("rgb", "depth")]
    if not all(p.is_relative_to(root) for p in paths):
        raise ValueError("Frame path outside recording")
    packet = bytes.fromhex(row["qcam_header_hex"]) + paths[0].read_bytes() + paths[1].read_bytes()
    if parse_frame(packet).number != row["sequence"]:
        raise ValueError("Index and QCAM sequence differ")
    return packet


class QuestRecording:
    """One disk worker per run. Reserve queue space for events even if the disk stalls."""

    def __init__(self, root, *, metadata=None, max_frames=16, max_bytes=64*1024**2):
        self.folder = Path(root) / "quest_recording"
        self.metadata = metadata or {}
        self.max_frames, self.max_bytes = max_frames, max_bytes
        self._items = queue.Queue(maxsize=2048)
        self._lock = threading.Lock()
        self._closing = threading.Event()
        self._pending = self._bytes = 0
        self._thread = threading.Thread(target=self._worker, name="quest-archive", daemon=True)
        self.summary = dict(frames_written=0, frames_dropped=0, events_written=0, events_dropped=0,
                            peak_pending_frames=0, bytes_rgbd=0, frames_with_ots=0, error=None,
                            frames_enqueued=0, peak_frame_queue_ms=0., peak_save_ms=0.)

    def __enter__(self):
        self.folder.mkdir(parents=True, exist_ok=False)
        self._capacity()
        for sub in ("rgb", "depth"):
            (self.folder/sub).mkdir()
        _json(self.folder/"manifest.json", dict(schema="holosync.quest-recording.v1",
              started_perf_s=time.perf_counter(), started_unix_s=time.time(),
              clock="PC perf_counter seconds except *_device_s and *_unix_s",
              frame="T_A_B maps B into A, right-handed, metres. RGB optical x right y down z forward.",
              depth="Original DPT2 with 200-byte header. Native texture values are not millimetres.",
              source="Paired, timestamp-qualified QCAM ingress before latest-only selection. Not a screen recording.",
              metadata=self.metadata))
        self._thread.start()
        return self

    def _capacity(self):
        if shutil.disk_usage(self.folder).free < RESERVE_BYTES:
            raise OSError("Quest archive needs at least 2 GiB free for station logs")

    def _push(self, payload, fields):
        frame = payload is not None
        size = len(payload) if frame else 0
        with self._lock:
            if (self._closing.is_set() or self.summary["error"] or
                    (frame and (self._pending >= self.max_frames or self._bytes + size > self.max_bytes))):
                self.summary["frames_dropped" if frame else "events_dropped"] += 1
                return False
            if frame:
                fields["_queued_perf_s"] = time.perf_counter()
            try:
                self._items.put_nowait((payload, fields))
            except queue.Full:
                self.summary["frames_dropped" if frame else "events_dropped"] += 1
                return False
            if frame:
                self._pending += 1
                self._bytes += size
                self.summary["frames_enqueued"] += 1
                self.summary["peak_pending_frames"] = max(self.summary["peak_pending_frames"], self._pending)
        return True

    def frame(self, payload, **fields):
        return self._push(payload, fields)

    def capture_failed(self, exc):
        with self._lock:
            self.summary["frames_dropped"] += 1
            self.summary["last_invalid_record"] = str(exc)[:200]

    def event(self, kind, **fields):
        return self._push(None, dict(fields, event=kind, logged_perf_s=time.perf_counter()))

    def panel(self, snapshot):
        panel = snapshot.get("stack9_operator")
        if panel and panel.get("paired"):
            self.event("panel_sent", revision=snapshot.get("revision"),
                       panel={k: panel[k] for k in PANEL_FIELDS if k in panel})

    def capture(self, packet, meta, telemetry, session, pose, reason, display_poses):
        _, _, _, payload, context, observed, received, rgb, depth, status, override = packet
        mapper = telemetry.mapper(received)
        mode = "registered" if pose is not None else "local"
        if self.metadata.get("candidate"):
            mode = "candidate_display_only"
        resolver = None
        if display_poses is not None:
            mode = "candidate_display_only"
            try:
                resolver = display_poses.bind_exposures(telemetry, context, rgb, depth, received)
                reason = ""
            except (ValueError, KeyError, TypeError) as exc:
                reason = str(exc)
        return self.frame(payload, session_id=session, device_id=context.device_id,
                          world_id=context.world_id, sensor_world_revision=context.revision,
                          observed_at_s=observed, received_at_s=received,
                          rgb_device_s=rgb, depth_device_s=depth,
                          rgb_host_s=mapper(rgb), depth_host_s=mapper(depth),
                          transmit_device_s=meta["transmit_device_time_s"], depth_status=status,
                          pose_source=mode, pose_issue=reason if pose is None else "",
                          _heads=tuple(telemetry.head_poses), _pose=pose,
                          _resolver=resolver, _override=override)

    def _save(self, payload, row, index):
        packet = parse_frame(payload)
        if not packet.depth_size:
            raise ValueError("Missing DPT2 depth")
        stem = f"{self.summary['frames_written']:07d}_{packet.number}"
        jpg, dpt = f"rgb/{stem}.jpg", f"depth/{stem}.dpt2"
        fx, fy, cx, cy = struct.unpack_from("<4f", payload, 40)
        row.update(sequence=packet.number, rgb=jpg, depth=dpt, rgb_size=packet.size, depth_size=packet.depth_size,
                   qcam_header_hex=payload[:QCAM.size].hex(), intrinsics_top_down=[fx,fy,cx,packet.size[1]-1-cy])
        heads, pose, resolver, override = (row.pop(k, None) for k in ("_heads","_pose","_resolver","_override"))
        camera = struct.unpack_from("<7f", payload, 64) if override is None else override
        row["camera_pose_unity_xyzw"] = list(camera)
        row["camera_pose_source"] = "sdk_world" if override is None else "center_eye+lens"
        try:
            _poses(row, camera, heads or (), pose, resolver)
        except (ValueError, TypeError, KeyError, AttributeError, IndexError, ArithmeticError, np.linalg.LinAlgError) as exc:
            row["pose_issue"] = str(exc)
        line = _line(row)
        (self.folder/jpg).write_bytes(packet.jpeg)
        (self.folder/dpt).write_bytes(memoryview(payload)[QCAM.size+len(packet.jpeg):])
        index.write(line)
        self.summary["frames_written"] += 1
        self.summary["frames_with_ots"] += int("ots_from_rgb_optical" in row)
        self.summary["bytes_rgbd"] += len(payload) - QCAM.size
        if self.summary["frames_written"] == 1 and not self.metadata.get("offline_benchmark"):
            print("Quest RGB-D | first frame saved", flush=True)

    def _failure(self, exc):
        self.summary["error"] = str(exc)[:240] or type(exc).__name__
        print("Quest recording stopped |", self.summary["error"], flush=True)

    def _worker(self):
        try:
            with (self.folder/"frames.jsonl").open("x", encoding="utf-8", buffering=1) as index, \
                    (self.folder/"events.jsonl").open("x", encoding="utf-8", buffering=1) as events:
                while not self._closing.is_set() or not self._items.empty():
                    try:
                        payload, fields = self._items.get(timeout=.05)
                    except queue.Empty:
                        continue
                    frame = payload is not None
                    dropped = "frames_dropped" if frame else "events_dropped"
                    try:
                        if self.summary["error"]:
                            self.summary[dropped] += 1
                        elif frame:
                            started = time.perf_counter()
                            fields["archive_queue_ms"] = 1000*(started-fields.pop("_queued_perf_s"))
                            self.summary["peak_frame_queue_ms"] = max(
                                self.summary["peak_frame_queue_ms"], fields["archive_queue_ms"])
                            if self.summary["frames_written"] % 32 == 0:
                                self._capacity()
                            self._save(payload, fields, index)
                            self.summary["peak_save_ms"] = max(
                                self.summary["peak_save_ms"], 1000*(time.perf_counter()-started))
                        else:
                            events.write(_line(fields))
                            self.summary["events_written"] += 1
                    except (ValueError, TypeError, struct.error) as exc:
                        self.summary[dropped] += 1
                        self.summary["last_invalid_record"] = str(exc)[:200]
                    except Exception as exc:
                        self.summary[dropped] += 1
                        self._failure(exc)
                    finally:
                        if frame:
                            with self._lock:
                                self._pending -= 1
                                self._bytes -= len(payload)
        except Exception as exc:
            self._failure(exc)

    def __exit__(self, *_):
        with self._lock:
            self._closing.set()
        self._thread.join(timeout=10.)
        if self._thread.is_alive():
            self._failure(TimeoutError("Disk writer did not finish draining within 10 s"))
            return
        self.summary["ended_perf_s"] = time.perf_counter()
        try:
            _json(self.folder/"summary.json", self.summary)
        except OSError as exc:
            self._failure(exc)
