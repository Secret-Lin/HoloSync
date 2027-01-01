"""PV + Long Throw RGB-D adapter for the application's current HL2 local world.

Based on the locally installed hl2ss ``sample_rgbd_pv.py`` transform convention:
the SDK's 4x4 matrices multiply row vectors. Public matrices in this module use
column vectors, right-handed metres. Raw sensor packets contain no world ID;
the caller must provide fresh, matching HoloSync sensor-world telemetry and a
device-QPC-to-host-monotonic clock mapping. Receiving bytes is not clock sync.

No module import opens a device. IMU streams are available in hl2ss but are not
substituted for RGB-D or fed into the cube detector by this adapter.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from contextlib import suppress
import hashlib
import importlib
from pathlib import Path
import sys
import threading
import time
from typing import Callable

import cv2
import numpy as np

from .color_sort_rgb import color_masks, detect_colored_cubes


class HL2FrameRejected(ValueError):
    """No trustworthy aligned observation is available for this input pair."""


class HL2TimingRejected(HL2FrameRejected):
    """This sample missed its timing window; the underlying world is still valid."""


class HL2StreamError(RuntimeError):
    """A recoverable hl2ss transport or receiver failure with its endpoint."""
    def __init__(self, stage, host, port, detail):
        self.stage, self.host, self.port, self.detail = stage, host, int(port), str(detail)
        # The SDK may return a multiline receiver-thread traceback. Keep it in
        # the event record and present the last line in the terminal.
        brief = self.detail.strip().splitlines()
        super().__init__(f"{stage} ({host}:{port}): {brief[-1] if brief else 'no diagnostic'}")


def _finite(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)) or not np.isfinite(value):
        raise HL2FrameRejected(f"{name} must be finite")
    return float(value)


def _rigid(matrix, name):
    matrix = np.asarray(matrix, dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise HL2FrameRejected(f"{name} must be a finite 4x4 transform")
    rotation = matrix[:3, :3]
    if (not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-5, rtol=0)
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=.002, rtol=0)
            or abs(np.linalg.det(rotation) - 1) > .002):
        raise HL2FrameRejected(f"{name} is not a proper rigid transform")
    return matrix


@dataclass(frozen=True)
class HL2WorldContext:
    device_id: str
    world_id: str
    revision: int
    bound_device_time_s: float
    received_at_s: float
    tracking_valid: bool = True
    sensor_world_ready: bool = True

    def validate(self, now, maximum_age_s=.75):
        if (not isinstance(self.device_id, str) or not self.device_id.strip()
                or not isinstance(self.world_id, str) or not self.world_id.strip()
                or isinstance(self.revision, bool) or not isinstance(self.revision, int) or self.revision < 1):
            raise HL2FrameRejected("explicit device/world/revision context required")
        if self.tracking_valid is not True or self.sensor_world_ready is not True:
            raise HL2FrameRejected("headset tracking or hl2ss world binding unavailable")
        bound = _finite(self.bound_device_time_s, "world binding time")
        received = _finite(self.received_at_s, "context receipt time")
        now = _finite(now, "host monotonic time")
        if bound <= 0 or received > now or now - received > maximum_age_s:
            raise HL2FrameRejected("sensor world context is stale or invalid")


@dataclass
class HL2RGBDFrame:
    sensor_id: str
    device_id: str
    world_id: str
    world_revision: int
    sequence: int
    observed_at_s: float
    received_at_s: float
    device_time_s: float
    pv_device_time_s: float
    rgb: np.ndarray
    depth: np.ndarray
    points_optical: np.ndarray
    world_from_depth: np.ndarray
    focal_px: float
    metadata: dict
    frame_id: str = "headset_local_world"


def align_rgbd(depth_raw, depth_uv2xy, depth_scale, depth_extrinsics_row,
               depth_pose_row, pv_rgb, pv_pose_row, pv_focal_length,
               pv_principal_point, *, maximum_depth_m=3.):
    """Align PV RGB to the raw LT depth grid using both capture-time poses.

    ``depth_uv2xy`` contains raw calibrated rays, so no resampled pinhole
    approximation or square-focal assumption is needed. RM raw depth is radial;
    dividing by ray norm gives positive optical-axis depth. The point array is
    raw depth optical (+X right,+Y down,+Z forward), not Unity coordinates.
    """
    raw = np.asarray(depth_raw, dtype=float)
    rays_xy = np.asarray(depth_uv2xy, dtype=float)
    color = np.asarray(pv_rgb)
    scale = _finite(depth_scale, "RM depth scale")
    limit = _finite(maximum_depth_m, "maximum depth")
    if scale <= 0 or limit <= .01 or raw.ndim != 2 or rays_xy.shape != (*raw.shape, 2):
        raise HL2FrameRejected("depth/calibration dimensions or range invalid")
    if color.ndim != 3 or color.shape[2] != 3 or color.dtype != np.uint8 or min(color.shape[:2]) < 2:
        raise HL2FrameRejected("PV image must be RGB uint8 HxWx3")
    focal = np.asarray(pv_focal_length, dtype=float)
    principal = np.asarray(pv_principal_point, dtype=float)
    if (focal.shape != (2,) or principal.shape != (2,) or not np.isfinite(focal).all()
            or not np.isfinite(principal).all() or np.any(focal <= 0)):
        raise HL2FrameRejected("current PV intrinsics invalid")
    extrinsics = _rigid(np.asarray(depth_extrinsics_row).T, "depth rig-to-camera extrinsics")
    depth_pose = _rigid(np.asarray(depth_pose_row).T, "depth rig-to-world pose")
    pv_pose = _rigid(np.asarray(pv_pose_row).T, "PV reference-to-world pose")
    world_from_depth = depth_pose @ np.linalg.inv(extrinsics)
    rays = np.dstack((rays_xy, np.ones(raw.shape)))
    depth = raw / (np.linalg.norm(rays, axis=2) * scale)
    points = rays * depth[..., None]
    valid = np.isfinite(depth) & np.isfinite(rays).all(axis=2) & (depth > .01) & (depth <= limit)
    # pv_fix_calibration changes PV's x-right/y-up/z-back reference into CV.
    cv_from_pv = np.diag([1., -1., -1., 1.])
    pv_cv_from_depth = cv_from_pv @ np.linalg.inv(pv_pose) @ world_from_depth
    pv_points = points @ pv_cv_from_depth[:3, :3].T + pv_cv_from_depth[:3, 3]
    positive = np.isfinite(pv_points).all(axis=2) & (pv_points[..., 2] > .01)
    z = np.where(positive, pv_points[..., 2], 1.)
    u = pv_points[..., 0] * focal[0] / z + principal[0]
    v = pv_points[..., 1] * focal[1] / z + principal[1]
    height, width = color.shape[:2]
    valid &= positive & np.isfinite(u) & np.isfinite(v) & (u >= 0) & (v >= 0) & (u <= width - 1) & (v <= height - 1)
    # Reject depth samples hidden behind another projected LT sample. This
    # cannot resolve occluders seen only by PV; bounded capture skew is also required.
    ix = np.clip(np.nan_to_num(np.rint(u), nan=0, posinf=0, neginf=0), 0, width - 1).astype(np.int32)
    iy = np.clip(np.nan_to_num(np.rint(v), nan=0, posinf=0, neginf=0), 0, height - 1).astype(np.int32)
    nearest = np.full((height, width), np.inf)
    np.minimum.at(nearest, (iy[valid], ix[valid]), pv_points[..., 2][valid])
    valid &= pv_points[..., 2] <= nearest[iy, ix] + .01
    maps_x = np.where(valid, u, -1).astype(np.float32)
    maps_y = np.where(valid, v, -1).astype(np.float32)
    aligned = cv2.remap(color, maps_x, maps_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    aligned[~valid] = 0
    depth[~valid] = 0
    points[~valid] = np.nan
    return aligned, depth, points, world_from_depth, valid


def make_frame(*, sensor_id, context, sequence, depth_timestamp, pv_timestamp,
               device_to_host, now, depth_raw, depth_uv2xy, depth_scale,
               depth_extrinsics_row, depth_pose_row, pv_rgb, pv_pose_row,
               pv_focal_length, pv_principal_point, depth_focal_px,
               max_rgb_depth_skew_s=.035, max_frame_age_s=.5, maximum_depth_m=3.):
    context.validate(now)
    if not isinstance(sensor_id, str) or not sensor_id.strip() or isinstance(sequence, bool) or not isinstance(sequence, (int, np.integer)) or sequence < 0:
        raise HL2FrameRejected("explicit sensor ID and nonnegative frame sequence required")
    max_rgb_depth_skew_s = _finite(max_rgb_depth_skew_s, "maximum RGB-depth skew")
    max_frame_age_s = _finite(max_frame_age_s, "maximum frame age")
    if not 0 < max_rgb_depth_skew_s <= .1 or not 0 < max_frame_age_s <= 1:
        raise HL2FrameRejected("invalid frame timing limits")
    depth_time = _finite(depth_timestamp, "depth timestamp") / 10_000_000.
    pv_time = _finite(pv_timestamp, "PV timestamp") / 10_000_000.
    if min(depth_time, pv_time) < context.bound_device_time_s:
        raise HL2FrameRejected("cached sensor frame predates current world binding")
    skew = pv_time - depth_time
    if abs(skew) > max_rgb_depth_skew_s:
        raise HL2TimingRejected(f"PV/depth capture skew {skew * 1000:+.1f} ms (PV minus depth); "
                                f"limit {max_rgb_depth_skew_s * 1000:g} ms")
    mapped_depth = _finite(device_to_host(depth_time), "mapped depth time")
    mapped_pv = _finite(device_to_host(pv_time), "mapped PV time")
    observed = min(mapped_depth, mapped_pv)
    _check_capture_age(now, observed, max(mapped_depth, mapped_pv), max_frame_age_s)
    focal = _finite(depth_focal_px, "depth focal length")
    if focal <= 0:
        raise HL2FrameRejected("positive depth focal length required")
    pv_rgb = np.asarray(pv_rgb)
    rgb, depth, points, pose, valid = align_rgbd(
        depth_raw, depth_uv2xy, depth_scale, depth_extrinsics_row, depth_pose_row,
        pv_rgb, pv_pose_row, pv_focal_length, pv_principal_point, maximum_depth_m=maximum_depth_m)
    return HL2RGBDFrame(sensor_id, context.device_id, context.world_id, context.revision, int(sequence),
        observed, now, depth_time, pv_time, rgb, depth, points, pose, focal,
        {"driver": "hl2ss_pv_longthrow", "sequence": int(sequence),
         "frame_id": "headset_local_world", "device_id": context.device_id, "local_world_id": context.world_id,
         "sensor_world_revision": context.revision, "sensor_world_bound_time": context.bound_device_time_s,
         "depth_timestamp_hns": int(depth_timestamp), "pv_timestamp_hns": int(pv_timestamp),
         "depth_device_time_s": depth_time, "pv_device_time_s": pv_time,
         "depth_observed_at_s": mapped_depth, "pv_observed_at_s": mapped_pv,
         "rgb_depth_skew_s": abs(depth_time - pv_time), "valid_colored_depth_samples": int(valid.sum()),
         # PV and the aligned depth grid have different resolutions and fields of view.
         "pv_image_pixels": int(pv_rgb.shape[0] * pv_rgb.shape[1]),
         "pv_color_pixels": {c: int(np.count_nonzero(m)) for c, m in color_masks(pv_rgb).items()},
         "depth_grid_pixels": int(valid.size),
         "world_from_depth": pose.tolist(), "pose_convention": "column vectors, right-handed metres, current Unity local world represented as X right Y up Z back",
         "timestamp_semantics": "hl2ss QPC/system-relative 100 ns capture ticks mapped by caller clock fit; oldest paired frame, not receipt time",
         "hardware_validated": False})


def _check_capture_age(now, oldest, newest, max_age):
    if newest > now:
        raise HL2TimingRejected(f"mapped capture is {(newest - now) * 1000:.1f} ms in the future")
    if now - oldest > max_age:
        raise HL2TimingRejected(f"mapped capture age {(now - oldest) * 1000:.1f} ms exceeds "
                                f"{max_age * 1000:g} ms")


def detect_frame(frame, cube_size, output_from_world=None, *, allow_upright_columns=False):
    """Anonymous cube observations; no OTS transform is silently invented.

    Default output is the stable, RH Y-up headset local world. Its frame is not
    the moving depth camera. Upright Z-up stack splitting must remain disabled
    unless the caller explicitly supplies/chooses a Z-up task coordinate frame.
    """
    output = np.eye(4) if output_from_world is None else _rigid(output_from_world, "output-from-world")
    optical_to_gl = np.diag([1., -1., -1.])
    pose = output @ _rigid(frame.world_from_depth, "world-from-depth")
    diagnostics = {}
    detections = detect_colored_cubes(frame.rgb, frame.depth, frame.focal_px, pose[:3, 3],
        pose[:3, :3] @ optical_to_gl, cube_size, optical_points_gl=frame.points_optical @ optical_to_gl,
        allow_upright_columns=allow_upright_columns, diagnostics=diagnostics)
    frame.metadata["detection_diagnostics"] = diagnostics
    return detections


class _BufferedReceiver:
    """Read one SDK socket on one thread; all buffer queries are local.

    hl2ss_mp starts a separate interconnect process even with SourceKind.MT.
    If that process receives the Windows console interrupt, its caller can
    wait forever in get_frame_stamp(), detach(), or join().
    """
    def __init__(self, receiver, buffer_size):
        self._receiver = receiver
        self._packets = deque(maxlen=buffer_size)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._stamp = -1
        self._error = None
        self._close_error = None

    def open(self):
        self._receiver.open()
        thread = threading.Thread(target=self._receive, name=f"hl2ss-{self._receiver.port}", daemon=True)
        try:
            thread.start()
        except Exception:
            self._receiver.close()
            raise
        self._thread = thread

    def _receive(self):
        try:
            while not self._stop.is_set():
                packet = self._receiver.get_next_packet(wait=False)
                if packet is None:
                    self._stop.wait(.005)
                    continue
                with self._lock:
                    self._stamp += 1
                    self._packets.append((self._stamp, packet))
        except Exception as error:
            self._error = str(error) or type(error).__name__
        finally:
            try:
                self._receiver.close()
            except Exception as error:
                self._close_error = error
                self._error = self._error or str(error) or type(error).__name__

    def get_source_status(self):
        return self._error is None

    def get_source_string(self):
        return self._error

    def get_frame_stamp(self):
        with self._lock:
            return self._stamp

    def get_most_recent_frame(self):
        with self._lock:
            return self._packets[-1] if self._packets else (-1, None)

    def get_nearest(self, timestamp):
        # As in hl2ss_mx, equidistant captures resolve to the earlier packet.
        with self._lock:
            return min(self._packets, key=lambda item: abs(int(item[1].timestamp) - int(timestamp)),
                       default=(-1, None))

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=4.)  # sockets also have a three-second timeout
            if self._thread.is_alive():
                raise RuntimeError(f"Port {self._receiver.port} receiver did not stop within four seconds")
            self._thread = None
            if self._close_error is not None:
                raise RuntimeError(f"Port {self._receiver.port} socket close failed: {self._close_error}") from self._close_error


class HL2RGBDReader:
    """Lazy, bounded PV/LT receiver. ``open`` is the only hardware entry point.

    Caller must recheck current telemetry world/revision after ``read`` before
    publishing the frame, and stop/reinitialize on a world-context change.
    Calibration cache is scoped by supplied device ID AND host, not shared
    across multiple headsets. SDK files are imported read-only from sdk_path.
    """
    def __init__(self, host, sdk_path, calibration_path, sensor_id="hl2-rgbd", *,
                 max_rgb_depth_skew_s=.035, max_frame_age_s=.5, maximum_depth_m=3.):
        self.host, self.sdk_path, self.calibration_path = host, Path(sdk_path), Path(calibration_path)
        self.sensor_id = sensor_id
        self.limits = dict(max_rgb_depth_skew_s=max_rgb_depth_skew_s, max_frame_age_s=max_frame_age_s,
                           maximum_depth_m=maximum_depth_m)
        self.sink_depth = self.sink_pv = None
        self.last_sequence = -1
        self._pending_depth = None
        self._checked_pv_stamp = None
        self._superseded_depth = 0
        self.device_id = None
        self.pv_confirmation = None
        self.waiting_for = "first Long Throw depth frame"

    def open(self, device_id):
        if self.sink_depth is not None or self.sink_pv is not None:
            raise RuntimeError("HL2 reader already open")
        if not isinstance(device_id, str) or not device_id.strip():
            raise ValueError("telemetry device_id required before opening HL2 sensors")
        if not (self.sdk_path / "hl2ss_lnm.py").is_file():
            raise FileNotFoundError("sdk_path must be the hl2ss viewer directory")
        path = str(self.sdk_path.resolve())
        if path not in sys.path:
            sys.path.insert(0, path)
        modules = {name: importlib.import_module(name) for name in ("hl2ss", "hl2ss_lnm", "hl2ss_3dcv")}
        self.sdk, self.lnm, self.cv = modules.values()
        for name, module in modules.items():
            if Path(module.__file__).resolve().parent != self.sdk_path.resolve():
                raise RuntimeError(f"{name} was already imported from a different SDK directory")
        self.device_id = device_id
        cache = self.calibration_path / hashlib.sha256((device_id + "@" + self.host).encode()).hexdigest()[:20]
        cache.mkdir(parents=True, exist_ok=True)
        sockopt = self.lnm.create_sockopt(settimeout=3)
        from .hl2_pv_control import start_pv_for_unity
        stage, port = "Long Throw calibration", self.sdk.StreamPort.RM_DEPTH_LONGTHROW
        try:
            self.calibration = self.cv.get_calibration_rm(str(cache), self.host, port, sockopt=sockopt)
            stage, port = "PV subsystem start", self.sdk.StreamPort.PERSONAL_VIDEO
            self.pv_confirmation = start_pv_for_unity(self.lnm, self.sdk, self.host, sockopt)
            stage = "PV receiver open"
            # The server defaults to Buffered. For the live display the native
            # MediaFrameReader should skip a superseded capture under load.
            pv_options = {self.sdk.H26xEncoderProperty.HL2SSAPI_AcquisitionMode: 0}
            self.sink_pv = _BufferedReceiver(self.lnm.rx_pv(self.host, self.sdk.StreamPort.PERSONAL_VIDEO,
                sockopt=sockopt, mode=self.sdk.StreamMode.MODE_1, width=640, height=360, framerate=30,
                options=pv_options, decoded_format="rgb24"),
                buffer_size=90)
            self.sink_pv.open()
            stage, port = "Long Throw receiver open", self.sdk.StreamPort.RM_DEPTH_LONGTHROW
            self.sink_depth = _BufferedReceiver(self.lnm.rx_rm_depth_longthrow(self.host, self.sdk.StreamPort.RM_DEPTH_LONGTHROW,
                sockopt=sockopt, mode=self.sdk.StreamMode.MODE_1), buffer_size=15)
            self.sink_depth.open()
            self.last_sequence = -1
            self._pending_depth = None
            self._checked_pv_stamp = None
            self._superseded_depth = 0
        except Exception as error:
            with suppress(Exception): self.close()
            raise HL2StreamError(stage, self.host, port, error) from error

    def read(self, context: HL2WorldContext, device_to_host: Callable[[float], float], now=None):
        if self.sink_depth is None or self.sink_pv is None:
            raise RuntimeError("HL2 reader is not open")
        if context.device_id != self.device_id:
            raise HL2FrameRejected("telemetry device differs from opened HL2 calibration cache")
        context.validate(time.perf_counter() if now is None else now)
        # The SDK keeps its last buffered image after a receiver thread fails.
        # Detect that failure before consulting the cache, including when its
        # sequence was already consumed, so a dead stream cannot look idle.
        for name, port, sink in (("Long Throw", 3805, self.sink_depth), ("PV", 3810, self.sink_pv)):
            if not sink.get_source_status():
                detail = sink.get_source_string() or "receiver stopped without a diagnostic"
                raise HL2StreamError(f"{name} stream failed", self.host, port, detail)
        # Process each buffered depth capture at most once.
        if self.sink_depth.get_frame_stamp() > self.last_sequence:
            sequence, depth = self.sink_depth.get_most_recent_frame()
            if depth is not None and sequence > self.last_sequence:
                if self._pending_depth is not None:
                    self._superseded_depth += 1
                self.last_sequence = sequence
                self._pending_depth = depth
                self._checked_pv_stamp = None
        depth = self._pending_depth
        if depth is None:
            return None
        try:
            depth_time = _finite(depth.timestamp, "depth timestamp") / 10_000_000.
            if depth_time < context.bound_device_time_s:
                raise HL2FrameRejected("cached sensor frame predates current world binding")
            depth_host = _finite(device_to_host(depth_time), "mapped depth time")
            _check_capture_age(time.perf_counter() if now is None else now, depth_host,
                               depth_host, self.limits["max_frame_age_s"])
        except HL2FrameRejected:
            self._pending_depth = None
            raise
        self.waiting_for = "PV color frame for a received Long Throw frame"
        latest_pv_stamp = self.sink_pv.get_frame_stamp()
        if latest_pv_stamp < 0 or latest_pv_stamp == self._checked_pv_stamp:
            return None
        self._checked_pv_stamp = latest_pv_stamp
        pv_sequence, pv = self.sink_pv.get_nearest(depth.timestamp)
        if pv is None:
            return None
        skew_s = (int(pv.timestamp) - int(depth.timestamp)) / 10_000_000.
        if pv_sequence >= latest_pv_stamp and skew_s < -self.limits["max_rgb_depth_skew_s"]:
            # The nearest available PV is the old end of an as-yet incomplete
            # pair. A newer PV can still match; retain only the latest LT.
            return None
        self._pending_depth = None
        self.waiting_for = "next Long Throw depth frame"
        calibration = self.calibration
        frame = make_frame(sensor_id=self.sensor_id, context=context, sequence=self.last_sequence,
            depth_timestamp=depth.timestamp, pv_timestamp=pv.timestamp, device_to_host=device_to_host,
            now=time.perf_counter() if now is None else now,
            depth_raw=depth.payload.depth, depth_uv2xy=calibration.uv2xy, depth_scale=float(np.asarray(calibration.scale).reshape(-1)[0]),
            depth_extrinsics_row=calibration.extrinsics, depth_pose_row=depth.pose,
            pv_rgb=pv.payload.image, pv_pose_row=pv.pose, pv_focal_length=pv.payload.focal_length,
            pv_principal_point=pv.payload.principal_point,
            depth_focal_px=min(calibration.intrinsics[0, 0], calibration.intrinsics[1, 1]), **self.limits)
        frame.metadata["lt_superseded_while_waiting_for_pv"] = self._superseded_depth
        frame.metadata["pv_requested_acquisition_mode"] = "realtime"
        self._superseded_depth = 0
        return frame

    def close(self):
        failures = []
        self._pending_depth = None
        for name in ("sink_depth", "sink_pv"):
            sink = getattr(self, name)
            setattr(self, name, None)
            if sink is not None:
                try: sink.close()
                except Exception as exc: failures.append(str(exc))
        # Do not stop the global PV subsystem: another authorised receiver may
        # still use it. Closing our stream sockets relinquishes this reader.
        if failures:
            raise RuntimeError("HL2 receiver close failed: " + "; ".join(failures))
