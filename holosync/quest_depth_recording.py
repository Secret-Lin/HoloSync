"""Lossless, indexed recordings of the Quest RGB and measured-depth preview."""
from dataclasses import dataclass
import json
import math
import struct
from numbers import Integral, Real
from pathlib import Path
from threading import Lock
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile
import zlib

import numpy as np

from .quest_rgbd import QuestDepthProjection
from tools.preview_quest_camera import MAX_MESSAGE, QCAM, parse_frame


_FORMAT = "holosync_quest_depth_projection_v1"
_MAX_PIXELS = 16_777_216  # QCAM's maximum accepted RGB pixel count.
_MAX_METADATA = 16 * 1024
_FRAME_ERRORS = (BadZipFile, KeyError, TypeError, ValueError, OverflowError, RuntimeError, zlib.error)


def _check_source(payload, sequence):
    if not isinstance(payload, bytes) or len(payload) > MAX_MESSAGE - 4:
        raise ValueError("Invalid source QCAM size")
    packet = parse_frame(payload)
    if (packet.number != sequence or packet.depth_size is None or max(packet.depth_size) > 2048
            or struct.unpack_from(">i", payload, QCAM.size + len(packet.jpeg) + 24)[0] != 3):
        raise ValueError("Expected the same measured QCAM/DPT2 frame as the projection")


@dataclass(frozen=True, eq=False)
class RecordedQuestFrame:
    projection: QuestDepthProjection
    sequence: int
    observed_at: float
    counts: tuple[int, int, int]
    skew_ms: float
    rgb_device_s: float | None = None
    depth_device_s: float | None = None
    rgb_camera_world_pose: tuple[float, ...] | None = None


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"Invalid {name}")
    return int(value)


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"Invalid {name}")
    return float(value)


def _cube_size(value):
    size = _number(value, "cube size")
    if size <= 0:
        raise ValueError("Cube size must be positive")
    return size


def _frame_info(sequence, observed_at, counts, skew_ms, width, height, samples,
                rgb_device_s=None, depth_device_s=None, rgb_camera_world_pose=None):
    if not isinstance(counts, (list, tuple)) or len(counts) != 3:
        raise ValueError("Expected red, green and blue counts")
    width, height = _integer(width, "width", 1), _integer(height, "height", 1)
    samples = _integer(samples, "sample count")
    skew_ms = _number(skew_ms, "RGB-depth time gap")
    if width * height > _MAX_PIXELS or samples > width * height or skew_ms < 0:
        raise ValueError("Invalid dimensions, depth sample count or RGB-depth time gap")
    if (rgb_device_s is None) != (depth_device_s is None):
        raise ValueError("Both RGB and depth device capture times are required together")
    if rgb_device_s is not None:
        rgb_device_s = _number(rgb_device_s, "RGB device capture time")
        depth_device_s = _number(depth_device_s, "depth device capture time")
    info = dict(sequence=_integer(sequence, "sequence"), observed_at=_number(observed_at, "capture time"),
                counts=tuple(_integer(n, "cube count") for n in counts), skew_ms=skew_ms,
                width=width, height=height, samples=samples,
                rgb_device_s=rgb_device_s, depth_device_s=depth_device_s)
    if rgb_camera_world_pose is not None:
        if (not isinstance(rgb_camera_world_pose, (tuple, list, np.ndarray))
                or np.shape(rgb_camera_world_pose) != (7,)):
            raise ValueError("Expected RGB camera world pose [x, y, z, qx, qy, qz, qw]")
        pose = tuple(_number(v, "RGB camera world pose") for v in rgb_camera_world_pose)
        if abs(math.hypot(*pose[3:]) - 1.) > .005:
            raise ValueError("Expected a unit quaternion in the RGB camera world pose")
        info["rgb_camera_world_pose"] = pose
    return info


def _json_object(raw):
    if len(raw) > _MAX_METADATA:
        raise ValueError("Recording metadata exceeds its size limit")
    result = json.loads(raw)
    if not isinstance(result, dict):
        raise ValueError("Invalid recording metadata")
    return result


class QuestDepthWriter:
    """Write one accepted projection at a time to an exclusively created directory."""

    def __init__(self, folder, cube_size_m):
        self.folder = Path(folder)
        self.cube_size_m = _cube_size(cube_size_m)
        self.folder.mkdir(parents=True, exist_ok=False)
        self.count = 0
        self._commit_lock = Lock()
        manifest = {"format": _FORMAT, "cube_size_m": self.cube_size_m,
                    "observation_method": "quest_rgbd", "depth": "nearest RGB optical-axis Z in metres",
                    "observed_at": "seconds, PC monotonic clock", "count_order": ["red", "green", "blue"]}
        (self.folder / "recording.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    def write(self, projection, sequence, observed_at, *, counts, skew_ms,
              rgb_device_s=None, depth_device_s=None, source_packet=None, rgb_camera_world_pose=None):
        rgb, depth = projection.rgb, projection.depth_z_rgb
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("Expected uint8 RGB pixels")
        height, width = rgb.shape[:2]
        if depth.dtype != np.float32 or depth.shape != (height, width) or width * height > _MAX_PIXELS:
            raise ValueError("Expected matching float32 measured-depth pixels")
        flat = depth.ravel()
        indices = np.flatnonzero(np.isfinite(flat) & (flat > 0))
        info = _frame_info(sequence, observed_at, counts, skew_ms, width, height, indices.size,
                           rgb_device_s, depth_device_s, rgb_camera_world_pose)
        if source_packet is not None:
            _check_source(source_packet, sequence)
        with self._commit_lock:
            destination = self.folder / f"frame-{self.count:08d}.zip"
            if destination.exists():
                raise FileExistsError(destination)
            partial = destination.with_suffix(".partial")
            try:
                with ZipFile(partial, "x", compression=ZIP_DEFLATED, compresslevel=1) as archive:
                    archive.writestr("frame.json", json.dumps(info))
                    archive.writestr("rgb.u8", np.ascontiguousarray(rgb).data.cast("B"))
                    archive.writestr("pixels.u32", indices.astype("<u4", copy=False).tobytes())
                    archive.writestr("z.f32", flat[indices].astype("<f4", copy=False).tobytes())
                    if source_packet is not None:
                        archive.writestr("source.qcam", source_packet)
                partial.rename(destination)
            except FileExistsError:
                raise
            except Exception:
                partial.unlink(missing_ok=True)
                raise
            self.count += 1


class QuestDepthReader:
    """Snapshot the committed frames in a complete or interrupted recording."""

    def __init__(self, folder):
        self.folder = Path(folder)
        with (self.folder / "recording.json").open("rb") as stream:
            manifest = _json_object(stream.read(_MAX_METADATA + 1))
        if manifest.get("format") != _FORMAT or manifest.get("observation_method") != "quest_rgbd":
            raise ValueError("Expected a HoloSync measured Quest depth recording")
        self.cube_size_m = _cube_size(manifest.get("cube_size_m"))
        self._files = sorted(self.folder.glob("frame-" + "[0-9]" * 8 + ".zip"))

    def __len__(self):
        return len(self._files)

    @staticmethod
    def _info(archive):
        info = archive.getinfo("frame.json")
        if info.file_size > _MAX_METADATA:
            raise ValueError("Frame metadata exceeds its size limit")
        return _frame_info(**_json_object(archive.read(info)))

    def time_at(self, index):
        path = self._files[index]
        try:
            with ZipFile(path) as archive:
                return self._info(archive)["observed_at"]
        except _FRAME_ERRORS as error:
            raise ValueError(f"Invalid Quest frame {path.name}: {error}") from error

    def read_source(self, index):
        """Return the original measured QCAM packet only for source-enabled recordings."""
        path = self._files[index]
        try:
            with ZipFile(path) as archive:
                if "source.qcam" not in archive.namelist():
                    return None
                entry = archive.getinfo("source.qcam")
                if entry.file_size > MAX_MESSAGE - 4:
                    raise ValueError("Oversized source QCAM")
                payload = archive.read(entry)
                _check_source(payload, self._info(archive)["sequence"])
                return payload
        except _FRAME_ERRORS as error:
            raise ValueError(f"Invalid Quest frame {path.name}: {error}") from error

    @staticmethod
    def _array(archive, name, dtype, count):
        entry = archive.getinfo(name)
        if entry.file_size != count * np.dtype(dtype).itemsize:
            raise ValueError(f"Unexpected size for {name}")
        return np.frombuffer(archive.read(entry), dtype=dtype, count=count)

    def read(self, index):
        path = self._files[index]
        try:
            with ZipFile(path) as archive:
                meta = self._info(archive)
                h, w, n = meta["height"], meta["width"], meta["samples"]
                rgb = self._array(archive, "rgb.u8", np.uint8, h * w * 3).reshape(h, w, 3)
                indices = self._array(archive, "pixels.u32", "<u4", n)
                values = self._array(archive, "z.f32", "<f4", n)
                if n and (indices[-1] >= h * w or np.any(indices[1:] <= indices[:-1])
                          or not np.isfinite(values).all() or np.any(values <= 0)):
                    raise ValueError("Invalid sparse depth samples")
                depth = np.full(h * w, np.inf, np.float32)
                depth[indices] = values
                projection = QuestDepthProjection(rgb, depth.reshape(h, w))
                return RecordedQuestFrame(projection, meta["sequence"], meta["observed_at"],
                                          meta["counts"], meta["skew_ms"],
                                          meta["rgb_device_s"], meta["depth_device_s"],
                                          meta.get("rgb_camera_world_pose"))
        except _FRAME_ERRORS as error:
            raise ValueError(f"Invalid Quest frame {path.name}: {error}") from error
