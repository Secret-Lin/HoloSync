"""Camera-local projection of the current Z16 frame, with no wait on the RGB path."""

from concurrent.futures import ThreadPoolExecutor
import time

import numpy as np


def _pinhole(k):
    width, height = k["width"], k["height"]
    params = k["fx"], k["fy"], k["ppx"], k["ppy"]
    if (any(k["coeffs"]) or not np.isfinite(params).all() or min(params[:2]) <= 0
            or min(width, height) <= 0):
        raise ValueError("Parallel depth requires rectified pinhole images")
    return width, height, *params


class DepthProjector:
    """One calibrated imager pair per worker. Directions are cached, depths never are."""

    def __init__(self):
        self._key = None

    def _prepare(self, d, c, rotation, translation, units):
        r, t = np.asarray(rotation), np.asarray(translation)
        if (r.shape != (3, 3) or not np.allclose(r.T @ r, np.eye(3), atol=1e-5)
                or np.linalg.det(r) < 0 or t.shape != (3,) or not np.isfinite(t).all()
                or not np.isfinite(units) or units <= 0):
            raise ValueError("Invalid depth-to-color calibration or units")
        dw, dh, dfx, dfy, dcx, dcy = d
        _, _, fx, fy, cx, cy = c
        x = (np.arange(dw) - dcx) / dfx
        y = (np.arange(dh)[:, None] - dcy) / dfy
        # Optical X,Y,Z are linear functions of the raw sample. Fold the
        # native RGB pinhole and half-pixel rounding into the first two rows.
        # This avoids a point cloud, texture map, or resampling of the RGB.
        matrix = np.array([[fx, 0, cx+.5], [0, fy, cy+.5], [0, 0, 1.]])
        slopes = tuple(((a*x + b*y + c0)*units).astype(np.float32)
                       for a, b, c0 in matrix @ r)
        self._slopes, self._bias = slopes, (matrix @ t).astype(np.float32)

    def project(self, z16, metadata):
        """Sparse RGB-grid optical Z in metres. Missing pixels are NaN."""
        d = _pinhole(metadata["sdk_depth_intrinsics"])
        c = _pinhole(metadata["sdk_color_intrinsics"])
        if z16.dtype != np.uint16 or z16.shape != (d[1], d[0]):
            raise ValueError("Expected Z16 matching the depth profile")
        key = (d, c, tuple(map(tuple, metadata["depth_to_color_rotation"])),
               tuple(metadata["depth_to_color_translation_m"]), metadata["depth_units_m"])
        if key != self._key:
            self._prepare(*key)
            self._key = key
        u, v, z = (a*z16 + b for a, b in zip(self._slopes, self._bias))
        with np.errstate(divide="ignore", invalid="ignore"):
            u /= z
            v /= z
        width, height = c[:2]
        valid = ((z16 > 0) & (z16 < 65535) & (z > 0) & np.isfinite(z)
                 & (u >= 0) & (u < width) & (v >= 0) & (v < height))
        pixels = v[valid].astype(np.int32)*width + u[valid].astype(np.int32)
        # Exactly one pixel per sample. Resolve occlusion at collisions without
        # duplicating depth evidence by interpolating or filling holes.
        result = np.full((height, width), np.nan, dtype=np.float32)
        np.fmin.at(result.ravel(), pixels, z[valid])
        return result


class ParallelDepth:
    """One outstanding job. A late result is unusable even on the next RGB frame."""

    def __init__(self):
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="project-z16")
        self._projector = DepthProjector()
        self._pending = self._owner = None

    def _project(self, raw, metadata):
        start = time.perf_counter()
        result = self._projector.project(raw, metadata)
        return result, (time.perf_counter()-start)*1000.

    def submit(self, frame, raw):
        self._owner = None
        meta = frame.metadata
        if raw is None:
            meta.setdefault("parallel_depth_status", "missing")
            return
        if self._pending is not None and not self._pending.done():
            meta["parallel_depth_status"] = "busy"
            return
        # The worker owns the raw buffer outright. Keep no RGB array in the
        # thread and never let an old job mutate a frame after IPC.
        self._pending = self._pool.submit(self._project, raw, meta.copy())
        self._owner = meta

    def take(self, frame):
        meta = frame.metadata
        if self._owner is not meta:
            return None
        self._owner = None
        if not self._pending.done():
            meta["parallel_depth_status"] = "late"
            return None
        pending, self._pending = self._pending, None
        try:
            z, elapsed = pending.result()
        except Exception as exc:
            meta.update(parallel_depth_status="projection_error", parallel_depth_error=str(exc)[:160])
            return None
        meta.update(parallel_depth_status="ready", parallel_depth_projection_ms=elapsed)
        return z

    def close(self):
        self._pool.shutdown(wait=True, cancel_futures=True)
