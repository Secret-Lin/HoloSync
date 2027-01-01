"""Optional CPU texture projection. Build with tools/build_fast_projection.ps1.

No device or driver access. Calls release the GIL and reuse only per-thread
scratch arrays. Output arrays are always owned by the caller.
"""
import ctypes as ct
from hashlib import sha256
from pathlib import Path
from threading import local

import numpy as np


def _load():
    directory = Path(__file__).with_name("fast_projection_native")
    try:
        digest = sha256((directory / "project.cpp").read_bytes()).hexdigest()[:16]
        library = ct.CDLL(str(directory / "build" / f"projection_{digest}.dll"))
        project = library.project_rgb_v1
    except (OSError, AttributeError):
        return None
    project.argtypes = ([ct.c_void_p] * 4 + [ct.c_double] * 2
                        + [ct.c_int] * 3 + [ct.c_void_p] * 5)
    project.restype = None
    return project


_project = _load()
_local = local()


def available():
    return _project is not None


def try_projected_rgb(rgb, uv, points, rotation, translation, occlusion_tolerance_m=.003):
    """Return (mapped RGB, valid depth mask), or None to use the generic path."""
    if _project is None:
        return None
    rgb, uv, points, rotation, translation = map(np.asarray, (rgb, uv, points, rotation, translation))
    if not (rgb.ndim == 3 and rgb.shape[2] == 3 and rgb.dtype == np.uint8
            and points.ndim == 3 and points.shape[2] == 3 and uv.shape == (*points.shape[:2], 2)
            and points.dtype == uv.dtype == np.float32
            and rotation.shape == (3, 3) and translation.shape == (3,)
            and rotation.dtype == translation.dtype == np.float64
            and all(a.flags.c_contiguous and a.flags.aligned for a in (rgb, uv, points))
            and np.isscalar(occlusion_tolerance_m)):
        return None
    h, w = rgb.shape[:2]
    dh, dw = points.shape[:2]
    if min(h,w,dh,dw) <= 0 or max(h,w,dh,dw) >= 32767:
        return None
    # RealSense extrinsics use column-major storage.
    row = np.require(rotation[2], requirements=["C", "A"])
    size = (h * w, dh * dw)
    if getattr(_local, "size", None) != size:
        _local.buffers = (np.empty(size[0]), np.empty(size[1]), np.empty(size[1], np.int32))
        _local.size = size
    nearest, z, pixel = _local.buffers
    mapped = np.empty((dh, dw, 3), np.uint8)
    good = np.empty((dh, dw), np.bool_)
    _project(rgb.ctypes.data, uv.ctypes.data, points.ctypes.data, row.ctypes.data,
             translation[2], occlusion_tolerance_m, w, h, size[1],
             nearest.ctypes.data, z.ctypes.data, pixel.ctypes.data, mapped.ctypes.data, good.ctypes.data)
    return mapped, good
