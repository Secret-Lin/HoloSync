"""Projection and independent geometry checks for v3 visual stimuli."""
from __future__ import annotations

import hashlib
import json

import numpy as np


VIEW = {
    "frame": "rizon_base_m",
    "eye": [1.30, -.10, .64],
    "look": [.50, -.14, .28],
    "up": [0., 0., 1.],
    "fovy": 68.,
    "aspect": 16 / 9,
    "bench_center": [.42, -.05, -.012],
    "bench_size": [1., .90],
    "surface_center": [.655, -.05, 0.],
    "surface_size": [.53, .90],
}
PROFILES = {"early": (0., .5), "middle": (.25, .75),
            "late": (.5, 1.), "broad": (0., 1.)}
RADIUS_M = .022
# Offline sensitivity screen, not a tolerance for physical registration.
MODEL_MARGIN_M = .010


def _unit(vector):
    return vector / np.linalg.norm(vector, axis=-1, keepdims=True)


def project(points):
    """Return x-right, y-up coordinates in units of focal length, and depth."""
    direction = _unit(np.subtract(VIEW["look"], VIEW["eye"]))
    right = _unit(np.cross(direction, VIEW["up"]))
    rotation = np.stack((right, np.cross(right, direction), direction), axis=1)
    xyz = (np.asarray(points) - VIEW["eye"]) @ rotation
    if np.any(xyz[..., 2] <= 0):
        raise ValueError("Stimulus behind reference observer")
    return xyz[..., :2] / xyz[..., 2:], xyz[..., 2]


def _within_frame(points, radius):
    uv, depth = project(points)
    bounds = np.tan(np.deg2rad(VIEW["fovy"] / 2)) * np.array([VIEW["aspect"], 1.])
    return np.all(np.abs(uv) + 1.3 * radius / depth[..., None] < bounds * .965, axis=-1)


def _independent_gaps(film, pair, subdivisions=1):
    """Second calculation using only displayed distal nodes, no MuJoCo poses.

    Each open finger's six coaxial boxes form a rectangular prism. Anchor a
    97 x 28 x 24 mm prism at each tip using the two opposite fingertip axes.
    Check both the 17 sampled poses and their linear interpolation.
    """
    tips = np.asarray(film)[:, 10:]
    if subdivisions > 1:
        t = np.arange(subdivisions)[:, None, None] / subdivisions
        between = tips[:-1, None] + t * np.diff(tips, axis=0)[:, None]
        tips = np.concatenate((between.reshape(-1, 4, 3), tips[-1:]))
    x = _unit(tips[:, 0] - tips[:, 2])
    z = _unit(np.cross(x, tips[:, 1] - tips[:, 3]))
    y = np.cross(z, x)
    rotation = np.stack((x, y, z), axis=-1)
    centres = tips - z[:, None] * .0485
    half = np.array([[.014, .012, .0485], [.012, .014, .0485]] * 2)
    local = np.einsum("tnpi,tij->tnpj", pair - centres[:, :, None], rotation)
    ext = np.abs(local) - half[:, None]
    dist = np.linalg.norm(np.maximum(ext, 0.), axis=-1) + np.minimum(ext.max(axis=-1), 0.)
    return dist.min(axis=(0, 1)) - RADIUS_M


def _answer(gaps):
    """Exclude ambiguous near-boundary or double-intersection problems."""
    g = np.asarray(gaps)
    if g.shape != (2,) or not np.all(np.isfinite(g)) or np.min(np.abs(g)) < MODEL_MARGIN_M:
        return None
    if np.all(g > 0):
        return "N"
    if np.all(g < 0):
        return None
    return "LR"[int(g.argmin())]


def _digest(thing):
    return hashlib.sha256(json.dumps(thing, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()
