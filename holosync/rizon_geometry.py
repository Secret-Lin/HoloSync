"""Compare Motive model definitions in their original rigid-body frame."""

import math


# Definition coordinates, not per-frame optical measurements. Allow decimal
# serialization noise without treating a change in pivot as a rigid alignment.
MAX_ERROR_MM = 0.05


def _xyz(value):
    if (not isinstance(value, (list, tuple)) or len(value) != 3
            or any(type(x) not in (int, float) for x in value)):
        raise ValueError("Expected three numeric local coordinates in metres")
    try:
        point = tuple(float(x) for x in value)
    except OverflowError as exc:
        raise ValueError("Invalid model coordinate") from exc
    if not all(map(math.isfinite, point)):
        raise ValueError("Non-finite model coordinate")
    return point


def _geometry(model):
    if not isinstance(model, dict) or type(model.get("parent")) is not int or model["parent"] < 0:
        raise ValueError("Invalid Motive model parent")
    points = model.get("points")
    if not isinstance(points, (list, tuple)) or len(points) < 3:
        raise ValueError("Expected at least three local Motive markers")
    return model["parent"], _xyz(model.get("origin")), [_xyz(p) for p in points]


def compare_geometry(reference, measured):
    """Require a unique point in each local tolerance ball, in both directions.

    Coordinates are in metres. The origin is checked separately from marker
    statistics. No rotation, translation, scale or pivot correction is fitted.
    """
    parent, origin, points = _geometry(reference)
    new_parent, new_origin, actual = _geometry(measured)
    if parent != new_parent:
        raise ValueError(f"Motive model parent changed: {parent} -> {new_parent}")
    if len(points) != len(actual):
        raise ValueError(f"Motive marker count changed: {len(points)} -> {len(actual)}")

    # A tiny arithmetic allowance handles subtraction at the inclusive boundary.
    gate = MAX_ERROR_MM + 1e-12
    origin_mm = math.dist(origin, new_origin) * 1000
    if origin_mm > gate:
        raise ValueError(f"Motive origin error {origin_mm:.9g} mm exceeds {MAX_ERROR_MM} mm")

    used = set()
    errors = []
    for i, point in enumerate(points):
        distances = [math.dist(point, q) * 1000 for q in actual]
        hits = [j for j, distance in enumerate(distances) if distance <= gate]
        if not hits:
            raise ValueError(f"Motive marker {i + 1} nearest error {min(distances):.9g} mm "
                             f"exceeds {MAX_ERROR_MM} mm")
        if len(hits) != 1 or hits[0] in used:
            raise ValueError(f"Ambiguous Motive marker match within {MAX_ERROR_MM} mm")
        used.add(hits[0])
        errors.append(distances[hits[0]])
    return dict(marker_count=len(points), max_mm=max(errors),
                rms_mm=math.sqrt(math.fsum(d*d for d in errors) / len(points)),
                origin_mm=origin_mm, limit_mm=MAX_ERROR_MM)
