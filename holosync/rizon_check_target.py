"""Independent cube center from three support contacts and one top center."""
import csv
import math
from numbers import Real
from pathlib import Path

import numpy as np


MIN_ALTITUDE_MM = 50.
HEIGHT_TOLERANCE_MM = 2.


def read_target(path, side_mm, *, top_sample=None):
    """Read three table contacts and one selected Motive top contact, in OTS mm.

    The shortest altitude is the minimum distance from a support point to
    the line through the other two. This also bounds every pair separation.
    """
    if (isinstance(side_mm, bool) or not isinstance(side_mm, Real)
            or not math.isfinite(side_mm) or side_mm <= 0):
        raise ValueError("Expected a positive finite cube edge in mm")
    side_mm = float(side_mm)
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, skipinitialspace=True)
        header = next(reader, None)
        if header != ["info", "Sample #", "X (in mm)", "Y (in mm)", "Z (in mm)", "RMSE (in mm)"]:
            raise ValueError("Expected Motive Measurement Probe CSV in mm")
        rows = [row for row in reader if row]
    if top_sample is None:
        if len(rows) != 4:
            raise ValueError("Expected 3 support points and 1 top center. For extra top readings specify --top-sample N.")
        top_sample = 4
    if type(top_sample) is not int or not 4 <= top_sample <= len(rows):
        raise ValueError("Choose an existing top sample (4 or later). Samples 1-3 define the table.")
    points, rmse = [], []
    for n, row in enumerate(rows, 1):
        if len(row) != 6 or row[:2] != ["measurement", str(n)]:
            raise ValueError(f"Expected Motive measurement number {n}")
        x, y, z, error = map(float, row[2:])
        if not all(map(math.isfinite, (x, y, z, error))) or error < 0:
            raise ValueError(f"Invalid position or RMSE for measurement {n}")
        points.append([x, y, z])
        rmse.append(error)

    selected = [0, 1, 2, top_sample-1]
    a, b, c, top = np.array(points)[selected]
    normal = np.cross(b-a, c-a)
    double_area = float(np.linalg.norm(normal))
    longest = max(math.dist(a, b), math.dist(a, c), math.dist(b, c))
    altitude = double_area/longest if longest else 0.
    if not math.isfinite(altitude) or altitude < MIN_ALTITUDE_MM:
        raise ValueError(f"Spread support points apart: shortest triangle altitude "
                         f"{altitude:.2f} mm, minimum {MIN_ALTITUDE_MM:g} mm")
    normal /= double_area
    signed = float(np.dot(top-a, normal))
    if signed < 0:
        normal = -normal
    height = abs(signed)
    if not math.isfinite(height) or height == 0 or abs(height-side_mm) > HEIGHT_TOLERANCE_MM:
        raise ValueError(f"Measured top height {height:.3f} mm disagrees with "
                         f"{side_mm:g} mm cube (tolerance {HEIGHT_TOLERANCE_MM:g} mm)")
    return dict(center_ots_mm=(top-normal*side_mm/2).tolist(), normal_ots=normal.tolist(),
                height_mm=height, height_error_mm=height-side_mm, side_mm=side_mm,
                points_ots_mm=[points[i] for i in selected], probe_rmse_mm=[rmse[i] for i in selected],
                sample_numbers=[i+1 for i in selected], export_row_count=len(rows), min_altitude_mm=altitude)
