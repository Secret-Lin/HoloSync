"""Probe two corresponding jaw features in the EE frame, independent of arm posture."""
from collections import deque
import math
import time

import numpy as np

from .rizon_probe_capture import (EE_CHANGE_DEG, EE_CHANGE_MM, IDENTITY, MAX_AGE_S,
                                  MAX_GAP_S, WINDOW_S, _pair, _window_point, check_pair, pair_binding)
from .rizon_sampling import _angle
from .rizon_model import check_model
from .spatial import RigidTransform
from .station_init import read_json
from .workcell_registration import measurement_digest


CLOCK = "host_receive_perf_s"
REF_KEYS = ("robot_serial", "tool_id", "ots_reference_id", "marker_name", "rigid_body_id",
            "model_hash", "handeye_source_sha256", "capture_id")


def check_opening(opening_mm):
    if not math.isfinite(opening_mm) or not 20. <= opening_mm <= 200.:
        raise ValueError("Measure the open inner-face separation in mm (20 to 200)")


def _binding(row, ref):
    if (any(row.get(k) is None for k in IDENTITY)
            or row["rigid_body_id"] == row["probe_id"]):
        raise ValueError("Expected the registered EE and a separate identified probe")
    check_model(ref, row)
    return pair_binding(row)


def _contact(samples, binding):
    """Rebuild tip and EE statistics from original same-frame measurements."""
    paired = []
    for row in samples:
        check_pair(binding, row)
        if not row.get("pose") or not row.get("probe_pose") or not math.isfinite(row[CLOCK]):
            raise ValueError("Missing or mismatched EE/probe observations")
        if paired:
            last = paired[-1]
            if (row["frame"] <= last["frame"] or row["tracking_epoch"] != last["tracking_epoch"]
                    or not 0 <= row[CLOCK]-last[CLOCK] <= MAX_GAP_S):
                raise ValueError("Discontinuous probe contact")
        paired.append(_pair(row, (0., 0., 0.)))
    # No reference corners: only the existing stationary EE / tip quality
    # tests are used. A jaw is not an edge of the cube calibration target.
    point = _window_point(paired, [], None, CLOCK)
    return {k: point[k] for k in ("tip_marker_m", "mean_ots_from_marker", "tip_stats",
                                  "ee_stats", "count", "duration_s")}


def _geometry(raw, ref):
    check_opening(raw["opening_mm"])
    if (raw["probe_tip_at_pivot"] is not True or len(raw["windows"]) != 2
            or raw["reference"] != {k: ref[k] for k in REF_KEYS}
            or raw["reference_sha256"] != measurement_digest(ref)):
        raise ValueError("Different tool, EE, grasp reference or unconfirmed probe pivot")
    mount = RigidTransform(**raw["flange_from_marker"])
    if math.dist(mount.point(ref["position_in_marker"]), ref["position_in_flange"]) > 1.e-8:
        raise ValueError("Inconsistent flange and grasp-center registration")
    first, second = raw["windows"]
    if not first or not second or second[0]["frame"] <= first[-1]["frame"] or second[0][CLOCK] <= first[-1][CLOCK]:
        raise ValueError("Need two distinct, ordered probe windows")
    binding = _binding(first[0], ref)
    points = [_contact(w, binding) for w in raw["windows"]]
    a, b = [p["mean_ots_from_marker"] for p in points]
    motion = math.dist(a["position"], b["position"]) * 1000.
    turn = _angle(a["rotation"], b["rotation"])
    if motion > EE_CHANGE_MM or turn > EE_CHANGE_DEG:
        raise ValueError(f"EE moved between contacts ({motion:.2f} mm, {turn:.2f} deg). Retake both.")
    p1, p2 = np.array([mount.point(p["tip_marker_m"]) for p in points]) * 1000.
    delta = p2 - p1
    width = math.hypot(*delta[:2])
    tilt = math.degrees(math.atan2(abs(delta[2]), width))
    if abs(delta[2]) > 2. or tilt > 3.:
        raise ValueError(f"Use matching local depths on both jaws: flange Z difference "
                         f"{delta[2]:+.2f} mm, tilt {tilt:.2f} deg")
    if abs(width - raw["opening_mm"]) > 2.:
        raise ValueError(f"Projected separation {width:.2f} mm differs from measured opening "
                         f"{raw['opening_mm']:.2f} mm by over 2 mm")
    axis = np.array([delta[0], delta[1], 0.]) / width
    offset = float(((p1 + p2) / 2. - 1000. * np.asarray(ref["position_in_flange"])) @ axis)
    if abs(offset) > 10.:
        raise ValueError(f"Jaw midpoint is {offset:+.2f} mm off the grasp center along the closing axis")
    return dict(closing_axis_flange=axis.tolist(), projected_opening_mm=width,
                flange_z_delta_mm=float(delta[2]), off_plane_deg=tilt, midpoint_offset_mm=offset,
                ee_change_mm=motion, ee_change_deg=turn, binding=binding, contacts=points)


def solve_jaws(ref, fit, opening_mm, windows, *, probe_tip_at_pivot):
    """Derive an unoriented closing line. No TCP translation or roll/pitch is taught."""
    if fit["source_sha256"] != ref["handeye_source_sha256"]:
        raise ValueError("Wrong hand-eye source for this gripper")
    raw = dict(reference={k: ref[k] for k in REF_KEYS}, reference_sha256=measurement_digest(ref),
               flange_from_marker=fit["flange_from_marker"], opening_mm=opening_mm,
               probe_tip_at_pivot=probe_tip_at_pivot, windows=windows)
    result = _geometry(raw, ref)
    return dict(kind="rizon_jaw_axis", schema_version=1, raw=raw,
                measurement_sha256=measurement_digest(raw), **result)


def load_jaws(path, ref):
    """Validate the file and recompute the unit flange XY closing axis from both contacts."""
    data = read_json(path)
    try:
        if (data.get("kind") != "rizon_jaw_axis" or data.get("schema_version") != 1
                or data["measurement_sha256"] != measurement_digest(data["raw"])):
            raise ValueError("Invalid jaw measurement or digest")
        result = _geometry(data["raw"], ref)
        axis = np.array(data["closing_axis_flange"], dtype=float)
        if (axis.shape != (3,) or not np.isfinite(axis).all()
                or not np.allclose(axis, result["closing_axis_flange"], rtol=0., atol=1.e-8)):
            raise ValueError("Stored jaw axis disagrees with the measured contacts")
        return np.asarray(result["closing_axis_flange"])
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        raise ValueError("Malformed jaw measurements") from exc


def capture_jaws(source, initial, ref, fit, opening_mm, key, emit, *, probe_tip_at_pivot):
    """Collect two nonoverlapping windows. Return a validated record or None on cancel."""
    check_opening(opening_mm)
    if probe_tip_at_pivot is not True:
        raise ValueError("Probe tip must be calibrated at the Motive rigid-body pivot")
    binding = _binding(initial, ref)
    emit("Motive only. Secure and isolate the arm and open jaws. Keep both fixed.")
    emit("Touch corresponding accessible points on the two inside faces at matching depth and lateral position.")
    emit("Hold P1 still for 1 s, tap Space. Repeat for P2. U undoes a point, Enter saves, Esc or Ctrl+C cancels.")
    saved, window = [], deque(maxlen=1024)
    previous = None
    while True:
        char = key()
        if char in ("\x1b", "\x03"):
            return None
        row = source.latest()
        if row is not None:
            check_pair(binding, row)
            check_model(ref, row)
        if not (row and row.get("pose") and row.get("probe_pose")
                and 0 <= time.perf_counter() - row[CLOCK] <= MAX_AGE_S):
            window.clear()
        elif previous is None or row["frame"] != previous["frame"]:
            if previous:
                gap = row[CLOCK] - previous[CLOCK]
                if gap < 0 or row["frame"] < previous["frame"]:
                    raise ValueError("Motive frame counter or clock restarted. Retake both points.")
                if gap > MAX_GAP_S or row["tracking_epoch"] != previous["tracking_epoch"]:
                    window.clear()
            window.append(row)
            previous = row
            while len(window) > 1 and row[CLOCK] - window[1][CLOCK] >= WINDOW_S:
                window.popleft()
        if char in ("u", "U") and saved:
            saved.pop()
            window.clear()
            emit(f"Retake P{len(saved)+1}.")
        elif char == " " and len(saved) < 2:
            try:
                point = _contact(window, binding)
                if saved:
                    candidate = solve_jaws(ref, fit, opening_mm, saved+[list(window)],
                                           probe_tip_at_pivot=probe_tip_at_pivot)
            except ValueError as exc:
                emit(f"P{len(saved)+1} not saved. {exc}")
            else:
                saved.append(list(window))
                window.clear()
                emit(f"SAVED P{len(saved)} | {point['count']} frames | "
                     f"tip RMS {point['tip_stats']['rms_mm']:.3f} mm")
                if len(saved) == 2:
                    emit(f"Separation {candidate['projected_opening_mm']:.2f} mm, "
                         f"local Z difference {candidate['flange_z_delta_mm']:+.2f} mm. Enter saves, U undoes.")
        elif char in ("\r", "\n"):
            if len(saved) == 2:
                return candidate
            emit(f"Need P{len(saved)+1}.")
        time.sleep(.004)
