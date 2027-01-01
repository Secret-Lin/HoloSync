"""Four-contact, paired NatNet measurements. This module has no robot I/O."""
from collections import deque
from pathlib import Path
import json
import math
import time

import numpy as np

from .rizon_cube import LIMITS as FACE_LIMITS, solve_face
from .rizon_sampling import _angle, summarize
from .rizon_model import check_model
from .spatial import RigidTransform
from .station_init import write_json
from .workcell_registration import measurement_digest


WINDOW_S = .70
MIN_FRAMES = 20
MAX_GAP_S = .080
MAX_AGE_S = .10
IDENTITY = ("name", "rigid_body_id", "model_hash", "probe_name", "probe_id", "probe_model_hash")
TIP_LIMITS = {"rms_mm": .5, "max_mm": 1.25, "drift_mm": .6}
EE_LIMITS = {"rms_mm": .5, "max_mm": 1.25, "drift_mm": .6,
             "rms_deg": .20, "max_deg": .5, "drift_deg": .25}
EE_CHANGE_MM, EE_CHANGE_DEG = 1., .4
GUIDED_SECONDS = 5.


def pair_binding(row):
    binding = {k: row[k] for k in IDENTITY}
    if "model_geometry" in row:
        binding["model_geometry"] = row["model_geometry"]
    return binding


def check_pair(binding, row):
    # The probe has its own tip calibration and remains strictly identified.
    if any(row.get(k) != binding[k] for k in ("probe_id", "probe_name", "probe_model_hash")):
        raise ValueError("EE or probe identity changed. Restart the measurement.")
    check_model(dict(binding, marker_name=binding["name"]), row)


def _pose(value):
    if not isinstance(value, dict) or abs(math.hypot(*value["rotation"])-1.) > .001:
        raise ValueError("Invalid NatNet pose")
    return RigidTransform(**value)


def _pair(row, tip_m):
    # Rotate the local tip offset with the probe first. Transform into M
    # before taking a mean so no separate-body clock alignment is needed.
    tip_ots = _pose(row["probe_pose"]).point(tip_m)
    tip_marker = _pose(row["pose"]).inverse().point(tip_ots)
    return {**row, "tip_ots_m": list(tip_ots), "tip_marker_m": list(tip_marker)}


def _window_point(window, points, side_mm, clock_field, *, guided=False, diagnostics=None):
    if len(window) < MIN_FRAMES or window[-1][clock_field]-window[0][clock_field] < WINDOW_S-1e-6:
        raise ValueError("Need 0.7 s of fresh paired tracking. Hold for 1 s, then press Space.")
    ee, ee_stats = summarize([s["pose"] for s in window])
    tips = np.array([s["tip_marker_m"] for s in window])
    tips_ots = np.array([s["tip_ots_m"] for s in window])
    center = tips.mean(axis=0)
    errors = 1000*np.linalg.norm(tips-center, axis=1)
    k = len(window)//4
    tip_stats = dict(rms_mm=float(np.sqrt(np.mean(errors**2))), max_mm=float(errors.max()),
                     drift_mm=float(1000*np.linalg.norm(tips[-k:].mean(0)-tips[:k].mean(0))))
    delta_mm = delta_deg = 0.
    distances = {}
    if points:
        base = points[0]["mean_ots_from_marker"]
        delta_mm = math.dist(ee["position"], base["position"])*1000
        delta_deg = _angle(ee["rotation"], base["rotation"])
        for i, p in enumerate(points):
            diagonal = len(points)-i == 2
            distances[p["id"]] = dict(
                measured_mm=math.dist(p["tip_marker_m"], center)*1000,
                expected_mm=side_mm*(math.sqrt(2) if diagonal else 1.),
                limit_mm=FACE_LIMITS["diagonal_error_max_mm" if diagonal else "edge_error_max_mm"])
    moved = delta_mm > EE_CHANGE_MM or delta_deg > EE_CHANGE_DEG
    info = dict(id=f"P{len(points)+1}", tip_marker_m=center.tolist(), mean_ots_from_marker=ee,
                tip_stats=tip_stats, tip_ots_rms_mm=float(1000*np.linalg.norm(tips_ots.std(axis=0))),
                ee_stats=ee_stats, count=len(window),
                duration_s=window[-1][clock_field]-window[0][clock_field],
                guided=guided, ee_change_mm=delta_mm, ee_change_deg=delta_deg,
                review_required=moved, distances=distances)
    if diagnostics is not None:
        diagnostics.update(info)
    for label, stats, limits in (("EE", ee_stats, EE_LIMITS), ("tip", tip_stats, TIP_LIMITS)):
        for key, limit in limits.items():
            if stats[key] > limit:
                raise ValueError(f"Unstable {label}: {key}={stats[key]:.3f} > {limit:g}.")
    if moved and not guided:
        raise ValueError(f"EE moved since P1: {delta_mm:.3f} mm, {delta_deg:.3f} deg. Check the hold.")
    for name, d in distances.items():
        if d["measured_mm"] < side_mm*.3:
            raise ValueError("Duplicate corner. Move to the next corner or press U to undo.")
        # Guided samples are already in the contemporaneous EE frame. Require
        # every available edge/diagonal before retaining a provisional contact.
        if guided and abs(d["measured_mm"]-d["expected_mm"]) > d["limit_mm"]:
            raise ValueError(f"{name}-{info['id']} measured {d['measured_mm']:.2f} mm, "
                             f"expected {d['expected_mm']:.2f} +/- {d['limit_mm']:.2f} mm. Check corners.")
    return dict(info, samples=list(window))


def _describe(info):
    if not info:
        return ""
    distances = " ".join(f"{name}-{info['id']}={d['measured_mm']:.2f} mm"
                         for name, d in info["distances"].items())
    return (f" tip RMS (EE/OTS)={info['tip_stats']['rms_mm']:.3f}/{info['tip_ots_rms_mm']:.3f} mm, EE vs P1="
            f"{info['ee_change_mm']:.3f} mm/{info['ee_change_deg']:.3f} deg {distances}").rstrip()


def _candidate(data, mount):
    fit = solve_face([p["tip_marker_m"] for p in data["points"]], data["side_mm"], mount)
    if fit["quality_status"] == "accepted":
        # The exposed bottom faces away from the gripper. Both candidate
        # centers fit one plane; reject a reversal instead of auto-flipping it.
        depth = -1000*float(np.dot(fit["inward_normal_marker"], fit["face_center_marker_m"]))
        fit["marker_origin_inward_mm"] = depth
        if depth <= data["side_mm"]/2:
            fit["quality_status"] = "rejected"
            fit["reasons"].append("Normal does not point toward the EE mount. Check clockwise order and the exposed bottom face.")
            fit["marker_from_cube"] = fit["flange_from_cube"] = None
    mount_status = data["metadata"].get("marker_registration", {}).get("quality_status", "unverified")
    review = [p["id"] for p in data["points"] if p.get("review_required")]
    return {**fit, "schema_version": 1, "kind": "probe_cube_center_diagnostic",
            "capture_status": "review_required" if review else "within_limits",
            "ee_change_review_points": review,
            "quality_scope": "square geometry and mounting-side check only",
            "handeye_status": mount_status if mount is not None else "not_provided",
            "metadata": data["metadata"], "binding": data["binding"],
            "measurement_sha256": measurement_digest(data), "probe_tip_mm": data["probe_tip_mm"],
            "activation_allowed": False, "applied": False, "diagnostic_only": True,
            "normal_check": "Assumes the EE marker origin lies on the gripper side beyond the cube center."}


def capture_tcp(source, row, folder, key, emit, side_mm, flange_from_marker, metadata, tip_mm):
    """Space checks the preceding window. A waits for one new stable contact."""
    folder = Path(folder)
    path, dest = folder / "measurements.json", folder / "tcp_candidate.json"
    if path.exists() or dest.exists():
        raise ValueError("Use a fresh TCP measurement directory")
    if not (isinstance(row, dict) and row.get("pose") and row.get("probe_pose")
            and all(row.get(k) is not None for k in IDENTITY)
            and row["rigid_body_id"] != row["probe_id"]):
        raise ValueError("Need distinct, identified EE and probe in the same frame")
    binding = pair_binding(row)
    # Select once. Never subtract receipt and current times from different clocks.
    # Older recordings only have 'time' (Windows GetTickCount64 on Python 3.12).
    clock_field, clock = (("host_receive_perf_s", time.perf_counter)
                          if "host_receive_perf_s" in row else ("time", time.monotonic))
    offsets = np.asarray(tip_mm, dtype=float)
    if offsets.shape != (3,) or not np.isfinite(offsets).all() or np.linalg.norm(offsets) > 2000:
        raise ValueError("Confirm the calibrated probe-local tip offset in mm (xyz)")
    if not math.isfinite(side_mm) or not 0 < side_mm <= 1000:
        raise ValueError("Invalid cube side length in mm")
    tip_m = offsets*.001
    if isinstance(flange_from_marker, RigidTransform):
        flange_from_marker = dict(position=list(flange_from_marker.position),
                                  rotation=list(flange_from_marker.rotation))
    points = []
    data = dict(schema_version=1, kind="same_frame_probe_corners", metadata=metadata,
                binding=binding, side_mm=float(side_mm), probe_tip_mm=offsets.tolist(),
                flange_from_marker=flange_from_marker, points=points, units="m", quaternion_order="xyzw",
                sampling=dict(clock_field=clock_field, window_s=WINDOW_S, guided_timeout_s=GUIDED_SECONDS,
                              min_frames=MIN_FRAMES, max_gap_s=MAX_GAP_S,
                              max_age_s=MAX_AGE_S, tip_limits=TIP_LIMITS, ee_limits=EE_LIMITS,
                              max_ee_change_mm=EE_CHANGE_MM, max_ee_change_deg=EE_CHANGE_DEG))
    write_json(path, data)
    emit("Probe only. No robot or gripper control. Keep the cube and EE fixed.")
    emit(f"Sampling clock: {clock_field}. Distinct Motive frames only.")
    emit("Face the exposed bottom from outside. Clockwise P1 upper-left, P2 upper-right, P3 lower-right, P4 lower-left.")
    emit("Hold still 1 s and tap Space. U undoes the last corner. Enter solves after P4. Esc/Ctrl+C cancels.")
    emit("Or touch the corner and press A once. Hold until SAVED (up to 5 s). U cancels waiting.")
    emit("A checks measured distances. EE changes beyond 1 mm or 0.4 deg require review.")
    emit(f"Measurements: {path}")
    window = deque()
    last, last_undo = None, -math.inf
    deadline = None
    history = []
    next_check = next_hint = 0.
    try:
        while True:
            char = key()
            if char in ("\x1b", "\x03"):
                break
            frame = source.latest()
            now = clock()
            if frame is not None:
                check_pair(binding, frame)
            valid = bool(frame and frame.get("pose") and frame.get("probe_pose")
                         and frame.get("tracking_epoch") is not None
                         and clock_field in frame and 0 <= now-frame[clock_field] <= MAX_AGE_S)
            if not valid:
                window.clear()
            elif last is None or frame["frame"] != last["frame"]:
                if last is not None:
                    # Equal host receipt readings do not imply a duplicate frame.
                    gap = frame[clock_field]-last[clock_field]
                    if frame["frame"] < last["frame"] or gap < 0:
                        reason = (f"Capture discontinuity: frame {last['frame']} -> {frame['frame']}, "
                                  f"{clock_field} delta={gap:.9f} s. Start a new capture.")
                        emit(reason)
                        raise ValueError(reason)
                    if (gap > MAX_GAP_S or
                            frame["tracking_epoch"] != last["tracking_epoch"]):
                        window.clear()
                window.append(_pair(frame, tip_m))
                last = frame
                while len(window) > 1 and frame[clock_field]-window[1][clock_field] >= WINDOW_S:
                    window.popleft()
            if deadline is not None and char in ("u", "U"):
                deadline = None
                window.clear()
                last_undo = now
                emit(f"Wait cancelled. Retake P{len(points)+1}.")
            elif char in ("u", "U") and points and now-last_undo > .4:
                removed = points.pop()
                last_undo = now
                window.clear()
                write_json(path, data, replace=True)
                emit(f"Undone {removed['id']}. Retake P{len(points)+1}.")
            elif char in ("a", "A") and deadline is None and len(points) < 4:
                window.clear()
                history.clear()
                deadline = now+GUIDED_SECONDS
                next_check = next_hint = now+WINDOW_S
                emit(f"P{len(points)+1} waiting. Keep touching this corner. U cancels.")
            elif ((deadline is not None and now >= min(next_check, deadline)) or
                  (deadline is None and char == " " and len(points) < 4)):
                guided = deadline is not None
                info = {}
                try:
                    if not valid:
                        raise ValueError("No fresh paired tracking. " + source.diagnostic())
                    point = _window_point(window, points, side_mm, clock_field,
                                          guided=guided, diagnostics=info)
                except ValueError as exc:
                    if guided and now < deadline:
                        next_check = now+.05
                        if now >= next_hint and (info or not valid):
                            history.append(dict(reason=str(exc), stats=info))
                            emit(f"P{len(points)+1} waiting. {exc}" + _describe(info))
                            next_hint = now+1.
                    else:
                        deadline = None
                        label = f"P{len(points)+1}"
                        attempt = dict(id=label, guided=guided, reason=str(exc), stats=info,
                                       waiting_checks=history if guided else [],
                                       samples=list(window), clock_field=clock_field)
                        with (folder/"rejected.jsonl").open("a", encoding="utf-8") as log:
                            log.write(json.dumps(attempt, allow_nan=False)+"\n")
                        emit(f"{label} not saved. {exc}" + _describe(info))
                else:
                    deadline = None
                    points.append(point)
                    window.clear()
                    write_json(path, data, replace=True)
                    emit(f"SAVED {point['id']} ({point['count']} frames)." + _describe(point))
                    if point["review_required"]:
                        emit("REVIEW REQUIRED: EE changed since P1. If grip or marker shifted, restart all four.")
                    if len(points) == 4:
                        result = _candidate(data, flange_from_marker)
                        emit("Geometry: " + result["quality_status"] + ". " + " ".join(result["reasons"]))
                        emit("Press Enter to save the diagnostic or U to retake P4.")
            elif char in ("\r", "\n") and deadline is None:
                if len(points) < 4:
                    emit(f"Need P{len(points)+1} next.")
                else:
                    result = _candidate(data, flange_from_marker)
                    write_json(dest, result)
                    emit(f"DIAGNOSTIC ONLY | capture={result['capture_status']} | geometry={result['quality_status']} | "
                         f"hand-eye={result['handeye_status']} | {dest}")
                    if "fit_rms_mm" in result["metrics"]:
                        emit(f"Square fit RMS {result['metrics']['fit_rms_mm']:.3f} mm. "
                             "This is not a TCP accuracy measurement.")
                    for name in ("marker_from_cube", "flange_from_cube"):
                        if result[name]:
                            emit(f"{name} center (mm): " + str([round(1000*x, 3) for x in result[name]["position"]]))
                    return 0 if result["quality_status"] == "accepted" and result["capture_status"] == "within_limits" else 2
            time.sleep(.003)
    except KeyboardInterrupt:
        pass
    emit(f"Cancelled. Retained {len(points)} corners. No candidate saved.")
    return 130
