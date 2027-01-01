"""Quality-gated calibration and registration in the OTS frame."""
import json
import math
import re
import time
from collections import Counter
from pathlib import Path
from uuid import uuid4
from .calibration import (average_transforms, change_basis, fit_device_clock,
                          interpolate_transform, parse_axis_map, solve_hand_eye)
from .calibration_quality import (assess_quality, motive_scale, pose_identity,
                                 refine_hand_eye, residuals, stationary_holds)
from .spatial import RigidTransform

UNITY_TO_PROTOCOL = [[1., 0., 0.], [0., 1., 0.], [0., 0., -1.]]


def _read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _load_device_file(session, device_id):
    index = json.loads((session/"devices"/"index.json").read_text(encoding="utf-8"))
    if device_id not in index:
        raise ValueError(f"device_id {device_id!r} not captured; available: {', '.join(index)}")
    return _read_jsonl(session/"devices"/index[device_id])


def _bracket(samples, timestamp):
    if len(samples) < 2 or timestamp < samples[0][0] or timestamp > samples[-1][0]:
        return None
    lo, hi = 0, len(samples)-1
    while lo+1 < hi:
        mid = (lo+hi)//2
        if samples[mid][0] <= timestamp:
            lo = mid
        else:
            hi = mid
    return lo


def _prepare(session, device_id, rigid_body_id, world_id, max_gap, max_rtt, axis_override, scale_override):
    if not all(math.isfinite(v) and v > 0 for v in (max_gap, max_rtt)):
        raise ValueError("pair gap and clock RTT limits must be finite and positive")
    metadata = json.loads((session/"session.json").read_text(encoding="utf-8"))
    rows = _load_device_file(session, device_id)
    poses = [r for r in rows if r.get("type") == "pose"]
    worlds = {r.get("world_id") for r in poses if r.get("world_id")}
    if world_id is None:
        if len(worlds) != 1:
            raise ValueError(f"expected one local world, found {worlds}; select --world-id")
        world_id = next(iter(worlds))
    poses = [r for r in poses if r.get("world_id") == world_id]
    if not poses:
        raise ValueError("no poses in selected world")
    frame_id, semantics = pose_identity(poses)
    clock = fit_device_clock([r for r in rows if r.get("type") == "sync_result"], max_rtt)
    samples = []
    for row in poses:
        t = float(row["local_time"])
        if not math.isfinite(t):
            raise ValueError("nonfinite device pose timestamp")
        pose = None
        if row.get("tracking_valid") is True:
            try:
                pose = change_basis(RigidTransform(row["position_unity"], row["rotation_unity_xyzw"]), UNITY_TO_PROTOCOL)
            except (ValueError, TypeError):
                pass
        samples.append((clock["scale"]*t+clock["offset"], pose))
    samples.sort(key=lambda item: item[0])
    if any(samples[i][0] >= samples[i+1][0] for i in range(len(samples)-1)):
        raise ValueError("duplicate device timestamps; capture into a fresh directory")
    axis = axis_override or metadata.get("motive_axis_map", "x,y,z")
    basis, scale = parse_axis_map(axis), motive_scale(metadata, scale_override)
    pairs, sources, rejected, seen_frames = [], Counter(), Counter(), set()
    for row in _read_jsonl(session/"motive.jsonl"):
        number = row.get("frame_number")
        if number is not None:
            if number in seen_frames:
                rejected["duplicate_motive_frame"] += 1
                continue
            seen_frames.add(number)
        body = row.get("rigid_bodies", {}).get(str(rigid_body_id))
        t = row.get("capture_host_time")
        if not body or body.get("tracking_valid") is not True or type(t) not in (int, float) or not math.isfinite(t):
            rejected["untracked_or_no_timestamp"] += 1
            continue
        error = body.get("marker_error")
        if type(error) in (int, float) and (not math.isfinite(error) or error*scale > .003):
            rejected["marker_fit_over_3mm"] += 1
            continue
        i = _bracket(samples, t)
        if i is None or samples[i+1][0]-samples[i][0] > max_gap or samples[i][1] is None or samples[i+1][1] is None:
            rejected["device_gap_or_tracking_loss"] += 1
            continue
        b = interpolate_transform(samples[i:i+2], t)
        try:
            a = change_basis(RigidTransform(body["position_raw"], body["rotation_xyzw"]), basis, scale)
        except (ValueError, TypeError):
            rejected["invalid_marker_pose"] += 1
            continue
        pairs.append((t, a, b))
        sources[row.get("capture_time_source", "unknown")] += 1
    pairs.sort(key=lambda item: item[0])
    context = {"device_id": device_id, "local_world_id": world_id, "rigid_body_id": rigid_body_id,
               "pose_frame_id": frame_id, "pose_time_semantics": semantics, "motive_axis_map": axis,
               "motive_unit_scale_to_m": scale}
    if "ots_reference_id" in metadata:
        reference = metadata["ots_reference_id"]
        if not isinstance(reference, str) or not reference.strip():
            raise ValueError("capture ots_reference_id must name a Motive ground-plane revision")
        context["ots_reference_id"] = reference
    return context, pairs, clock, dict(sources), dict(rejected)


def _output(session, context, operation):
    def safe(v):
        return re.sub(r"[^A-Za-z0-9_.-]", "_", str(v))[:80]
    run_id = uuid4().hex
    output = session/(operation+"_v2")/safe(context["device_id"])/safe(context["local_world_id"])/run_id
    output.mkdir(parents=True)
    return output, run_id


def _pose_doc(pose):
    return {"position": list(pose.position), "rotation": list(pose.rotation)}


def _write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def calibrate_capture(session_path, device_id, rigid_body_id, world_id=None,
                      max_pair_gap_seconds=.1, max_clock_rtt_seconds=.25,
                      motive_axis_map=None, motive_unit_scale=None, valid_hours=24.,
                      method="stationary", mount_id=None, max_translation_m=.005, max_rotation_deg=.2,
                      hold_selector=None):
    session = Path(session_path)
    context, timed, clock, sources, rejected = _prepare(
        session, device_id, rigid_body_id, world_id, max_pair_gap_seconds, max_clock_rtt_seconds,
        motive_axis_map, motive_unit_scale)
    if len(timed) < 8:
        raise ValueError("fewer than eight synchronized poses")
    holds = []
    if method == "stationary":
        holds = (hold_selector or stationary_holds)(timed)
        if len(holds) < 8:
            if hold_selector is not None:
                raise ValueError(f"only {len(holds)} confirmed holds; need at least 8 with multi-axis rotations")
            raise ValueError(f"only {len(holds)} stationary holds; need at least 8 distinct poses, each held still for 4 seconds with multi-axis rotations")
        train_holds = [h for i, h in enumerate(holds) if i % 4 != 3]
        check_holds = [h for i, h in enumerate(holds) if i % 4 == 3]
        training = [h["pair"] for h in train_holds]
        train_raw = [(a, b) for h in train_holds for _, a, b in h["rows"]]
        validation = [(a, b) for h in check_holds for _, a, b in h["rows"]]
        selected = train_raw+validation
        validation_kind = "separate_stationary_holds_in_same_capture"
    elif method == "motion":
        training = [(a, b) for i, (_, a, b) in enumerate(timed) if i % 4 != 3]
        train_raw = training
        validation = [(a, b) for i, (_, a, b) in enumerate(timed) if i % 4 == 3]
        selected = training+validation
        validation_kind = "interleaved_motion_samples_not_independent"
    else:
        raise ValueError("method must be stationary or motion")
    x, y, _ = solve_hand_eye(training)
    x, y, solver = refine_hand_eye(training, x, y)
    train_fit, check_fit, all_fit = residuals(train_raw, x, y), residuals(validation, x, y), residuals(selected, x, y)
    issues = []
    if not mount_id:
        issues.append("explicit mount_id required; change it after remounting or redefining the Motive body")
    if method == "motion" and context["pose_time_semantics"] not in ("target_time", "sensor_time"):
        issues.append("motion calibration requires pose target/sensor timestamps, not Unity query timestamps")
    if sources.get("camera_mid_exposure", 0) != len(timed):
        issues.append("precision calibration requires camera-mid-exposure timestamps for all paired Motive samples")
    if clock["residual_rms_seconds"] > .001:
        issues.append("clock-fit RMS exceeds 1 ms")
    quality = assess_quality(train_fit, check_fit, issues, max_translation_m, max_rotation_deg)
    output, run_id = _output(session, context, "calibration")
    report = {**context, "session": str(session.resolve()), "method": method, "mount_id": mount_id,
              "result": "CALIBRATION_REJECTED" if quality["status"] == "rejected" else "FIT_ONLY_NOT_PHYSICALLY_VALIDATED",
              "calibration_id": run_id, "paired_samples": len(timed), "selected_samples": len(selected),
              "stationary_holds": [{k: h[k] for k in ("start", "end", "samples")} for h in holds],
              "clock_fit": clock, "motive_time_sources": sources, "rejected_samples": rejected,
              "solver": solver, "fit_residuals": {**all_fit, "solver_samples": len(training), "residual_samples": len(selected)},
              "training_residuals": train_fit, "held_out_residuals": check_fit, "validation_kind": validation_kind,
              "quality": quality, "global_from_local": _pose_doc(x), "device_from_marker": _pose_doc(y),
              "registration_file": None, "extrinsic_file": None,
              "warnings": ["Fit acceptance is not physical accuracy; use separate surveyed targets.",
                           "Confirm Motive room axes, units, marker definition and rigid mounting."]}
    _write(output/"candidate_transforms.json", {"quality": quality, "global_from_local": _pose_doc(x), "device_from_marker": _pose_doc(y)})
    if quality["status"] == "accepted":
        registration = {"schema_version": 1, "units": "m", "frame_id": "ots_world", **context,
                        "source": "calibrated", "quality_status": "accepted", "calibration_id": run_id,
                        "registration_method": "one_time", "mount_id": mount_id,
                        "expires_unix_seconds": time.time()+valid_hours*3600, "global_from_local": _pose_doc(x)}
        extrinsic = {"schema_version": 1, "units": "m", "frame_convention": "protocol_rh", **context,
                     "mount_id": mount_id, "calibration_id": run_id, "quality": quality, "device_from_marker": _pose_doc(y)}
        _write(output/"registration.json", registration)
        _write(output/"device_extrinsic.json", extrinsic)
        report["registration_file"] = str((output/"registration.json").resolve())
        report["extrinsic_file"] = str((output/"device_extrinsic.json").resolve())
    _write(output/"calibration_report.json", report)
    report["report_file"] = str((output/"calibration_report.json").resolve())
    return report


def register_capture(session_path, device_id, rigid_body_id, extrinsic_path, world_id=None,
                     max_pair_gap_seconds=.1, max_clock_rtt_seconds=.25,
                     motive_axis_map=None, motive_unit_scale=None, valid_hours=24.,
                     mount_id=None, max_translation_m=.005, max_rotation_deg=.2):
    session = Path(session_path)
    context, timed, clock, sources, rejected = _prepare(
        session, device_id, rigid_body_id, world_id, max_pair_gap_seconds, max_clock_rtt_seconds,
        motive_axis_map, motive_unit_scale)
    doc = json.loads(Path(extrinsic_path).read_text(encoding="utf-8"))
    if (doc.get("schema_version") != 1 or doc.get("units") != "m" or
            doc.get("frame_convention") != "protocol_rh" or doc.get("quality", {}).get("status") != "accepted"):
        raise ValueError("extrinsic is legacy or quality-rejected; re-calibrate with the audited pipeline")
    for key in ("device_id", "rigid_body_id", "pose_frame_id", "motive_axis_map", "motive_unit_scale_to_m"):
        if doc.get(key) != context[key]:
            raise ValueError(f"extrinsic {key} mismatch; do not mix pose frames, marker IDs or axis/unit conventions")
    if not mount_id or doc.get("mount_id") != mount_id:
        raise ValueError("mount_id mismatch: verify mounting and Motive body definition")
    holds = stationary_holds(timed)
    if not holds:
        raise ValueError("no settled stationary interval: hold device still for at least 4 seconds")
    hold = holds[-1]
    y = RigidTransform(**doc["device_from_marker"])
    x = average_transforms([a.compose(y.inverse()).compose(b.inverse()) for _, a, b in hold["rows"]])
    selected = [(a, b) for _, a, b in hold["rows"]]
    spread = residuals(selected, x, y)
    issues = []
    if sources.get("camera_mid_exposure", 0) != len(timed):
        issues.append("Motive timing is not camera-mid-exposure throughout the capture")
    if clock["residual_rms_seconds"] > .001:
        issues.append("clock-fit RMS exceeds 1 ms")
    quality = assess_quality(spread, spread, issues, max_translation_m, max_rotation_deg)
    output, run_id = _output(session, context, "registration")
    registration = {"schema_version": 1, "units": "m", "frame_id": "ots_world", **context,
                    "source": "calibrated", "quality_status": quality["status"], "mount_id": mount_id,
                    "calibration_id": doc["calibration_id"], "registration_method": "one_time",
                    "expires_unix_seconds": time.time()+valid_hours*3600, "global_from_local": _pose_doc(x)}
    report = {**context,
              "result": "REGISTRATION_REJECTED" if quality["status"] == "rejected" else "SESSION_REGISTERED_FIT_ONLY_NOT_PHYSICALLY_VALIDATED",
              "quality": quality, "registration_samples": len(selected), "clock_fit": clock,
              "registration_spread": spread, "global_from_local": _pose_doc(x), "registration_file": None,
              "selected_hold": {k: hold[k] for k in ("start", "end", "samples")},
              "warnings": ["Stationary spread is not independent physical accuracy."]}
    _write(output/"candidate_registration.json", registration)
    if quality["status"] == "accepted":
        _write(output/"registration.json", registration)
        report["registration_file"] = str((output/"registration.json").resolve())
    _write(output/"registration_report.json", report)
    report["report_file"] = str((output/"registration_report.json").resolve())
    return report
