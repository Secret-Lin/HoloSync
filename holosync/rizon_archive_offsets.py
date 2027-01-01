"""Offline audit of the fixed world-frame translation recorded at each three-pick START."""
import json
from pathlib import Path, PureWindowsPath
import re

import numpy as np

from .rizon_geometry import compare_geometry
from .rizon_tcp import verify_tcp
from .spatial import RigidTransform


def _json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _xyz(value):
    a = np.asarray(value, dtype=float)
    if a.shape != (3,) or not np.isfinite(a).all():
        raise ValueError("Missing finite XYZ")
    return a


def _same_xyz(left, right):
    return np.allclose(_xyz(left), _xyz(right), atol=1.e-6, rtol=0)


def _same_transform(a, b):
    left, right = RigidTransform(**a), RigidTransform(**b)
    return (np.allclose(left.position, right.position, atol=1.e-9, rtol=0) and
            abs(np.dot(left.rotation, right.rotation)) > 1.-1.e-12)


def _read_anchor(folder, calibration, tool, d1_scans):
    result = _json(folder/"result.json")
    anchor = result.get("control_anchor")
    if not anchor:
        raise ValueError("No recorded control anchor")
    if result.get("start_confirmed") is not True:
        raise ValueError("START not confirmed")
    targets = _json(folder/"targets.json")
    ref = targets["ref"]
    if (ref["kind"] != "configured_tcp" or ref["position_units"] != "m"
            or any(ref[k] != tool[k] for k in ("tool_id","elements_tool","robot_serial"))
            or ref["handeye_source_sha256"] != calibration["source_sha256"]
            or any(ref[k] != calibration[k] for k in ("robot_serial","marker_name","rigid_body_id",
                                                      "model_hash","ots_reference_id"))
            or not _same_transform(targets["ots_from_robot"], calibration["ots_from_robot"])
            or not _same_transform(targets["flange_from_marker"], calibration["flange_from_marker"])):
        raise ValueError("Different TCP, robot, marker, world or hand-eye registration")
    tool_pose = dict(position=(_xyz(tool["position_mm"])/1000.).tolist(), rotation=tool["rotation_xyzw"])
    if not _same_transform(dict(position=ref["position_in_flange"], rotation=ref["rotation_in_flange"]), tool_pose):
        raise ValueError("Configured TCP differs from the selected tool")
    measured = result["reference"]
    if measured["frame"] != "rizon_base":
        raise ValueError("Guest reference is not in the robot base")
    verify_tcp(ref, RigidTransform(**measured["T_flange_tcp"]))
    console = (folder/"console.log").read_text(encoding="utf-8-sig", errors="replace")
    if f"Serial number: {tool['robot_serial']}" not in console or "LIVE." not in console:
        raise ValueError("No live RDK identity")
    evidence = result.get("post_home_ee")
    model = evidence["model"] if evidence else targets["ee_model_check"]
    if model.get("method") != "local_geometry" or model["calibration_hash"] != calibration["model_hash"]:
        raise ValueError("No matching captured EE definition")
    compare_geometry(ref["model_geometry"], model["observed_geometry"])
    optical = _xyz(anchor["optical_tcp_ots_mm"])
    predicted = _xyz(anchor["rdk_tcp_ots_mm"])
    delta = optical-predicted
    if not _same_xyz(delta, anchor["offset_mm"]):
        raise ValueError("Signed anchor does not match optical minus uncorrected RDK")

    if not np.isfinite(anchor["time"]) or type(anchor["frame"]) is not int:
        raise ValueError("Invalid anchor frame or time")
    base = RigidTransform(**calibration["ots_from_robot"])
    mount = RigidTransform(**calibration["flange_from_marker"])
    tcp = RigidTransform(**tool_pose)
    with (folder/"states.jsonl").open(encoding="utf-8-sig") as stream:
        for line in stream:
            state = json.loads(line)
            if state["time"] < anchor["time"]:
                continue
            if state["time"] != anchor["time"]:
                raise ValueError("Anchor timestamp missing from recorded guest states")
            flange = state["flange"]
            raw_prediction = base.compose(RigidTransform(flange[:3], flange[3:])).compose(tcp)
            if not _same_xyz(np.array(raw_prediction.position)*1000., predicted):
                raise ValueError("Uncorrected RDK position differs from raw flange")
            if evidence:
                # Home-first logged the host trigger and guest flange, but did not
                # duplicate the marker pose in this row. The optical estimate comes
                # from the accepted same-frame handoff in result.json.
                if (state["phase"] != "HOME_ENTRY_OPTICAL" or evidence["time"] != anchor["time"]
                        or evidence["frame"] != anchor["frame"] or
                        not np.isclose(float(evidence["disagreement_mm"]), np.linalg.norm(delta),
                                       atol=1.e-6, rtol=0)):
                    raise ValueError("Post-Home optical evidence differs from the anchor")
                optical_source = "same_frame_post_home_handoff"
                if folder.name in d1_scans:
                    optical_source, d1 = _verify_d1(d1_scans[folder.name], anchor, ref, model, mount, tcp)
            else:
                if state["phase"] != "START" or state["frame"] != anchor["frame"]:
                    raise ValueError("Wrong simultaneous optical frame")
                raw_optical = RigidTransform(**state["ee"]).compose(mount.inverse()).compose(tcp)
                if not _same_xyz(np.array(raw_optical.position)*1000., optical):
                    raise ValueError("Optical TCP differs from raw EE pose")
                optical_source = "raw_ee_pose"
            break
        else:
            raise ValueError("No guest state at the optical anchor")
    record = dict(session=folder.name, day=folder.name[:8], time=anchor["time"], frame=anchor["frame"],
                complete=result.get("complete") is True, optical_tcp_ots_mm=optical.tolist(),
                rdk_tcp_ots_mm=predicted.tolist(), offset_mm=delta.tolist(), optical_source=optical_source)
    if optical_source == "same_natnet_frame_d1_raw_ee_pose":
        record["d1_frame"] = d1
    return record


def _verify_d1(path, anchor, ref, model, mount, tcp):
    # The original three_pick process and the independent D1 recorder both
    # received this same NatNet frame. Its second copy is provenance only.
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            row = json.loads(line)
            if (row.get("frame") != anchor["frame"] or row.get("name") != ref["marker_name"]
                    or row.get("rigid_body_id") != ref["rigid_body_id"] or row.get("pose") is None):
                continue
            age = anchor["time"]-row["host_receive_perf_s"]
            if abs(age) > .1:
                continue  # Motive frame counters can restart.
            compare_geometry(model["observed_geometry"], row["model_geometry"])
            optical = RigidTransform(**row["pose"]).compose(mount.inverse()).compose(tcp)
            if not _same_xyz(np.array(optical.position)*1000., anchor["optical_tcp_ots_mm"]):
                raise ValueError("Raw D1 optical TCP differs from the handoff")
            return "same_natnet_frame_d1_raw_ee_pose", dict(session=path.parent.name, frame=row["frame"],
                    age_at_anchor_ms=1000*age)
    # Some archives have gaps. The handoff frame itself was still recorded.
    return "same_frame_post_home_handoff", None


def _stats(a):
    distances = np.linalg.norm(a, axis=1)
    planar = np.linalg.norm(a[:,[0,2]], axis=1)
    return dict(rms_mm=float(np.sqrt(np.mean(distances**2))), p95_mm=float(np.percentile(distances,95)),
                max_mm=float(distances.max()), ots_xz_rms_mm=float(np.sqrt(np.mean(planar**2))),
                ots_y_rms_mm=float(np.sqrt(np.mean(a[:,1]**2))))


def _score(train, test):
    # One independent START per run. A translation-only least-squares fit in
    # OTS axes adds this offset to T_ots_base.position, leaving rotation fixed.
    offset = np.mean([a["offset_mm"] for a in train], axis=0)
    raw = np.array([a["offset_mm"] for a in test])
    residual = raw-offset
    return dict(train=[a["session"] for a in train], test=[a["session"] for a in test],
                offset_mm=offset.tolist(), raw=_stats(raw), corrected=_stats(residual),
                per_test=[dict(session=a["session"], error_ots_xyz_mm=r.tolist(), norm_mm=float(np.linalg.norm(r)))
                          for a,r in zip(test,residual)])


def offset_cross_validation(anchors):
    """Evaluate each physical run once; exclude a whole day in the forward time split."""
    if len({a["session"] for a in anchors}) != len(anchors):
        raise ValueError("Each run must supply at most one anchor")
    records = sorted(anchors, key=lambda a: a["session"])
    scores = {}
    if not records:
        return scores
    scores["all_fit_offset_mm"] = np.mean([a["offset_mm"] for a in records], axis=0).tolist()
    if len(records) > 1:
        tests = [_score(records[:i]+records[i+1:], [a])["per_test"][0] for i,a in enumerate(records)]
        scores["leave_one_run_out"] = dict(raw=_stats(np.array([a["offset_mm"] for a in records])),
                         corrected=_stats(np.array([item["error_ots_xyz_mm"] for item in tests])), per_test=tests)
        scores["first_to_remaining"] = _score(records[:1], records[1:])
    last_day = records[-1]["day"]
    train, test = [a for a in records if a["day"]!=last_day], [a for a in records if a["day"]==last_day]
    if train:
        scores["chronological"] = _score(train, test)
        scores["prior_day_fit_offset_mm"] = scores["chronological"]["offset_mm"]
        successes = [a for a in train if a["complete"]], [a for a in test if a["complete"]]
        if all(successes):
            scores["chronological_completed_only"] = _score(*successes)
    return scores


def audit_offsets(root, registration, configured_tcp, *, d1_root=None):
    """Read live, matching physical archives without changing station bindings or source data."""
    fit = registration if isinstance(registration,dict) else _json(Path(registration))
    if (fit["source_frame"], fit["target_frame"], fit["quaternion_order"], fit["transform_units"]) != (
            "rizon_base", "ots_world", "xyzw", "m"):
        raise ValueError("Expected a named OTS-from-base hand-eye registration in metres, xyzw")
    anchors, excluded = [], {}
    d1_scans = {}
    if d1_root is not None:
        for summary in sorted(Path(d1_root).glob("*/summary.json")):
            pair = _json(summary).get("three_pick") or {}
            raw = summary.with_name("motive.jsonl")
            if pair.get("status") == "matched" and pair.get("source") and raw.is_file():
                name = PureWindowsPath(pair["source"]).name
                if name in d1_scans:
                    raise ValueError(f"Multiple D1 sessions claim the same three_pick source: {name}")
                d1_scans[name] = raw
    for folder in sorted(Path(root).iterdir()):
        if not folder.is_dir() or not re.fullmatch(r"\d{8}_\d{6}_\d{6}",folder.name):
            continue
        try:
            anchors.append(_read_anchor(folder, fit, configured_tcp, d1_scans))
        except (ValueError, TypeError, KeyError, OSError) as exc:
            excluded[folder.name] = str(exc)
    return dict(anchors=anchors, excluded=excluded, **offset_cross_validation(anchors))
