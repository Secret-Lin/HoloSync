"""Offline stationary cube check. Does not open RDK, SSH, or a NatNet socket."""
import argparse
import hashlib
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from holosync.rizon_check_target import read_target
from holosync.rizon_ots_session import ROOT as HAND_EYE, SERIAL, timestamp
from holosync.rizon_registration import joint_registration
from holosync.rizon_model import reference_geometry
from holosync.rizon_tcp import configured_reference, make_record, verify_tcp
from holosync.spatial import RigidTransform
from holosync.station_init import DEFAULT_STATION, read_json, resolve_file, write_json
from holosync.workcell_registration import measurement_digest


def feedback_file(value):
    if value != "latest":
        return Path(value).resolve()
    logs = sorted((ROOT/"artifacts/rizon_sessions").glob("*_record-tcp.log"))
    if not logs or not logs[-1].with_suffix(".json").is_file():
        raise ValueError("No completed latest --record-tcp session. Do not reuse an older pose.")
    return logs[-1].with_suffix(".json")


def load_chain():
    station = read_json(DEFAULT_STATION)
    robot = station["robot"]
    ref = read_json(resolve_file(DEFAULT_STATION.parent, robot["grasp_center_reference"]))
    if (ref["kind"] != "operator_accepted_grasp_center" or ref["operator_decision"] != "accepted"
            or ref["position_units"] != "m" or ref["robot_serial"] != SERIAL
            or robot.get("robot_serial") not in ("", None, SERIAL)
            or ref["ots_reference_id"] != station["ots_reference_id"]):
        raise ValueError("Wrong station, robot, units or grasp-center reference")
    for path in sorted(HAND_EYE.glob("20*/registration.json"), reverse=True):
        if read_json(path).get("source_sha256") != ref["handeye_source_sha256"]:
            continue
        fit = joint_registration(read_json(path.with_name("measurements.json")))
        if fit["source_sha256"] != ref["handeye_source_sha256"] or any(
                ref[k] != fit[k] for k in ("robot_serial", "ots_reference_id", "marker_name",
                                          "rigid_body_id", "model_hash")):
            raise ValueError("Hand-eye identity or measurements changed")
        ref = configured_reference(ref, fit, robot.get("configured_tcp"))
        model = reference_geometry(path.parent, fit)
        if model is not None:
            ref = dict(ref, model_geometry=model)
        return ref, fit
    raise ValueError("Missing original hand-eye measurements for this grasp center")


def compare(target, record, ref, fit):
    if (record["source"] != "rdk" or record["robot_serial"] != ref["robot_serial"]
            or record["tool_id"] != ref["tool_id"]):
        raise ValueError("Use a real stationary archive from the matching robot and tool")
    # Re-parse native measurements and run the same stationarity checks as the recorder.
    data = make_record(record["raw_output"], ref["tool_id"], fixture=False)
    base = RigidTransform(**fit["ots_from_robot"])
    predictions = []
    for sample in data["samples"]:
        if not all(flag in sample["raw_status"].split() for flag in
                   ("connected=true", "busy=false", "fault=false")):
            raise ValueError("Unexpected robot state during static measurement")
        verify_tcp(ref, RigidTransform(**sample["T_flange_tcp"]))
        predictions.append(base.point(sample["T_base_tcp"]["position"]))
    xyz = np.array(predictions)*1000.
    estimate = xyz.mean(axis=0)
    delta = estimate - target["center_ots_mm"]
    n = np.asarray(target["normal_ots"])
    height = float(n @ delta)
    return dict(kind="static_grasp_alignment_check", diagnostic_only=True,
                automatic_motion_authorized=False, tool_id=ref["tool_id"],
                grasp_capture_id=ref["capture_id"], cube_side_mm=ref["cube_side_mm"],
                reference_sha256=measurement_digest(ref), handeye_sha256=fit["source_sha256"],
                feedback_sha256=measurement_digest(record), handeye_status=fit["quality_status"],
                grasp_center_source="configured_tcp", T_flange_tcp=data["T_flange_tcp"], target=target,
                predicted_center_ots_mm=estimate.tolist(), predicted_minus_target_ots_mm=delta.tolist(),
                distance_mm=float(np.linalg.norm(delta)), normal_error_mm=height,
                planar_error_mm=float(np.linalg.norm(delta-height*n)),
                stationary_sample_count=len(xyz),
                stationary_scatter_rms_mm=float(np.linalg.norm(xyz-estimate)/np.sqrt(len(xyz))))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target", type=Path, required=True, help="Motive CSV: 3 table points, cube top center")
    ap.add_argument("--top-sample", type=int, help="Explicit Motive Sample # for the top center (4 or later)")
    ap.add_argument("--record", required=True, help="Matching --record-tcp JSON, or latest")
    args = ap.parse_args()
    ref, fit = load_chain()
    digest = hashlib.sha256(args.target.read_bytes()).hexdigest()
    target = read_target(args.target, ref["cube_side_mm"], top_sample=args.top_sample)
    if digest != hashlib.sha256(args.target.read_bytes()).hexdigest():
        raise ValueError("Probe export changed during reading. Retry with a completed file.")
    feedback = feedback_file(args.record)
    report = compare(target, read_json(feedback), ref, fit)
    report.update(feedback_file=str(feedback), probe_file=str(args.target.resolve()), probe_sha256=digest)
    dest = HAND_EYE.parent/"grasp_checks"/(timestamp()+".json")
    write_json(dest, report)
    print(f"DIAGNOSTIC ONLY. Hand-eye={fit['quality_status']}, configured TCP={ref['elements_tool']}")
    print("Confirm matching static pose and unchanged cube:", feedback)
    print("Motive sample numbers (table x3, top):", target["sample_numbers"])
    print("Target center, OTS XYZ (mm):", np.round(target["center_ots_mm"], 3))
    print("Robot minus target, OTS XYZ (mm):", np.round(report["predicted_minus_target_ots_mm"], 3))
    print("3D={distance_mm:.3f} mm, in-plane={planar_error_mm:.3f} mm, "
          "normal={normal_error_mm:+.3f} mm".format(**report))
    print("Report:", dest)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError) as error:
        sys.exit(f"Check failed: {error}")
