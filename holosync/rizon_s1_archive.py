"""Load the reviewed historical base estimate for supervised station01 camera trials."""
from pathlib import Path

import numpy as np

from .rizon_archive_offsets import _read_anchor
from .rizon_tcp import verify_tcp
from .spatial import RigidTransform
from .stack9_scene import placement_seen, single_red_outcome
from .stack9_s1_pick import plan_s1_red
from .station_init import DEFAULT_STATION, read_json
from .workcell_registration import measurement_digest


ROOT = Path(__file__).resolve().parents[1]
PICK_ARCHIVE = ROOT / "artifacts/ots_registration/station01/three_pick"
ORIGINAL = PICK_ARCHIVE.parent / "rizon_handeye/20261207_145817_748515"
AUDIT = ROOT / "artifacts/rizon_archive_audit/fixed_offset.json"
# Freeze the specific base report and the eight reviewed START observations.
# Later captures must not silently change the compensation for this trial.
REPORT_SHA256 = "c4b6d3f5b5c671b0990c085e4bf47f563c7a52326dc5ea55c8f3189c2e1ffa0f"
EVIDENCE_SHA256 = "534d79ed6a273c47e7e5ca55bc708a793ebbef8896e67dfef0dd9e9e662c48a9"


def _reviewed_evidence(layout, audit):
    scores = audit["anchors"]
    trained = scores["chronological"]["train"]
    records = {a["session"]: a for a in scores["anchors"]}
    sites = [s["surface_center_xyz"] for s in layout["sites"] if s["id"] == "S1"]
    if (audit.get("kind") != "offline_historical_tcp_consistency" or len(sites) != 1
            or layout.get("frame") != "ots_world" or layout.get("position_units") != "m"
            or len(trained) != 8 or len(set(trained)) != 8):
        raise ValueError("Expected the reviewed eight-run red-to-S1 correction in OTS metres")
    evidence = dict(station_id=layout["station_id"], world_reference_id=layout["world_reference_id"],
                    calibration_id=layout["calibration_id"], s1_surface_ots_m=sites[0],
                    handeye_sha256=audit["handeye_source"], anchors=[records[k] for k in trained],
                    offset_ots_mm=scores["prior_day_fit_offset_mm"])
    if measurement_digest(evidence) != EVIDENCE_SHA256:
        raise ValueError("Historical START evidence, correction or S1 layout differs from the reviewed trial")
    return evidence


def _corrected_base_from_ots(ots_from_base, offset_ots_mm):
    # p_ots = R * p_base + t + optical_minus_rdk. The inverse subtracts
    # the OTS shift before rotating a camera target into the controller base.
    shift = RigidTransform(np.asarray(offset_ots_mm) / 1000.)
    return shift.compose(ots_from_base).inverse()


def load_s1_candidate(layout):
    """Return (base_from_ots, provenance) for one fixed-orientation red-to-S1 transfer."""
    audit = read_json(AUDIT)
    evidence = _reviewed_evidence(layout, audit)
    station = read_json(DEFAULT_STATION)
    tool = station["robot"]["configured_tcp"]
    registration = read_json(ORIGINAL / "registration.json")
    measured_sha = measurement_digest(read_json(ORIGINAL / "measurements.json"))
    if (measurement_digest(registration) != REPORT_SHA256
            or measured_sha != registration["source_sha256"] or measured_sha != evidence["handeye_sha256"]):
        raise ValueError("Archived base report or flange/marker measurements differ from the reviewed trial")
    if (station["ots_reference_id"] != layout["world_reference_id"]
            or registration["ots_reference_id"] != station["ots_reference_id"]
            or registration["robot_serial"] != tool["robot_serial"]
            or station["robot"].get("robot_serial") not in (None, "", tool["robot_serial"])):
        raise ValueError("Different Rizon serial, tool or OTS world revision")

    verified = [_read_anchor(PICK_ARCHIVE / a["session"], registration, tool, {})
                for a in evidence["anchors"]]
    if verified != evidence["anchors"]:
        raise ValueError("Archived three_pick START does not reproduce the audited pose and correction")
    offset = np.mean([a["offset_mm"] for a in verified], axis=0)
    if not np.allclose(offset, evidence["offset_ots_mm"], rtol=0, atol=1.e-9):
        raise ValueError("Archived START mean differs from the frozen OTS translation")
    pose = _corrected_base_from_ots(RigidTransform(**registration["ots_from_robot"]), offset)
    provenance = dict(scope="one_red_to_S1_layer1", world=station["ots_reference_id"],
                      serial=tool["robot_serial"], tool_id=tool["tool_id"], elements_tool=tool["elements_tool"],
                      original_registration_status=registration["quality_status"],
                      handeye_source_sha256=measured_sha, evidence_sha256=EVIDENCE_SHA256,
                      correction_ots_mm=offset.tolist(), source_count=len(verified),
                      archive_report=str(ORIGINAL/"registration.json"), offset_report=str(AUDIT))
    return pose, provenance


def load_stack_candidate(layout, witness_folder):
    """Reuse the corrected base for the three stacks after a measured live S1 transfer."""
    base, registration = load_s1_candidate(layout)
    robot = read_json(DEFAULT_STATION)["robot"]
    folder = Path(witness_folder)
    step = folder / "move_01_S1_red"
    before = read_json(folder / "preflight.json")
    planned = read_json(step / "planned.json")
    command = read_json(step / "command_result.json")
    camera = read_json(step / "camera_result.json")
    # Absolute archive paths can differ when an intact station directory is copied.
    binding_keys = ("scope", "world", "serial", "tool_id", "elements_tool", "handeye_source_sha256",
                    "evidence_sha256", "correction_ots_mm")
    if (before["task"] != "s1_red_trial" or before["source"] != "live_rgb_multiview"
            or before["preflight_passed"] is not True or before["camera_stable"] is not True
            or any(info[key] != registration[key] for info in (before["registration"], planned["registration"])
                   for key in binding_keys)):
        raise ValueError("S1 evidence must be a live single-block trial with the same world, base correction and tool")
    plan = plan_s1_red(layout, dict(before, status="in_progress"), robot["gripper_geometry"])
    move = planned["move"]
    if (plan["status"] != "ready" or before["plan"]["moves"] != [move]
            or before["observed_at_s"] != planned["observed_at_s"]):
        raise ValueError("S1 recorded source or destination differs from the starting camera scene")
    live_move = plan["moves"][0]
    if (any(move[k] != live_move[k] for k in ("site", "color", "layer", "object_id"))
            or any(not np.allclose(move[k], live_move[k], rtol=0, atol=1.e-9)
                   for k in ("source_center_ots_m", "place_center_ots_m"))):
        raise ValueError("S1 source or goal does not match the live preflight")

    acknowledgments = ["START", "POWER", "OPEN", "STACK_UP", "STACK_ACROSS", "STACK_DOWN", "CLOSE",
                       "STACK_UP", "STACK_ACROSS", "STACK_DOWN", "OPEN", "STACK_UP", "STACK_ACROSS"]
    if (command["start_confirmed"] is not True or command["complete"] is not True
            or command["status"] != "STOP_CONFIRMED" or command["exit_code"] != 0
            or (command["requested_site"], command["layer"]) != ("S1", 1)
            or command["acknowledged"] not in (acknowledgments, ["ENABLE", *acknowledgments])):
        raise ValueError("S1 evidence lacks completed grasp, release and return acknowledgments")
    console = (step / "motion-console.log").read_text(encoding="utf-8-sig")
    if f"Serial number: {registration['serial']}" not in console or "PK FEATURE CAMERA_STACK_V1" not in console:
        raise ValueError("S1 transfer lacks the live camera-stack session for the configured Rizon serial")
    tool = robot["configured_tcp"]
    ref = dict(kind="configured_tcp", position_in_flange=np.asarray(tool["position_mm"]) / 1000.,
               rotation_in_flange=tool["rotation_xyzw"])
    for key in ("pre_T_flange_tcp", "T_flange_tcp"):
        verify_tcp(ref, RigidTransform(**command["reference"][key]))

    after = camera["scene"]
    if (camera["placement_seen"] is not True or not after
            or not before["observed_at_s"] < camera["after_transfer_monotonic_s"] < after["observed_at_s"]
            or not placement_seen(layout, before, after, move)):
        raise ValueError("S1 release lacks a confirmed post-transfer camera observation")
    measured = single_red_outcome(layout, before, after, move)
    saved = camera["red_measurement"]
    if (measured is None or not saved or saved["object_id"] != measured["object_id"]
            or any(np.shape(saved[k]) != np.shape(v) or not np.allclose(saved[k], v, rtol=0, atol=1.e-6)
                   for k, v in measured.items() if k != "object_id")):
        raise ValueError("S1 measured final red center or placement error differs from the fused observations")
    return base, dict(registration, scope="stack9_supervised_experiment",
                      s1_witness=str(folder.resolve()), s1_red_measurement=measured)
