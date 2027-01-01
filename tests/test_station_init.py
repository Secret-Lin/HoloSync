import hashlib
import json
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from holosync.color_sort_calibration import calibrate_camera
from holosync.color_sort_hardware import CANDIDATE_STATUS, validate_config
from holosync.spatial import RigidTransform
from holosync.rizon_registration import calibrate_rizon
from holosync.station_init import check_station, create_station, parse_worlds, read_json, station_edit, write_json
from holosync.workcell_registration import calibrate_workcell
from tools.init_station import main


class StationRegistrationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.path = self.base / "station.local.json"
        self.station = create_station(self.path)
        self.hardware_path = self.base / self.station["hardware_config"]

    def cli(self, *args):
        with redirect_stdout(StringIO()) as output, redirect_stderr(StringIO()):
            code = main(["--station", str(self.path), *args])
        return code, output.getvalue()

    def ready(self, fill_worksheets=False):
        config = read_json(self.hardware_path)
        config["cameras"] = config["cameras"][:1]
        config["geometry_measured"] = True
        for i, target in enumerate(config["targets"].values()):
            target.update(center=[.1*i, 0.], surface_z_m=0)
        self.station.update(ots_reference_id="revision1", headsets=[])
        self.station["robot"].update(robot_serial="test-robot", source_frame="rizon_base")
        fields = self.station["measurements"]
        points = [[0,0,.6], [.2,0,.6], [0,.2,.6], [.1,.1,.7], [.14,.13,.61], [.04,.08,.64], [.02,.15,.68]]

        def point_data(filename, first, second):
            data = read_json(self.base / filename)
            data.update(measurement_description="In-memory numerical test", independent_validation=True)
            data["points"] = [{"id": str(i), "split": "fit" if i < 4 else "validation", first: value, second: value}
                              for i, value in enumerate(points)]
            return data

        work = point_data(fields["workcell"], "workcell", "ots")
        work["ots_reference_id"] = "revision1"
        write_json(self.base / "work.json", calibrate_workcell(work))
        config["world_reference"]["workcell_registration_report"] = "work.json"
        robot = point_data(fields["robot"], "robot", "ots")
        robot.update(robot_serial="test-robot", tcp_id="probe", controller_frame_description="fixed for test",
                     ots_reference_id="revision1", source_frame="rizon_base")
        write_json(self.base / self.station["robot"]["registration"], calibrate_rizon(robot))
        camera = config["cameras"][0]
        data = point_data(fields["cameras"][camera["sensor_id"]], "camera", "workcell")
        data["serial"] = "123456"
        if fill_worksheets:
            for filename, measured in ((fields["workcell"], work), (fields["robot"], robot),
                                       (fields["cameras"][camera["sensor_id"]], data)):
                write_json(self.base / filename, measured, replace=True)
        report = calibrate_camera(data)
        write_json(self.base / "camera.json", report)
        camera.update(report["camera_config_patch"])
        camera["calibration"]["report_path"] = "camera.json"
        write_json(self.hardware_path, config, replace=True)
        write_json(self.path, self.station, replace=True)

    def test_template_reports_individual_gaps_and_cannot_overwrite(self):
        before = self.path.read_bytes()
        self.assertEqual(self.cli("--create")[0], 2)
        self.assertEqual(before, self.path.read_bytes())
        result = check_station(self.path)
        self.assertFalse(result["ready"])
        self.assertFalse(result["static_ready"])
        components = {r["component"] for r in result["checks"]}
        self.assertTrue({"workcell", "rizon", "camera/realsense-1", "headset/HL2-A/mount"} <= components)
        self.assertEqual(self.cli()[0], 1)

    def test_reuse_and_rejected_changes_in_individual_registrations(self):
        self.ready()
        self.assertEqual(self.cli("--json")[0], 0)
        result = check_station(self.path)
        self.assertTrue(result["static_ready"] and result["ready"])
        self.assertEqual(result["hardware_config"], str(self.hardware_path))
        self.station["ots_reference_id"] = "new-revision"
        write_json(self.path, self.station, replace=True)
        result = check_station(self.path)
        missing = {r["component"] for r in result["checks"] if r["state"] != "ready"}
        self.assertEqual(missing, {"workcell", "rizon"})
        config = read_json(self.hardware_path)
        config["cameras"][0]["serial"] = "999999"
        write_json(self.hardware_path, config, replace=True)
        self.assertIn("camera/realsense-1", {r["component"] for r in check_station(self.path)["checks"]
                                            if r["state"] != "ready"})

    def test_explicit_candidate_remains_unvalidated_and_pinned_to_its_measurements(self):
        self.ready()
        config = read_json(self.hardware_path)
        camera = config["cameras"][0]
        world = read_json(self.base / "work.json")
        transform = RigidTransform(**world["ots_from_workcell"]).compose(RigidTransform(**camera["T_workcell_camera"]))
        matrix = np.eye(4)
        matrix[:3, 3] = transform.position
        matrix[:3, :3] = Rotation.from_quat(transform.rotation).as_matrix()
        source = self.base / "measured_pose.json"
        write_json(source, {"T_ots_from_depth": matrix.tolist()})
        evidence = {"path": source.name, "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
        formal = self.base / "formal.json"
        write_json(formal, {"sensor_id": camera["sensor_id"], "serial": camera["serial"]})
        report_file = self.base / "candidate.json"
        write_json(report_file, dict(schema_version=1, quality_status=CANDIDATE_STATUS, validated=False,
                   sensor_id=camera["sensor_id"], serial=camera["serial"], source_kind="measured_points",
                   source_frame=camera["camera_frame"], target_frame="ots_world", transform_units="m",
                   workcell_calibration_id=world["calibration_id"], T_ots_from_depth=matrix.tolist(),
                   evidence_files={"pose_measurement": evidence, "formal_check": {
                       "path": formal.name, "sha256": hashlib.sha256(formal.read_bytes()).hexdigest()}}))
        camera["calibration"] = {"quality_status": CANDIDATE_STATUS, "validated": False,
                                 "report_path": report_file.name,
                                 "report_sha256": hashlib.sha256(report_file.read_bytes()).hexdigest()}
        write_json(self.hardware_path, config, replace=True)
        row = next(r for r in check_station(self.path)["checks"] if r["component"].startswith("camera/"))
        self.assertEqual((row["state"], row["quality_status"], row["validated"]), ("ready", CANDIDATE_STATUS, False))
        self.assertEqual(validate_config(config, self.base)["cameras"][0]["calibration"]["report_path"], str(report_file))
        camera["T_workcell_camera"]["position"][1] += .01
        with self.assertRaisesRegex(ValueError, "configured pose"):
            validate_config(config, self.base)
        config = read_json(self.hardware_path)
        config["world_reference"].pop("workcell_registration_report")
        with self.assertRaisesRegex(ValueError, "OTS reference"):
            validate_config(config, self.base)
        config = read_json(self.hardware_path)
        original_report = report_file.read_bytes()
        edited = read_json(report_file)
        edited["T_ots_from_depth"][1][3] += .01
        write_json(report_file, edited, replace=True)
        config["cameras"][0]["calibration"]["report_sha256"] = hashlib.sha256(report_file.read_bytes()).hexdigest()
        with self.assertRaisesRegex(ValueError, "source measurement"):
            validate_config(config, self.base)
        report_file.write_bytes(original_report)
        config = read_json(self.hardware_path)
        source.write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "evidence hash"):
            validate_config(config, self.base, check_reports=False)

    def test_reuse_requires_matching_filled_worksheets_for_each_static_device(self):
        self.ready(fill_worksheets=True)
        self.assertTrue(check_station(self.path)["ready"])
        inputs = self.station["measurements"]
        for file, component in ((inputs["workcell"], "workcell"), (inputs["robot"], "rizon"),
                                (inputs["cameras"]["realsense-1"], "camera/realsense-1")):
            path = self.base / file
            saved = path.read_bytes()
            changed = read_json(path)
            changed["points"][0]["ots" if component != "camera/realsense-1" else "camera"][0] += .01
            write_json(path, changed, replace=True)
            status = check_station(self.path)
            self.assertFalse(status["static_ready"])
            self.assertEqual([r["component"] for r in status["checks"] if r["state"] != "ready"], [component])
            path.write_bytes(saved)
        (self.base / inputs["robot"]).unlink()
        self.assertTrue(check_station(self.path)["ready"])

    def test_live_world_is_separate_and_current_world_argument_is_checked(self):
        self.ready()
        self.station["headsets"] = [{"device_id": "headset-a"}]
        write_json(self.path, self.station, replace=True)
        with patch("holosync.station_headset.check_headset") as mocked:
            mocked.side_effect = lambda *args, current_world_id=None, **kwargs: {
                "mount_status": "ready", "session_status": "ready" if current_world_id == "app1" else "needs_world"}
            result = check_station(self.path)
            self.assertTrue(result["static_ready"])
            self.assertFalse(result["ready"])
            self.assertEqual(result["checks"][-1]["state"], "world_required")
            self.assertTrue(check_station(self.path, current_worlds={"headset-a": "app1"})["ready"])
            self.assertFalse(check_station(self.path, current_worlds={"other": "app1"})["ready"])
        for values in (["a"], ["a="], ["=w"], ["a=w", "a=w2"]):
            with self.assertRaises(ValueError):
                parse_worlds(values)

    def test_failure_and_concurrent_edit_preserve_manifest(self):
        self.station["headsets"] = [{"device_id": "a"}]
        write_json(self.path, self.station, replace=True)
        before = self.path.read_bytes()
        self.assertEqual(self.cli("--headset", "a", "--mode", "register", "--capture", "missing")[0], 2)
        with station_edit(self.path):
            self.assertEqual(self.cli("--create")[0], 2)
        self.assertEqual(before, self.path.read_bytes())

    def test_same_motive_body_cannot_identify_two_headsets(self):
        self.station["headsets"] = [{"device_id": device, "rigid_body_id": 17} for device in ("hl2", "quest")]
        write_json(self.path, self.station, replace=True)
        result = check_station(self.path)
        self.assertFalse(result["static_ready"])
        self.assertTrue(any("Multiple headsets" in r["detail"] for r in result["checks"]))

    def test_completed_capture_never_replaces_a_manifest_edited_during_the_solve(self):
        self.station["headsets"] = [{"device_id": "hl2"}]
        write_json(self.path, self.station, replace=True)

        def editing_solve(*_, **kwargs):
            self.station["ots_reference_id"] = "physically-reset"
            write_json(self.path, self.station, replace=True)
            return {"registration": "generated-but-not-bound"}

        with patch("tools.init_station.apply_headset_capture", side_effect=editing_solve):
            self.assertEqual(self.cli("--headset", "hl2", "--capture", "test", "--mode", "register")[0], 2)
        self.assertNotIn("registration", read_json(self.path)["headsets"][0])
        self.assertEqual(read_json(self.path)["ots_reference_id"], "physically-reset")

    def test_preserve_current_hardware_file_and_unfinished_worksheets(self):
        original = self.hardware_path.read_bytes()
        worksheet = self.base / self.station["measurements"]["workcell"]
        write_json(worksheet, {"user_text": "unfinished"}, replace=True)
        create_station(self.base / "alternate.json")
        self.assertEqual(self.hardware_path.read_bytes(), original)
        self.assertEqual(read_json(worksheet), {"user_text": "unfinished"})
