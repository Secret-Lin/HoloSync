import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from holosync.rizon_registration import calibrate_rizon, load_registration, measurement_template
from holosync.spatial import RigidTransform
from tools.calibrate_rizon_ots import main


class RizonRegistrationTests(unittest.TestCase):
    def fixture(self, frame="rizon_base"):
        # Synthetic geometry also exercises the declared-measurement reader. No hardware involved.
        data = measurement_template()
        data.update(source_frame=frame, robot_serial="unit-test", tcp_id="probe",
                    controller_frame_description="controller setting recorded at measurement",
                    ots_reference_id="test-room-map1", independent_validation=True,
                    measurement_description="unit test", robot_units="mm")
        rotation = Rotation.from_euler("xyz", [13, 27, 35], degrees=True)
        translation = [.43, -.29, .56]
        positions = [[0, 0, 0], [.3, 0, 0], [0, .2, 0], [0, 0, .12], [.25, .15, .08],
                     [.15, .09, .1], [.19, .04, .01], [.04, .18, .1], [.12, .12, .03]]
        for row, point in zip(data["points"], positions):
            row["robot"] = (np.array(point) * 1000).tolist()
            row["ots"] = (rotation.apply(point) + translation).tolist()
        return data, rotation, translation

    def test_forward_inverse_distinct_frame_and_units(self):
        for source in ("rizon_controller_world", "rizon_base"):
            data, rot, offset = self.fixture(source)
            report = calibrate_rizon(data)
            self.assertEqual(report["source_frame"], source)
            self.assertEqual(report["quality_status"], "accepted")
            point = [.09, -.03, .16]
            world = rot.apply(point) + offset
            np.testing.assert_allclose(RigidTransform(**report["ots_from_robot"]).point(point), world)
            np.testing.assert_allclose(RigidTransform(**report["robot_from_ots"]).point(world), point)

    def test_cli_roundtrip_and_serial_setup_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.json"
            report = Path(tmp) / "result.json"
            self.assertEqual(main(["--template", "--output", str(path)]), 0)
            with self.assertRaises(SystemExit):
                main(["--input", str(path), "--output", str(report)])
            self.assertFalse(report.exists())
            path.write_text(json.dumps(self.fixture()[0]), encoding="utf8")
            self.assertEqual(main(["--input", str(path), "--output", str(report)]), 0)
            self.assertEqual(main(["--check", str(report)]), 0)
            for key in ("robot_serial", "source_frame", "ots_reference_id"):
                with self.assertRaisesRegex(ValueError, key):
                    load_registration(report, **{key: "other"})
            with self.assertRaises(SystemExit):
                main(["--template", "--output", str(report)])
            contents = json.loads(report.read_text())
            contents["robot_from_ots"]["position"][0] += .001
            report.write_text(json.dumps(contents))
            with self.assertRaisesRegex(ValueError, "robot_from_ots"):
                load_registration(report)

    def test_held_out_errors_and_synthetic_cannot_be_loaded(self):
        data, _, _ = self.fixture()
        for source, offset in (("synthetic_test", 0.), ("measured_points", .021)):
            with self.subTest(source=source), tempfile.TemporaryDirectory() as tmp:
                data["source_kind"] = source
                data["points"][-1]["ots"][0] += offset
                report = calibrate_rizon(data)
                self.assertNotEqual(report["quality_status"], "accepted")
                self.assertAlmostEqual(report["validation"]["max_mm"], offset * 1000)
                report["quality_status"] = "accepted"
                file = Path(tmp) / "report.json"
                file.write_text(json.dumps(report))
                with self.assertRaisesRegex(ValueError, "Only an accepted"):
                    load_registration(file)

    def test_no_ambiguous_source_and_required_reference(self):
        for field, value in (("source_frame", "workcell_z_up"), ("tcp_id", " "), ("ots_reference_id", "")):
            data, _, _ = self.fixture()
            data[field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                calibrate_rizon(data)
