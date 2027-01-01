import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from holosync.workcell_registration import (
    WorkcellRegistrationError, calibrate_workcell, make_bridge, measurement_template, revalidate_report,
)


class WorkcellRegistrationTests(unittest.TestCase):
    def data(self, source_kind="measured_points", rotation=None):
        # Test fixture only: exercising the declared-measurement branch is not hardware evidence.
        self.rotation = rotation or Rotation.from_euler("xyz", [-73, 19, 31], degrees=True)
        self.translation = np.array([.37, 1.1, -.62])
        fit = [[0, 0, 0], [.5, 0, 0], [0, .4, 0], [0, 0, .3], [.5, .4, .2]]
        validation = [[.1, .2, .1], [.35, .1, .15], [.2, .3, .25]]
        return {
            "schema_version": 1, "source_frame": "workcell_z_up", "target_frame": "ots_world",
            "workcell_handedness": "right", "ots_handedness": "right",
            "workcell_units": "m", "ots_units": "m", "source_kind": source_kind,
            "measurement_description": "Synthetic unit-test fixture; no physical measurements",
            "independent_validation": True,
            "points": [{"id": f"{split}-{i}", "split": split, "workcell": point,
                        "ots": (self.rotation.apply(point) + self.translation).tolist()}
                       for split, values in (("fit", fit), ("validation", validation))
                       for i, point in enumerate(values)],
        }

    def test_arbitrary_transform_direction_on_unused_point(self):
        report = calibrate_workcell(self.data())
        transform = report["ots_from_workcell"]
        point = [.33, .18, .27]
        actual = Rotation.from_quat(transform["rotation"]).apply(point) + transform["position"]
        np.testing.assert_allclose(actual, self.rotation.apply(point) + self.translation, atol=1e-12)
        self.assertEqual(report["quality_status"], "accepted")
        self.assertLess(report["validation"]["max_mm"], 1e-9)
        self.assertFalse(report["scale_fitted"])
        self.assertFalse(report["physical_accuracy_independently_certified"])

    def test_right_handed_z_up_to_y_up_is_rotation_not_reflection(self):
        report = calibrate_workcell(self.data(rotation=Rotation.from_euler("x", -90, degrees=True)))
        actual = Rotation.from_quat(report["ots_from_workcell"]["rotation"])
        np.testing.assert_allclose(actual.apply([0, 0, 1]), [0, 1, 0], atol=1e-12)
        np.testing.assert_allclose(actual.apply([0, 1, 0]), [0, 0, -1], atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(actual.as_matrix()), 1)

    def test_validation_error_cannot_be_fitted_away(self):
        payload = self.data()
        expected = calibrate_workcell(payload)["ots_from_workcell"]
        for point in payload["points"]:
            if point["split"] == "validation":
                point["ots"][0] += .03
        report = calibrate_workcell(payload)
        self.assertEqual(report["quality_status"], "rejected")
        self.assertEqual(report["ots_from_workcell"], expected)
        self.assertAlmostEqual(report["validation"]["rms_mm"], 30)
        with self.assertRaisesRegex(WorkcellRegistrationError, "only accepted"):
            make_bridge(report, session_id="session-a", expires_unix_seconds=2000, now=1000)

    def test_explicit_mm_units_for_either_or_both_frames(self):
        for fields in (("workcell",), ("ots",), ("workcell", "ots")):
            payload = self.data()
            for field in fields:
                payload[field + "_units"] = "mm"
                for point in payload["points"]:
                    point[field] = [v * 1000 for v in point[field]]
            with self.subTest(fields=fields):
                report = calibrate_workcell(payload)
                self.assertEqual(report["quality_status"], "accepted")
                np.testing.assert_allclose(report["ots_from_workcell"]["position"], self.translation, atol=1e-12)

    def test_wrong_or_missing_units_do_not_get_silently_scaled(self):
        for units in ("mm", None, "cm"):
            payload = self.data()
            if units is None:
                del payload["workcell_units"]
            else:
                payload["workcell_units"] = units
            with self.subTest(units=units), self.assertRaises(WorkcellRegistrationError):
                calibrate_workcell(payload)
        payload = self.data()
        for point in payload["points"]:
            point["ots"] = (np.array(point["ots"]) * 1.2).tolist()
        with self.assertRaisesRegex(WorkcellRegistrationError, "not rigid"):
            calibrate_workcell(payload)

    def test_reflection_is_rejected_without_automatic_axis_flip(self):
        payload = self.data()
        for point in payload["points"]:
            point["ots"][0] *= -1
        with self.assertRaisesRegex(WorkcellRegistrationError, "reflection"):
            calibrate_workcell(payload)

    def test_fit_must_be_noncoplanar_and_validation_noncollinear(self):
        for target_split in ("fit", "validation"):
            payload = self.data()
            for i, point in enumerate(payload["points"]):
                if point["split"] == target_split:
                    point["workcell"] = [i * .05, (i % 3) * .1 if target_split == "fit" else 0, 0]
                    point["ots"] = (self.rotation.apply(point["workcell"]) + self.translation).tolist()
            with self.subTest(split=target_split), self.assertRaises(WorkcellRegistrationError):
                calibrate_workcell(payload)

    def test_duplicate_names_and_locations_cannot_inflate_sample_count(self):
        for duplicate in ("id", "workcell", "ots"):
            payload = self.data()
            payload["points"][-1][duplicate] = copy.deepcopy(payload["points"][0][duplicate])
            with self.subTest(duplicate=duplicate), self.assertRaises(WorkcellRegistrationError):
                calibrate_workcell(payload)
        payload = self.data()
        payload["points"].pop()
        with self.assertRaisesRegex(WorkcellRegistrationError, ">=3"):
            calibrate_workcell(payload)

    def test_nonfinite_bool_bad_dimension_and_out_of_bounds_points_rejected(self):
        for point in ([float("nan"), 0, 0], [float("inf"), 0, 0], [True, 0, 0], [0, 0], [0, 30, 0]):
            payload = self.data()
            payload["points"][0]["workcell"] = point
            with self.subTest(point=point), self.assertRaises(WorkcellRegistrationError):
                calibrate_workcell(payload)
        for threshold in (True, float("nan"), 0, -1, None):
            with self.subTest(threshold=threshold), self.assertRaises(WorkcellRegistrationError):
                calibrate_workcell(self.data(), max_rms_mm=threshold)

    def test_frame_handedness_and_validation_declarations_are_mandatory(self):
        for key, value in (("source_frame", "ots_world"), ("target_frame", "raw_motive"),
                           ("workcell_handedness", "left"), ("ots_handedness", None),
                           ("independent_validation", False), ("schema_version", True)):
            payload = self.data()
            payload[key] = value
            with self.subTest(key=key), self.assertRaises(WorkcellRegistrationError):
                calibrate_workcell(payload)
        with self.assertRaises(WorkcellRegistrationError):
            calibrate_workcell(measurement_template())
        payload = self.data()
        payload["points"][0]["split"] = ["fit"]
        with self.assertRaises(WorkcellRegistrationError):
            calibrate_workcell(payload)

    def test_synthetic_input_cannot_be_promoted_by_changing_report_status(self):
        report = calibrate_workcell(self.data("synthetic_test"))
        self.assertEqual(report["quality_status"], "synthetic_test_only")
        report["quality_status"] = "accepted"
        report["source_kind"] = "measured_points"
        with self.assertRaisesRegex(WorkcellRegistrationError, "only accepted"):
            make_bridge(report, session_id="task-1", expires_unix_seconds=2000, now=1000)

    def test_revalidation_detects_payload_digest_and_transform_tampering(self):
        for field in ("digest", "point", "position", "rotation", "frame"):
            report = calibrate_workcell(self.data())
            if field == "digest": report["source_sha256"] = "0" * 64
            if field == "point": report["source_measurements"]["points"][0]["ots"][0] += .001
            if field == "position": report["ots_from_workcell"]["position"][0] += .1
            if field == "rotation": report["ots_from_workcell"]["rotation"] = [0, 0, 0, 1]
            if field == "frame": report["target_frame"] = "workcell_z_up"
            with self.subTest(field=field), self.assertRaises(WorkcellRegistrationError):
                revalidate_report(report)

    def test_session_rebind_reuses_offline_transform_and_checks_expiry(self):
        report = calibrate_workcell(self.data())
        a = make_bridge(report, session_id="server-a", expires_unix_seconds=2000, now=1000)
        b = make_bridge(report, session_id="server-b", expires_unix_seconds=3000, now=1000)
        self.assertEqual(a["ots_from_workcell"], b["ots_from_workcell"])
        self.assertEqual(a["calibration_id"], b["calibration_id"])
        self.assertEqual(b["color_sort_session_id"], "server-b")
        self.assertEqual(b["source"], "calibrated")
        for bad_session in (None, "", " a", "a\n", "a" * 257):
            with self.subTest(session=bad_session), self.assertRaises(WorkcellRegistrationError):
                make_bridge(report, session_id=bad_session, expires_unix_seconds=2000, now=1000)
        for expiry in (1000, 900, float("inf"), float("nan"), True):
            with self.subTest(expiry=expiry), self.assertRaises(WorkcellRegistrationError):
                make_bridge(report, session_id="server-a", expires_unix_seconds=expiry, now=1000)

    def test_source_payload_is_preserved_independently_from_caller(self):
        payload = self.data()
        report = calibrate_workcell(payload)
        payload["points"][0]["ots"][0] += 3
        self.assertEqual(revalidate_report(report)["quality_status"], "accepted")

    def test_cli_fit_then_report_rebind_and_no_overwrite(self):
        tool = Path(__file__).resolve().parents[1] / "tools/calibrate_workcell_ots.py"
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            source, report = folder / "points.json", folder / "report.json"
            bridge, bridge2 = folder / "bridge.json", folder / "bridge2.json"
            source.write_text(json.dumps(self.data()), encoding="utf-8")
            command = [sys.executable, str(tool), "--input", str(source), "--output", str(report),
                       "--bridge-output", str(bridge), "--session-id", "backend-1"]
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            original = bridge.read_bytes()
            result = subprocess.run([sys.executable, str(tool), "--report", str(report),
                                     "--bridge-output", str(bridge2), "--session-id", "backend-2"], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(bridge2.read_text())["color_sort_session_id"], "backend-2")
            result = subprocess.run([sys.executable, str(tool), "--report", str(report),
                                     "--bridge-output", str(folder / "wrong.json"), "--session-id", "backend-3",
                                     "--max-rms-mm", "1000"], capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse((folder / "wrong.json").exists())
            self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)
            self.assertEqual(bridge.read_bytes(), original)

    def test_cli_synthetic_or_missing_session_produces_no_bridge(self):
        tool = Path(__file__).resolve().parents[1] / "tools/calibrate_workcell_ots.py"
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            source, report, bridge = folder / "points.json", folder / "report.json", folder / "bridge.json"
            source.write_text(json.dumps(self.data("synthetic_test")), encoding="utf-8")
            command = [sys.executable, str(tool), "--input", str(source), "--output", str(report), "--bridge-output", str(bridge)]
            for extra in ([], ["--session-id", "backend-1"]):
                result = subprocess.run(command + extra, capture_output=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(bridge.exists())


if __name__ == "__main__":
    unittest.main()
