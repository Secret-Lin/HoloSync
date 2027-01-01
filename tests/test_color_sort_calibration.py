import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from holosync.color_sort_calibration import CameraCalibrationError, calibrate_camera, measurement_template
from holosync.spatial import RigidTransform
from tools.capture_color_sort_calibration import extract_optical_point


class ColorSortCameraCalibrationTests(unittest.TestCase):
    def data(self, source_kind="measured_points"):
        # Independent analytic transform: rotation +90 deg about X, then translation.
        self.transform = RigidTransform((.25, -.5, .8), (2**-.5, 0, 0, 2**-.5))
        fit = [[-.2, -.2, .7], [.2, -.2, .7], [-.2, .2, .7], [.1, .1, .95], [.2, .2, .85]]
        val = [[-.15, -.1, .8], [.15, -.1, .85], [0, .15, .9]]
        return {"schema_version": 1, "sensor_id": "camera-a", "serial": "test-serial",
                "source_frame": "realsense_depth_optical", "target_frame": "workcell_z_up",
                "camera_units": "m", "workcell_units": "m", "source_kind": source_kind,
                "measurement_description": "Unit-test synthetic fixture; not a real calibration",
                "independent_validation": True,
                "points": [{"id": f"{split}-{i}", "split": split, "camera": point,
                            "workcell": list(self.transform.point(point))}
                           for split, values in (("fit", fit), ("validation", val))
                           for i, point in enumerate(values)]}

    def test_known_transform_direction_and_independent_validation(self):
        result = calibrate_camera(self.data())
        self.assertEqual(result["quality_status"], "accepted")
        actual = RigidTransform(**result["T_workcell_camera"])
        np.testing.assert_allclose(actual.point([.11, -.07, .87]), self.transform.point([.11, -.07, .87]), atol=1e-12)
        self.assertLess(result["validation"]["max_mm"], 1e-9)
        self.assertFalse(result["scale_fitted"])

    def test_validation_error_is_not_fitted_away(self):
        payload = self.data()
        before = calibrate_camera(payload)["T_workcell_camera"]
        for row in payload["points"]:
            if row["split"] == "validation":
                row["workcell"][0] += .03
        result = calibrate_camera(payload)
        self.assertEqual(result["quality_status"], "rejected")
        self.assertEqual(result["T_workcell_camera"], before)
        self.assertNotIn("camera_config_patch", result)
        self.assertAlmostEqual(result["validation"]["rms_mm"], 30)

    def test_explicit_mm_units_convert_without_scale_fit(self):
        payload = self.data()
        payload["camera_units"] = "mm"
        for row in payload["points"]:
            row["camera"] = [v * 1000 for v in row["camera"]]
        self.assertEqual(calibrate_camera(payload)["quality_status"], "accepted")

    def test_wrong_units_and_missing_units_rejected(self):
        payload = self.data()
        payload["camera_units"] = "mm"
        with self.assertRaises(CameraCalibrationError):
            calibrate_camera(payload)
        del payload["camera_units"]
        with self.assertRaises(CameraCalibrationError):
            calibrate_camera(payload)

    def test_reflection_is_rejected_without_silently_flipping_axis(self):
        payload = self.data()
        for row in payload["points"]:
            row["workcell"][0] *= -1
        with self.assertRaisesRegex(CameraCalibrationError, "reflection"):
            calibrate_camera(payload)

    def test_planar_and_collinear_fit_rejected(self):
        for collinear in (False, True):
            payload = self.data()
            for i, row in enumerate(payload["points"]):
                if row["split"] == "fit":
                    row["camera"][2] = .8
                    if collinear:
                        row["camera"] = [i * .1, 0, .8]
                    row["workcell"] = list(self.transform.point(row["camera"]))
            with self.assertRaises(CameraCalibrationError):
                calibrate_camera(payload)

    def test_validation_requires_separate_targets_and_three_points(self):
        payload = self.data()
        payload["points"][-1] = {**copy.deepcopy(payload["points"][0]), "id": "duplicate-location", "split": "validation"}
        with self.assertRaisesRegex(CameraCalibrationError, "duplicate target"):
            calibrate_camera(payload)
        payload = self.data()
        payload["points"].pop()
        with self.assertRaises(CameraCalibrationError):
            calibrate_camera(payload)

    def test_wrong_frame_no_independence_and_nonfinite_rejected(self):
        for key, value in (("target_frame", "ots_world"), ("source_frame", "color_optical"),
                           ("independent_validation", False)):
            payload = self.data()
            payload[key] = value
            with self.assertRaises(CameraCalibrationError):
                calibrate_camera(payload)
        payload = self.data()
        payload["points"][0]["camera"][0] = float("nan")
        with self.assertRaises(CameraCalibrationError):
            calibrate_camera(payload)

    def test_synthetic_input_never_yields_deployable_patch(self):
        result = calibrate_camera(self.data("synthetic_test"))
        self.assertEqual(result["quality_status"], "synthetic_test_only")
        self.assertTrue(result["numerical_checks_passed"])
        self.assertNotIn("camera_config_patch", result)

    def test_incomplete_template_cannot_be_accepted(self):
        with self.assertRaises(CameraCalibrationError):
            calibrate_camera(measurement_template())

    def test_cli_report_path_and_no_overwrite(self):
        tool = Path(__file__).resolve().parents[1] / "tools/calibrate_color_sort_camera.py"
        with tempfile.TemporaryDirectory() as folder:
            source, output = Path(folder) / "input.json", Path(folder) / "report.json"
            source.write_text(json.dumps(self.data()), encoding="utf-8")
            command = [sys.executable, str(tool), "--input", str(source), "--output", str(output)]
            completed = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            result = json.loads(output.read_text())
            self.assertEqual(result["camera_config_patch"]["calibration"]["report_path"], str(output.resolve()))
            original = output.read_bytes()
            self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)
            self.assertEqual(output.read_bytes(), original)

    def test_optical_point_extraction_preserves_exact_center_without_averaging(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "frame.npz"
            points = np.zeros((5, 5, 3), dtype=float)
            points[:, :, 2] = .8
            points[2, 2] = [.012, -.034, .801]
            np.savez(path, source_frame="realsense_depth_optical", serial="12345",
                     depth_m=points[:, :, 2], points_depth_optical_m=points)
            result = extract_optical_point(path, 2, 2)
            self.assertEqual(result["camera"], [.012, -.034, .801])
            self.assertTrue(result["workcell_coordinate_required"])
            self.assertEqual(result["source_frame"], "realsense_depth_optical")

    def test_optical_point_extraction_rejects_holes_edges_and_color_frame(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "frame.npz"
            for condition in ("hole", "edge", "wrong_frame", "outside"):
                points = np.zeros((5, 5, 3), dtype=float)
                points[:, :, 2] = .8
                if condition == "hole": points[1, 1, 2] = np.nan
                if condition == "edge": points[1, 1, 2] = .9
                np.savez(path, source_frame="color_optical" if condition == "wrong_frame" else "realsense_depth_optical",
                         serial="12345", depth_m=points[:, :, 2], points_depth_optical_m=points)
                with self.subTest(condition=condition), self.assertRaises(ValueError):
                    extract_optical_point(path, 0 if condition == "outside" else 2, 2)


if __name__ == "__main__":
    unittest.main()
