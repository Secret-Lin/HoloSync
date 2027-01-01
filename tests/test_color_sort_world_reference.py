import copy
import json
from pathlib import Path
import tempfile
import unittest

from holosync.world_reference import validate_ots_reference, project_snapshot_to_ots
from holosync.workcell_registration import calibrate_workcell


class WorldReferenceTests(unittest.TestCase):
    def report(self, source_kind="measured_points"):
        points = [("fit", p) for p in ([0, 0, 0], [.5, 0, 0], [0, .4, 0], [0, 0, .3])]
        points += [("validation", p) for p in ([.1, .1, .1], [.3, .2, .1], [.2, .3, .2])]
        payload = {"schema_version": 1, "source_frame": "workcell_z_up", "target_frame": "ots_world",
                   "workcell_handedness": "right", "ots_handedness": "right", "workcell_units": "m",
                   "ots_units": "m", "source_kind": source_kind, "independent_validation": True,
                   "measurement_description": "Synthetic unit-test fixture; not physical evidence",
                   "points": [{"id": str(i), "split": split, "workcell": p,
                               "ots": [p[0] + 1, p[2] + 2, -p[1] + 3]}
                              for i, (split, p) in enumerate(points)]}
        return calibrate_workcell(payload)

    def snapshot(self):
        return {"frame_id": "workcell_z_up", "tracks": [{"object_id": "cube-1", "position": [.1, .2, .3]}]}

    def test_missing_calibration_does_not_invent_identity(self):
        reference = validate_ots_reference({"mode": "ots", "frame_id": "ots_world",
            "transform_available": True, "ots_from_workcell": {"position": [0, 0, 0], "rotation": [0, 0, 0, 1]}})
        result = project_snapshot_to_ots(self.snapshot(), reference)
        self.assertFalse(result["world_context"]["transform_available"])
        self.assertNotIn("world_position", result["tracks"][0])
        self.assertNotIn("ots_from_workcell", reference)

    def test_measured_report_maps_world_but_preserves_task_geometry(self):
        original = self.snapshot()
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "report.json").write_text(json.dumps(self.report()), encoding="utf-8")
            reference = validate_ots_reference({"mode": "ots", "frame_id": "ots_world",
                "workcell_registration_report": "report.json"}, folder)
        result = project_snapshot_to_ots(original, reference)
        for actual, expected in zip(result["tracks"][0]["world_position"], [1.1, 2.3, 2.8]):
            self.assertAlmostEqual(actual, expected, places=10)
        self.assertEqual(result["tracks"][0]["position"], [.1, .2, .3])
        self.assertEqual(result["task_frame_id"], "workcell_z_up")
        self.assertEqual(result["world_context"]["frame_id"], "ots_world")
        self.assertNotIn("world_position", original["tracks"][0])
        changed = copy.deepcopy(original); changed["frame_id"] = "headset_local_world"
        with self.assertRaisesRegex(ValueError, "Z-up"):
            project_snapshot_to_ots(changed, reference)

    def test_synthetic_or_modified_transform_is_not_an_ots_calibration(self):
        for source in ("synthetic_test", "measured_points"):
            report = self.report(source)
            if source == "measured_points": report["ots_from_workcell"]["position"][0] += .1
            with tempfile.TemporaryDirectory() as folder:
                Path(folder, "report.json").write_text(json.dumps(report), encoding="utf-8")
                with self.assertRaises(ValueError):
                    validate_ots_reference({"mode": "ots", "frame_id": "ots_world",
                        "workcell_registration_report": "report.json"}, folder)

    def test_reference_mode_cannot_be_silently_relabelled(self):
        for value in ({"mode": "headset_local", "frame_id": "ots_world"},
                      {"mode": "ots", "frame_id": "workcell_z_up"}, []):
            with self.assertRaises(ValueError): validate_ots_reference(value)
