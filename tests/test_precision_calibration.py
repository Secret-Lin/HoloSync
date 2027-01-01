import json
import math
from pathlib import Path
import tempfile
import unittest
from holosync.calibration import change_basis, parse_axis_map
from holosync.calibration_quality import motive_scale
from holosync.ots_calibration import calibrate_capture, register_capture, _prepare
from holosync.ots_capture import CaptureFiles
from holosync.spatial import RigidTransform
from test_ots_calibration import axis_angle, write_jsonl


def fixture(root, unit=1., bad_hold=False, legacy=False):
    world = RigidTransform((.4, -.2, .7), axis_angle((1, 2, 3), .4))
    mount = RigidTransform((.03, .06, -.08), axis_angle((2, 1, -1), .3))
    device = []
    for i in range(10):
        t1 = i*5
        device.append({"type": "sync_result", "device_send": t1,
                       "host_receive": t1+1000.001, "host_send": t1+1000.0012,
                       "device_receive": t1+.0022})
    motive = []
    for hold in range(8):
        b = RigidTransform((.1*math.sin(hold), .2*math.cos(hold), .3),
                           axis_angle((1+hold%3, 2+(hold*2)%5, 1+hold%4), .2+hold*.2))
        a = world.compose(b).compose(mount)
        if bad_hold and hold == 7:
            a = RigidTransform((a.position[0]+.02, *a.position[1:]), a.rotation)
        unity = change_basis(b, [[1,0,0], [0,1,0], [0,0,-1]])
        for j in range(85):
            local = 5+(hold*85+j)*.05
            device.append({"type": "pose", "world_id": "w1", "tracking_valid": True,
                           "local_time": local, "position_unity": unity.position,
                           "rotation_unity_xyzw": unity.rotation,
                           **({} if legacy else {"pose_frame_id": "hl2_spatial_locator", "pose_time_semantics": "target_time"})})
            motive.append({"capture_host_time": local+1000, "frame_number": len(motive),
                           "capture_time_source": "camera_mid_exposure", "rigid_bodies": {"26": {
                               "position_raw": [p/unit for p in a.position], "rotation_xyzw": a.rotation,
                               "tracking_valid": True}}})
    (root/"devices").mkdir()
    (root/"session.json").write_text(json.dumps({"motive_unit_scale_to_m": unit, "motive_axis_map": "x,y,z"}))
    (root/"devices/index.json").write_text(json.dumps({"hl2-test": "test.jsonl"}))
    write_jsonl(root/"devices/test.jsonl", device)
    write_jsonl(root/"motive.jsonl", motive)
    return world, mount


class PrecisionPipelineTests(unittest.TestCase):
    def test_stationary_holds_and_millimetre_input_recover_mount(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            world, mount = fixture(root, unit=.001)
            report = calibrate_capture(root, "hl2-test", 26, mount_id="mount-v1")
            self.assertEqual(report["quality"]["status"], "accepted")
            self.assertEqual(len(report["stationary_holds"]), 8)
            self.assertEqual(report["solver"]["solver_samples"], 6)
            self.assertGreater(report["held_out_residuals"]["paired_samples"], 100)
            actual = RigidTransform(**report["device_from_marker"])
            self.assertLess(math.dist(actual.point((1, 0, 0)), mount.point((1, 0, 0))), 1e-6)
            fresh = register_capture(root, "hl2-test", 26, report["extrinsic_file"], mount_id="mount-v1")
            self.assertEqual(fresh["quality"]["status"], "accepted")
            with self.assertRaisesRegex(ValueError, "mount_id mismatch"):
                register_capture(root, "hl2-test", 26, report["extrinsic_file"], mount_id="remounted")
            with self.assertRaisesRegex(ValueError, "rigid_body_id mismatch"):
                register_capture(root, "hl2-test", 27, report["extrinsic_file"], mount_id="mount-v1")

    def test_bad_held_out_pose_does_not_publish_registration(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            fixture(root, bad_hold=True)
            report = calibrate_capture(root, "hl2-test", 26, mount_id="mount-v1")
            self.assertEqual(report["quality"]["status"], "rejected")
            self.assertIsNone(report["registration_file"])
            self.assertIsNone(report["extrinsic_file"])
            self.assertLess(report["training_residuals"]["translation_rms_m"], 1e-6)
            self.assertGreater(report["held_out_residuals"]["translation_rms_m"], .01)
            self.assertFalse((Path(report["report_file"]).parent/"registration.json").exists())

    def test_motion_with_query_only_time_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            fixture(root, legacy=True)
            report = calibrate_capture(root, "hl2-test", 26, method="motion", mount_id="mount-v1")
            self.assertEqual(report["quality"]["status"], "rejected")
            self.assertTrue(any("query timestamps" in reason for reason in report["quality"]["issues"]))

    def test_axis_and_scale_metadata_cannot_silently_corrupt_coordinates(self):
        with self.assertRaises(ValueError):
            parse_axis_map("x,-x,y")
        self.assertEqual(motive_scale({"natnet_motive_unit_scale_to_m": .001}), .001)
        with self.assertRaises(ValueError):
            motive_scale({"motive_unit_scale_to_m": 1, "motive_natnet_unit_scale_to_m": .001})

    def test_capture_refuses_to_append_to_an_existing_run(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)/"capture"
            files = CaptureFiles(root, {})
            files.close()
            with self.assertRaisesRegex(ValueError, "empty"):
                CaptureFiles(root, {})

    def test_interpolation_does_not_bridge_invalid_tracking(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            fixture(root)
            path = root/"devices/test.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            invalid = next(row for row in rows if row.get("type") == "pose" and row["local_time"] == 6)
            invalid["tracking_valid"] = False
            write_jsonl(path, rows)
            _, pairs, _, _, rejected = _prepare(root, "hl2-test", 26, None, .1, .25, None, None)
            self.assertGreaterEqual(rejected["device_gap_or_tracking_loss"], 2)
            self.assertNotIn(1006., [t for t, _, _ in pairs])


if __name__ == "__main__":
    unittest.main()
