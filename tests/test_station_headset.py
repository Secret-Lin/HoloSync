import json
import tempfile
import unittest
from pathlib import Path

from holosync.station_headset import apply_headset_capture, check_headset
from test_precision_calibration import fixture


class HeadsetStationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.ref = "room-calibration-v3"
        self.spec = {"device_id": "hl2-test", "pose_frame_id": "hl2_spatial_locator",
                     "rigid_body_id": 26, "mount_id": "mount-v1",
                     "extrinsic": "mount.json", "registration": "registration.json",
                     "registration_ots_reference_id": self.ref}
        common = {"schema_version": 1, "units": "m", "device_id": "hl2-test", "rigid_body_id": 26,
                  "mount_id": "mount-v1", "pose_frame_id": "hl2_spatial_locator",
                  "motive_axis_map": "x,y,z", "motive_unit_scale_to_m": 1., "calibration_id": "fit-1"}
        pose = {"position": [0., 0., 0.], "rotation": [0., 0., 0., 1.]}
        self.mount = {**common, "frame_convention": "protocol_rh", "quality": {"status": "accepted"},
                      "device_from_marker": pose, "local_world_id": "old-mount-solve-world"}
        self.reg = {**common, "source": "calibrated", "quality_status": "accepted", "frame_id": "ots_world",
                    "local_world_id": "running-world", "expires_unix_seconds": 110, "global_from_local": pose}
        self.write("mount.json", self.mount)
        self.write("registration.json", self.reg)

    def write(self, file, data):
        (self.root / file).write_text(json.dumps(data), encoding="utf8")

    def check(self, world="running-world", now=100):
        return check_headset(self.spec, self.root, ots_reference_id=self.ref, current_world_id=world, now=now)

    def test_session_requires_current_world_and_accepts_older_mount(self):
        self.assertEqual(self.check()["session_status"], "ready")
        self.assertEqual(self.check(world=None)["session_status"], "needs_world")
        self.assertEqual(self.check(world="after-recenter")["session_status"], "needs_registration")
        self.assertEqual(self.check(now=110)["session_status"], "needs_registration")
        self.assertEqual(self.check(now=110)["mount_status"], "ready")
        self.ref = "different-ground-plane"
        self.assertEqual(self.check()["session_status"], "needs_registration")
        self.assertEqual(self.check()["mount_status"], "ready")

    def test_rejects_malformed_and_mismatched_artifacts(self):
        for change in ({"quality": {"status": "rejected"}}, {"mount_id": "changed"}, {"device_id": "other"},
                       {"pose_frame_id": "unity_center_eye"}, {"motive_unit_scale_to_m": .001},
                       {"frame_convention": "unity"}, {"motive_axis_map": "x,z,y"},
                       {"device_from_marker": {"position": [0, 0, 0], "rotation": [0, 0, 0, 10]}}):
            with self.subTest(change=change):
                self.write("mount.json", {**self.mount, **change})
                self.assertEqual(self.check()["mount_status"], "needs_calibration")
        self.write("mount.json", self.mount)
        for change in ({"calibration_id": "other"}, {"source": "synthetic"}, {"device_id": "other"},
                       {"mount_id": "other"}, {"rigid_body_id": 27}, {"quality_status": "rejected"},
                       {"ots_reference_id": "different-ground-plane"},
                       {"global_from_local": {"rotation": [0, 0, 0, 1], "position": [0, False, 0]}}):
            with self.subTest(change=change):
                self.write("registration.json", {**self.reg, **change})
                self.assertEqual(self.check()["session_status"], "needs_registration")
        self.write("registration.json", self.reg)
        self.spec["registration_sha256"] = "wrong"
        self.assertEqual(self.check()["session_status"], "needs_registration")

    def test_explicit_capture_solve_then_register_new_world(self):
        self.spec.pop("registration_ots_reference_id")
        fixture(self.root)
        metadata = json.loads((self.root / "session.json").read_text())
        self.write("session.json", {**metadata, "ots_reference_id": self.ref})
        result = apply_headset_capture(self.spec, self.root, ots_reference_id=self.ref, session=self.root,
                                       mode="calibrate")
        self.assertEqual(json.loads((self.root / result["registration"]).read_text())["ots_reference_id"], self.ref)
        self.spec.update(result)
        self.assertEqual(self.check(world=None)["session_status"], "needs_world")
        self.assertEqual(self.check(world="w1")["session_status"], "ready")
        data = self.root / "devices" / "test.jsonl"
        data.write_text(data.read_text().replace('"w1"', '"relocalized"'))
        self.ref = "new-ground-plane"
        self.write("session.json", {**metadata, "ots_reference_id": self.ref})
        result2 = apply_headset_capture(self.spec, self.root, ots_reference_id=self.ref, session=self.root,
                                        mode="register")
        self.assertEqual(result2["extrinsic"], result["extrinsic"])
        self.assertNotEqual(result2["registration"], result["registration"])
        self.spec.update(result2)
        self.assertEqual(self.check(world="w1")["session_status"], "needs_registration")
        self.assertEqual(self.check(world="relocalized")["session_status"], "ready")
        self.assertEqual(json.loads((self.root / result2["registration"]).read_text())["ots_reference_id"], self.ref)

    def test_explicit_capture_rejects_ground_change_and_failed_quality(self):
        fixture(self.root, bad_hold=True)
        metadata = json.loads((self.root / "session.json").read_text())
        self.write("session.json", {**metadata, "ots_reference_id": "other"})
        with self.assertRaisesRegex(ValueError, "another OTS frame"):
            apply_headset_capture(self.spec, self.root, ots_reference_id=self.ref, session=self.root,
                                  mode="calibrate")
        self.write("session.json", {**metadata, "motive_unit_scale_to_m": .001})
        with self.assertRaisesRegex(ValueError, "units differ"):
            apply_headset_capture(self.spec, self.root, ots_reference_id=self.ref, session=self.root,
                                  mode="calibrate")
        self.write("session.json", metadata)
        with self.assertRaisesRegex(ValueError, "CALIBRATION_REJECTED"):
            apply_headset_capture(self.spec, self.root, ots_reference_id=self.ref, session=self.root,
                                  mode="calibrate")
        self.assertFalse(list(self.root.glob("calibration_v2/**/registration.json")))


if __name__ == "__main__":
    unittest.main()
