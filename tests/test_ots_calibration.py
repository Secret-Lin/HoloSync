import json
import math
from pathlib import Path
import tempfile
import unittest

from holosync.calibration import change_basis, fit_device_clock, parse_axis_map, solve_hand_eye
from holosync.ots_calibration import calibrate_capture, register_capture
from holosync.spatial import RigidTransform


def axis_angle(axis, angle):
    length = math.sqrt(sum(v*v for v in axis))
    s = math.sin(angle/2) / length
    return (axis[0]*s, axis[1]*s, axis[2]*s, math.cos(angle/2))


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")


class ClockAndHandEyeTests(unittest.TestCase):
    def test_axis_mapping_and_clock_drift_fit(self):
        basis = parse_axis_map("x,y,-z")
        mapped = change_basis(RigidTransform((1, 2, 3), axis_angle((0, 1, 0), .4)), basis)
        self.assertEqual(mapped.position, (1.0, 2.0, -3.0))
        slope, offset = 1.00002, 4.25
        samples = []
        for i in range(10):
            device_send = 10.0 + i * 5
            host_receive = slope*device_send + offset + .001
            host_send = host_receive + .0005
            device_receive = (host_send + .001 - offset) / slope
            samples.append({"device_send": device_send, "host_receive": host_receive,
                            "host_send": host_send, "device_receive": device_receive})
        fit = fit_device_clock(samples)
        self.assertAlmostEqual(fit["scale"], slope, places=6)
        self.assertAlmostEqual(fit["offset"], offset, places=3)

    def test_hand_eye_recovers_local_registration_and_mount_extrinsic(self):
        global_from_local = RigidTransform((1.3, -.4, 2.1), axis_angle((1, 2, -1), .7))
        device_from_marker = RigidTransform((.08, -.03, .12), axis_angle((0, 1, 1), -.45))
        pairs = []
        for i in range(128):
            local_from_device = RigidTransform(
                (math.sin(i*.31), .2 + math.cos(i*.13), math.cos(i*.27)),
                axis_angle((1 + i % 3, 2 + i % 4, 1 + (i*2) % 5), i*.17))
            global_from_marker = global_from_local.compose(local_from_device).compose(device_from_marker)
            pairs.append((global_from_marker, local_from_device))
        solved_global, solved_mount, report = solve_hand_eye(pairs)
        for point in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)):
            self.assertLess(math.dist(solved_global.point(point), global_from_local.point(point)), 1e-6)
            self.assertLess(math.dist(solved_mount.point(point), device_from_marker.point(point)), 1e-6)
        self.assertLess(report["translation_rms_m"], 1e-7)
        self.assertLess(report["rotation_rms_deg"], 1e-4)
        self.assertEqual(report["solver_samples"], 128)
        self.assertEqual(report["residual_samples"], 128)
        self.assertEqual(report["solver_method"], "all_samples_multi_reference")

    def test_offline_capture_writes_session_scoped_registration(self):
        world = "world-session-123"
        device_id = "quest-test"
        rigid_body_id = 42
        global_from_local = RigidTransform((-.7, 1.1, 2.4), axis_angle((1, -2, 1), .8))
        device_from_marker = RigidTransform((.05, .09, -.13), axis_angle((0, 1, 1), .35))
        clock_scale, clock_offset = 1.00001, 6.3
        device_rows = []
        for i in range(12):
            device_send = 10 + i * 4
            host_receive = clock_scale*device_send + clock_offset + .001
            host_send = host_receive + .0005
            device_receive = (host_send + .001-clock_offset)/clock_scale
            device_rows.append({"type": "sync_result", "device_id": device_id,
                "device_send": device_send, "host_receive": host_receive,
                "host_send": host_send, "device_receive": device_receive})
        motive_rows = []
        host_times = [20 + i*.05 for i in range(80)]
        for i, host_time in enumerate(host_times):
            local_time = (host_time-clock_offset)/clock_scale
            local_from_device = RigidTransform(
                (math.sin(i*.19), .8 + math.cos(i*.11), math.cos(i*.23)),
                axis_angle((1 + i % 3, 1 + i % 4, 2 + (i*2) % 5), i*.12))
            global_from_marker = global_from_local.compose(local_from_device).compose(device_from_marker)
            unity_pose = change_basis(local_from_device, [[1,0,0],[0,1,0],[0,0,-1]])
            device_rows.append({"type": "pose", "device_id": device_id, "world_id": world,
                "pose_frame_id": "test_head", "pose_time_semantics": "target_time",
                "local_time": local_time, "tracking_valid": True,
                "position_unity": unity_pose.position, "rotation_unity_xyzw": unity_pose.rotation})
            motive_rows.append({"type": "motive_frame", "capture_host_time": host_time,
                "capture_time_source": "camera_mid_exposure", "rigid_bodies": {
                    str(rigid_body_id): {"position_raw": global_from_marker.position,
                        "rotation_xyzw": global_from_marker.rotation, "tracking_valid": True}}})
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/"session.json").write_text(json.dumps({"motive_axis_map": "x,y,z",
                "motive_natnet_unit_scale_to_m": 1.0}), encoding="utf-8")
            (root/"devices"/"index.json").parent.mkdir(parents=True)
            (root/"devices"/"index.json").write_text(json.dumps({device_id: "device.jsonl"}), encoding="utf-8")
            write_jsonl(root/"devices"/"device.jsonl", device_rows)
            write_jsonl(root/"motive.jsonl", motive_rows)
            result = calibrate_capture(root, device_id, rigid_body_id, valid_hours=1, method="motion", mount_id="test-mount")
            self.assertEqual(result["result"], "FIT_ONLY_NOT_PHYSICALLY_VALIDATED")
            registration = json.loads(Path(result["registration_file"]).read_text(encoding="utf-8"))
            self.assertEqual(registration["local_world_id"], world)
            actual = RigidTransform(registration["global_from_local"]["position"],
                                    registration["global_from_local"]["rotation"])
            for point in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)):
                self.assertLess(math.dist(actual.point(point), global_from_local.point(point)), 1e-5)

    def test_saved_mount_extrinsic_registers_a_new_world_after_restart(self):
        world = "new-world-after-restart"
        device_id = "hl2-test"
        rigid_body_id = 7
        global_from_local = RigidTransform((3.1, -.8, .6), axis_angle((1, 1, 2), -.65))
        device_from_marker = RigidTransform((.04, -.06, .11), axis_angle((1, 0, 1), .25))
        scale, offset = .99999, 2.75
        device_rows, motive_rows = [], []
        for i in range(8):
            t1 = 5 + i*3
            t2 = scale*t1 + offset + .001
            t3 = t2 + .0005
            t4 = (t3 + .001-offset)/scale
            device_rows.append({"type": "sync_result", "device_id": device_id,
                "device_send": t1, "host_receive": t2, "host_send": t3, "device_receive": t4})
        for i in range(120):
            host_time = 20 + i*.04
            local_time = (host_time-offset)/scale
            local_from_device = RigidTransform(
                (.15, .6, .3), axis_angle((1, 2, 3), .3))
            global_from_marker = global_from_local.compose(local_from_device).compose(device_from_marker)
            unity_pose = change_basis(local_from_device, [[1,0,0],[0,1,0],[0,0,-1]])
            device_rows.append({"type": "pose", "device_id": device_id, "world_id": world,
                "local_time": local_time, "tracking_valid": True,
                "position_unity": unity_pose.position, "rotation_unity_xyzw": unity_pose.rotation})
            motive_rows.append({"type": "motive_frame", "capture_host_time": host_time,
                "capture_time_source": "camera_mid_exposure", "rigid_bodies": {
                    str(rigid_body_id): {"position_raw": global_from_marker.position,
                        "rotation_xyzw": global_from_marker.rotation, "tracking_valid": True}}})
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/"session.json").write_text(json.dumps({"motive_axis_map": "x,y,z",
                "motive_natnet_unit_scale_to_m": 1.0}), encoding="utf-8")
            (root/"devices").mkdir()
            (root/"devices"/"index.json").write_text(json.dumps({device_id: "device.jsonl"}), encoding="utf-8")
            write_jsonl(root/"devices"/"device.jsonl", device_rows)
            write_jsonl(root/"motive.jsonl", motive_rows)
            extrinsic_path = root/"saved-device-extrinsic.json"
            extrinsic_path.write_text(json.dumps({"schema_version": 1, "units": "m", "frame_convention": "protocol_rh",
                "device_id": device_id, "rigid_body_id": rigid_body_id, "pose_frame_id": "unity_center_eye",
                "motive_axis_map": "x,y,z", "motive_unit_scale_to_m": 1., "mount_id": "test-mount",
                "calibration_id": "test-calibration", "quality": {"status": "accepted"},
                "device_from_marker": {"position": device_from_marker.position,
                                       "rotation": device_from_marker.rotation}}), encoding="utf-8")
            report = register_capture(root, device_id, rigid_body_id, extrinsic_path, mount_id="test-mount")
            registration = json.loads(Path(report["registration_file"]).read_text(encoding="utf-8"))
            self.assertEqual(registration["local_world_id"], world)
            actual = RigidTransform(registration["global_from_local"]["position"],
                                    registration["global_from_local"]["rotation"])
            for point in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)):
                self.assertLess(math.dist(actual.point(point), global_from_local.point(point)), 1e-5)


if __name__ == "__main__":
    unittest.main()
