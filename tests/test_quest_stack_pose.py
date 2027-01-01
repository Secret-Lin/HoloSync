"""Synthetic calibration and live-frame replay. No sockets, tracking hardware or RDK."""
import copy
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

from holosync.calibration import change_basis
from holosync.ots_calibration import UNITY_TO_PROTOCOL
from holosync.quest_holds import QuestHolds
from holosync.quest_rgbd import QuestTelemetry
from holosync.quest_stack_pose import QuestStackPose
from holosync.spatial import RigidTransform
from holosync.workcell_registration import calibrate_workcell
from tools.quest_stack_pose import QuestCapture, solve


def transform(xyz, angles):
    return RigidTransform(xyz, Rotation.from_euler("xyz", angles, degrees=True).as_quat())


MOUNT = transform([.042, .071, -.017], [10, 8, 71])
OLD_WORLD = transform([.25, .46, -.7], [0, 21, 0])
NEW_WORLD = transform([-.31, .24, .52], [0, -51, 0])
WORKCELL = transform([.01, -.025, .02], [-90, 0, 0])
MODEL = dict(parent=0, origin=[0, 0, 0], points=[[0, 0, 0], [.05, 0, 0], [0, .04, 0], [0, 0, .1]])
HOST = "192.0.2.63"
IDENTITY = dict(device_id="quest3-test", session_id="first", world_id="A", protocol_version=1)


def station(folder):
    points = [[0, 0, 0], [.38, 0, 0], [0, .41, 0], [0, 0, .22],
              [.1, .2, .1], [.3, .1, .2], [.1, .4, .15]]
    report = calibrate_workcell(dict(schema_version=1, source_frame="workcell_z_up", target_frame="ots_world",
        workcell_handedness="right", ots_handedness="right", workcell_units="m", ots_units="m",
        source_kind="measured_points", measurement_description="Test fixture only, no physical targets",
        independent_validation=True, ots_reference_id="fixture",
        points=[dict(id=f"p{i}", split="fit" if i < 4 else "validation", workcell=p, ots=list(WORKCELL.point(p)))
                for i, p in enumerate(points)]))
    (folder / "station.json").write_text(json.dumps(report))
    return dict(station_id="station01", frame="ots_world", position_units="m",
                world_reference_id="fixture", calibration_id=report["calibration_id"])


def head(eye, t, seq, world="B"):
    unity = change_basis(eye, UNITY_TO_PROTOCOL)
    return dict(IDENTITY, world_id=world, type="pose", sequence=seq, tracking_valid=True,
                local_time=t, query_time=t, pose_frame_id="unity_center_eye", pose_time_semantics="query_time_only",
                position_unity=list(unity.position), rotation_unity_xyzw=list(unity.rotation))


def calibration_capture(folder, layout):
    saved = folder / "recording"
    capture = QuestCapture(saved, dict(kind="quest_stack_capture", quest_host=HOST,
        station_id=layout["station_id"], ots_reference_id="fixture", workcell_calibration_id=layout["calibration_id"],
        workcell_registration_report=str(folder/"station.json"), mount_id="m1", body_name="Quest3"))
    capture.write_device(dict(head(MOUNT, .5, 1, "startup"), tracking_valid=False, source_address=HOST))
    capture.write_device(dict(head(MOUNT, .6, 2, "other"), source_address="192.0.2.65"))
    for i in range(8*80):
        k = i//80
        eye = transform([k*.046, 1.51+k*.009, -.44], [11*k, 18*(k % 3), -15*(k % 4)])
        marker = OLD_WORLD.compose(eye).compose(MOUNT)
        t = 1+i*.05
        capture.write_device(dict(head(eye, t, i+1, "A"), source_address=HOST))
        if i % 60 == 0:
            capture.write_device(dict(IDENTITY, type="sync_result", device_send=t, host_receive=t+100.001,
                                       host_send=t+100.002, device_receive=t+.003, source_address=HOST))
        capture.marker(dict(frame=i, rigid_body_id=4, model_geometry=MODEL,
            pose=dict(position=list(marker.position), rotation=list(marker.rotation)),
            host_receive_perf_s=t+100.008, exposure_perf_s=t+100, exposure_ticks=int((100+t)*1e6),
            marker_error=.0001))
    capture.close()
    return saved


def bind(source, geometry=MODEL, name=b"Quest3", body_id=4):
    source._clock = NS(to_host_time=lambda ticks: ticks / 1e6)
    source._bind([NS(sz_name=name, id_num=body_id, parent_id=geometry["parent"], pos=geometry["origin"],
                     rb_marker_list=[NS(pos=p) for p in geometry["points"]])])


def frame(source, t, i, *, tracked=True, marker_error=.0001, exposure=True):
    eye = transform([t-7., 1.62, -.12], [5, -11, 3])
    pose = NEW_WORLD.compose(eye).compose(MOUNT)
    ticks = int(round((100+t)*1e6))
    body = NS(pos=pose.position, rot=pose.rotation, id_num=4, tracking_valid=tracked, error=marker_error)
    data = NS(prefix_data=NS(frame_number=i), rigid_body_data=NS(rigid_body_list=[body]),
              suffix_data=NS(tracked_models_changed=False, stamp_camera_mid_exposure=ticks if exposure else 0,
                             stamp_transmit=ticks+2000, timestamp=t))
    source._frame(data, 100+t+.005, 100+t+.005)
    return eye


class ActiveWorkcellTests(unittest.TestCase):
    def setUp(self):
        # Stub only the proprietary NatNet connection. Geometry and pose checks run as usual.
        self.enterContext(patch("holosync.rizon_natnet._sdk_client", return_value=Mock()))
        from holosync.world_reference import validate_ots_reference
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.layout = station(self.folder)
        world = dict(mode="ots", frame_id="ots_world", workcell_registration_report="station.json")
        self.ref = validate_ots_reference(world, self.folder)
        (self.folder/"hardware.json").write_text(json.dumps(dict(world_reference=world)))
        cfg = self.folder/"station.local.json"
        cfg.write_text(json.dumps(dict(hardware_config="hardware.json", ots_reference_id="fixture",
                                      workcell_ots_reference_id="fixture")))
        self.enterContext(patch("holosync.station_init.DEFAULT_STATION",cfg))
        self.enterContext(patch("holosync.stack9_camera.configuration",return_value={"world_reference":self.ref}))

    def test_active_workcell_can_solve_and_check_before_defining_sites(self):
        from tools.quest_stack_pose import active_workcell, main
        self.assertEqual(active_workcell(), self.layout)
        session = calibration_capture(self.folder, self.layout)
        flags = ["--active-workcell", "--output", str(self.folder/"out.json")]
        with patch("tools.quest_stack_pose.load_layout", side_effect=AssertionError), redirect_stdout(io.StringIO()):
            self.assertEqual(main(["solve","--session",str(session),*flags]),0)
            self.assertEqual(main(["check","--offline",*flags]),0)

    def test_preview_uses_pinned_mount_without_approving_or_reusing_the_unity_world(self):
        from holosync.quest_stack_preview import PreviewPose
        session = calibration_capture(self.folder, self.layout)
        # Offset only the last held-out orientation of this synthetic capture.
        log = session/"motive.jsonl"
        entries = [json.loads(s) for s in log.read_text().splitlines()]
        for row in entries[-80:]:
            pose = row["rigid_bodies"]["4"]
            pose["rotation_xyzw"] = (Rotation.from_rotvec([.012,0,0]) *
                                     Rotation.from_quat(pose["rotation_xyzw"])).as_quat().tolist()
        log.write_text("".join(json.dumps(r)+"\n" for r in entries))
        with redirect_stdout(io.StringIO()),self.assertRaisesRegex(ValueError,"rotation RMS"):
            solve(session,self.folder/"official.json",self.layout)
        report = next(session.rglob("calibration_report.json"))
        doc = json.loads(report.read_text())
        selection = dict(schema_version=1,kind="quest_sensor_preview",report=str(report),
                         calibration_id=doc["calibration_id"],device_from_marker=doc["device_from_marker"])
        path = self.folder/"preview.json"
        path.write_text(json.dumps(selection))
        pose = PreviewPose(path,self.layout)
        np.testing.assert_allclose(pose._marker_from_device.inverse().position,MOUNT.position,atol=1e-7)
        self.assertEqual(pose.device_id,IDENTITY["device_id"])
        self.assertFalse((self.folder/"official.json").exists())
        with self.assertRaises(ValueError):
            QuestStackPose(path,self.layout)
        with self.assertRaisesRegex(ValueError,"workcell"):
            PreviewPose(path,dict(self.layout,world_reference_id="old"))
        selection["device_from_marker"]["position"][0] += .01
        path.write_text(json.dumps(selection))
        with self.assertRaisesRegex(ValueError,"Candidate"):
            PreviewPose(path,self.layout)

    def test_world_change_and_camera_mismatch_rejected_before_capture(self):
        from tools.quest_stack_pose import active_workcell
        with patch.dict(self.ref, calibration_id="old"):
            with self.assertRaisesRegex(ValueError,"camera workcell"):
                active_workcell()
        path = self.folder/"station.local.json"
        path.write_text(json.dumps(dict(hardware_config="hardware.json", ots_reference_id="old",
                                        workcell_ots_reference_id="fixture")))
        with self.assertRaisesRegex(ValueError,"world revisions"):
            active_workcell()

    def test_recalibration_between_recording_and_solving_preserves_existing_mount(self):
        from tools.quest_stack_pose import main
        out = self.folder/"out.json"
        out.write_text("previous")
        with patch("tools.quest_stack_pose.active_workcell",
                   side_effect=[self.layout,dict(self.layout,calibration_id="new")]), \
                patch("tools.quest_stack_pose.capture",return_value=self.folder), \
                patch("tools.quest_stack_pose.solve") as solver, patch("sys.stderr",io.StringIO()):
            self.assertEqual(main(["calibrate","--active-workcell","--bind","192.0.2.1",
                                   "--quest-host",HOST,"--body-name","Quest3","--mount-id","m1",
                                   "--output",str(out)]),1)
            solver.assert_not_called()
        self.assertEqual(out.read_text(),"previous")


class GuidedQuestTests(unittest.TestCase):
    def test_legacy_command_uses_pose_count_and_cancellation_skips_solver(self):
        from tools.quest_stack_pose import main
        command = ["calibrate", "--active-workcell", "--bind", "192.0.2.1", "--quest-host", HOST,
                   "--body-name", "Quest3", "--mount-id", "m1", "--seconds", "100"]
        with patch("tools.quest_stack_pose.active_workcell", return_value={}), \
                patch("tools.quest_stack_pose.capture", side_effect=KeyboardInterrupt) as record, \
                patch("tools.quest_stack_pose.solve") as solver, redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(command), 130)
            self.assertIn("Ignoring legacy --seconds", output.getvalue())
            self.assertEqual(record.call_args.args[0].poses, 12)
            solver.assert_not_called()
            with patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
                main(command + ["--poses", "7"])
            record.assert_called_once()

    @staticmethod
    def packets(k, start, count=48, rate=60):
        eye = transform([k*.046, 1.51+k*.009, -.44], [11*k, 18*(k % 3), -15*(k % 4)])
        marker = OLD_WORLD.compose(eye).compose(MOUNT)
        eyes, markers = [], []
        for i in range(count):
            t = start + i/rate
            eyes.append(dict(head(eye, t, int(start)*100+i+1, "A"), source_address=HOST))
            if i in (0, 15, 30):
                eyes.append(dict(IDENTITY, type="sync_result", device_send=t, host_receive=t+100.001,
                                 host_send=t+100.002, device_receive=t+.003, source_address=HOST))
            markers.append(dict(frame=int(start)*100+i, rigid_body_id=4, model_geometry=MODEL,
                pose=dict(position=list(marker.position), rotation=list(marker.rotation)),
                host_receive_perf_s=t+100.008, exposure_perf_s=t+100, exposure_ticks=int((100+t)*1e6),
                marker_error=.0001))
        return eyes, markers

    def test_count_driven_capture_sound_after_write_and_replay_only_saved_holds(self):
        from tools.quest_stack_pose import capture
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            layout = station(folder)
            ref = dict(calibration_id=layout["calibration_id"], workcell_registration_report=str(folder/"station.json"))
            args = NS(output=folder/"binding.json", quest_host=HOST, body_name="Quest3", port=42123,
                      bind="192.0.2.1", rigid_body_id=4, mount_id="m1", poses=8)
            receiver = Mock(error=None)
            source = Mock()
            # The first orientation is held again much later. Each hold is too
            # short for the legacy timer, and the full run exceeds its 100 s.
            turns = iter(enumerate([0, 0, 1, 2, 3, 4, 5, 6, 7]))
            def tick():
                i, k = next(turns)
                files = udp.call_args.args[0]
                eyes, markers = self.packets(k, 1+i*25)
                for row in eyes:
                    files.write_device(row)
                files.write_device(eyes[-1])  # Retransmitted packet
                for row in markers:
                    files.marker(row)
                source.history.return_value = markers
                return markers[-1]["host_receive_perf_s"]

            signals = []
            def tone(hz, duration):
                files = udp.call_args.args[0]
                records = (files.root/"confirmed_holds.jsonl").read_text().splitlines()
                signals.append((len(records), files.motive.closed, hz))

            with patch("holosync.stack9_camera.configuration", return_value=dict(world_reference=ref)), \
                    patch("tools.quest_stack_pose.DeviceUdpReceiver", return_value=receiver) as udp, \
                    patch("tools.quest_stack_pose.QuestNatNet") as natnet, \
                    patch("tools.quest_stack_pose.time", NS(perf_counter=tick, sleep=lambda _: None)), \
                    patch.dict("sys.modules", winsound=NS(Beep=tone)), redirect_stdout(io.StringIO()):
                natnet.return_value.__enter__.return_value = source
                saved = capture(args, layout)
                solve(saved, args.output, layout)
            self.assertEqual(signals, [(i, False, 1100) for i in range(1, 8)] +
                             [(8, True, hz) for hz in (880, 1100, 1320)])
            report = json.loads(next(saved.rglob("calibration_report.json")).read_text())
            marks = [json.loads(row) for row in (saved/"confirmed_holds.jsonl").read_text().splitlines()]
            self.assertEqual(report["stationary_holds"],
                             [{k: m[k] for k in ("start", "end", "samples")} for m in marks])
            self.assertEqual(report["quality"]["status"], "accepted")
            (saved/"confirmed_holds.jsonl").write_text("")
            with self.assertRaisesRegex(ValueError, "only 0 confirmed"):
                solve(saved, args.output, layout)

    def test_wait_for_both_streams_sync_and_stability_then_rearm_on_rotation(self):
        holds = QuestHolds()
        def poll(k, start, mode="", **kwargs):
            eyes, markers = self.packets(k, start, **kwargs)
            if mode == "unsteady":
                markers[-4]["pose"]["position"][1] += .02
            if mode == "shaking":
                eyes[-4]["position_unity"][1] += .02
            if mode == "frozen":
                eyes, _ = self.packets(0, start, **kwargs)
            for row in eyes:
                if mode == "no sync" and row["type"] == "sync_result":
                    continue
                if mode == "bad sync" and row["type"] == "sync_result":
                    row["device_receive"] += .1
                holds.feed(row)
            now = markers[-1]["host_receive_perf_s"]
            if mode == "lost":
                markers = markers[-3:]
            return holds.poll(NS(history=lambda _: markers), now)

        self.assertIsNone(poll(0, 1, "no sync"))
        self.assertIsNone(poll(0, 10, "lost"))
        self.assertIsNone(poll(0, 20, "unsteady"))
        self.assertIsNone(poll(0, 30, "shaking"))
        self.assertIsNone(poll(0, 40, "bad sync"))
        self.assertEqual(poll(0, 50)["number"], 1)
        self.assertIsNone(poll(0, 100))
        self.assertIsNone(poll(1, 105, "frozen"))
        self.assertEqual(poll(1, 110, rate=25)["number"], 2)
        self.assertEqual(poll(0, 130)["number"], 3)
        holds.feed(head(MOUNT, 138, 10000, "recentered"))
        with self.assertRaisesRegex(ValueError, "world changed"):
            poll(0, 140)


class QuestStackPoseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.folder = Path(temp.name)
        cls.layout = station(cls.folder)
        cls.path = cls.folder/"quest.json"
        cls.saved = calibration_capture(cls.folder, cls.layout)
        with redirect_stdout(io.StringIO()):
            cls.spec = solve(cls.saved, cls.path, cls.layout)

    def setUp(self):
        # Feed synthetic NatNet frames without opening the vendor SDK or a network socket.
        self.enterContext(patch("holosync.rizon_natnet._sdk_client", return_value=Mock()))
        self.poses = QuestStackPose(self.path, self.layout)
        self.state = QuestTelemetry(HOST, self.poses.device_id)
        self.source = self.poses.source
        bind(self.source)
        self.assertTrue(self.state.accept_pose(head(RigidTransform(), 1., 1), HOST, 101.005))
        for t in range(2, 8):
            req = dict(IDENTITY, world_id="B", type="sync_request", request_id=str(t), device_send=t)
            reply = self.state.reply(req, HOST, 100+t+.001, 100+t+.002)
            self.assertTrue(self.state.accept_sync(dict(req, type="sync_result", device_receive=t+.003,
                    host_receive=reply["host_receive"], host_send=reply["host_send"]), HOST, 100+t+.004))
        for i, t in enumerate((7., 7.02, 7.04)):
            eye = frame(self.source, t, i)
            self.assertTrue(self.state.accept_pose(head(eye, t, i+2), HOST, 100+t+.005))
        self.now = 107.06
        self.ctx = self.state.context(self.now)

    def resolve(self):
        return self.poses.resolve(self.state, self.ctx, 7.01, 7.03, self.now)

    def test_head_view_without_camera_and_no_stale_view_after_reconnect_or_marker_loss(self):
        matrix,world = self.poses.view(self.state,self.now,106.)
        self.assertEqual(world,"B")
        p = [.2,.4,-.84]
        np.testing.assert_allclose(matrix @ [*p,1],[*NEW_WORLD.point(p),1],atol=1e-8)
        with self.assertRaises(ValueError):
            self.poses.view(self.state,self.now,self.now)
        frame(self.source,7.05,3,tracked=False)
        with self.assertRaises(ValueError):
            self.poses.view(self.state,self.now,106.)

    def test_solver_mount_reused_in_new_world_and_interpolated_in_two_clock_domains(self):
        self.assertEqual(self.spec["rigid_body_id"], 4)
        pose = self.resolve()
        self.assertAlmostEqual(pose.rgb_host_s, 107.01)
        self.assertAlmostEqual(pose.depth_host_s, 107.03)
        self.assertEqual(pose.audit["rgb"]["frames"], [0, 1])
        self.assertEqual(pose.audit["depth"]["frames"], [1, 2])
        self.assertEqual(pose.audit["world_id"], "B")
        self.poses.validate(pose.audit, self.now)
        p = [.2, .4, -.84]
        expected = NEW_WORLD.point(p)
        np.testing.assert_allclose(pose.ots_from_world @ [*p, 1], [*expected, 1], atol=1e-8)
        np.testing.assert_allclose(pose.workcell_from_world @ [*p, 1],
                                   [*WORKCELL.inverse().point(expected), 1], atol=1e-8)
        json.dumps(pose.audit, allow_nan=False)

    def test_no_extrapolation_across_quest_or_motive_time(self):
        with self.assertRaisesRegex(ValueError, "center-eye"):
            self.poses.resolve(self.state, self.ctx, 7.05, 7.03, self.now)
        self.assertTrue(self.state.accept_pose(head(RigidTransform(), 7.055, 5), HOST, 107.059))
        self.ctx = self.state.context(self.now)
        with self.assertRaisesRegex(ValueError, "Motive exposure"):
            self.poses.resolve(self.state, self.ctx, 7.01, 7.05, self.now)
        self.state.fit = None
        with self.assertRaisesRegex(ValueError, "Clock"):
            self.resolve()

    def test_expiration_tracking_loss_and_reacquisition_reject_old_frames(self):
        pose = self.resolve()
        with self.assertRaisesRegex(ValueError, "Stale"):
            self.poses.validate(pose.audit, self.now+.3)
        frame(self.source, 7.05, 3, tracked=False)
        with self.assertRaisesRegex(ValueError, "untracked"):
            self.resolve()
        frame(self.source, 7.055, 4)
        with self.assertRaisesRegex(ValueError, "epoch changed"):
            self.poses.validate(pose.audit, self.now)
        with self.assertRaisesRegex(ValueError, "Motive exposure"):
            self.resolve()

    def test_invalid_marker_fit_or_no_exposure_never_uses_arrival_or_transmit(self):
        frame(self.source, 7.05, 3, marker_error=.004)
        with self.assertRaisesRegex(ValueError, "marker fit"):
            self.resolve()
        frame(self.source, 7.055, 4, exposure=False)
        with self.assertRaisesRegex(ValueError, "mid-exposure"):
            self.resolve()

    def test_strict_live_name_id_and_geometry_allow_reordering(self):
        for kwargs in (dict(name=b"Rizon4_EE"), dict(body_id=2),
                       dict(geometry=dict(MODEL, origin=[0, .0001, 0]))):
            source = QuestStackPose(self.path, self.layout).source
            bind(source, **kwargs)
            self.assertIsNone(source._bound)
        bind(self.source, dict(MODEL, points=list(reversed(MODEL["points"]))))
        self.assertIsNotNone(self.source._bound)
        with self.assertRaises(ValueError):
            self.resolve()

    def test_mount_quality_and_world_revision_required(self):
        with self.assertRaisesRegex(ValueError, "revision"):
            QuestStackPose(self.path, dict(self.layout, world_reference_id="new"))
        changed = copy.deepcopy(self.spec)
        mount = json.loads((self.folder / changed["extrinsic"]).read_text())
        mount["quality"]["status"] = "rejected"
        changed["extrinsic"] = "bad.json"
        (self.folder / "bad.json").write_text(json.dumps(mount))
        bad = self.folder / "invalid.json"
        bad.write_text(json.dumps(changed))
        with self.assertRaisesRegex(ValueError, "quality-accepted"):
            QuestStackPose(bad, self.layout)

    def test_mixed_world_capture_does_not_replace_good_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "devices").mkdir()
            (root / "session.json").write_bytes((self.saved / "session.json").read_bytes())
            (root / "devices/index.json").write_text(json.dumps({"quest3-test": "poses.jsonl"}))
            (root / "devices/poses.jsonl").write_text("\n".join(
                json.dumps(head(MOUNT, i, i, w)) for i, w in ((1, "old"), (2, "new"))))
            before = self.path.read_bytes()
            with self.assertRaisesRegex(ValueError, "world changed"):
                solve(root, self.path, self.layout)
            self.assertEqual(before, self.path.read_bytes())

    def test_model_refresh_duplicate_frames_and_delayed_results(self):
        pose = self.resolve()
        frame(self.source, 7.05, 2, tracked=False)
        self.poses.validate(pose.audit, self.now)
        bind(self.source)
        frame(self.source, 7.05, 3)
        with self.assertRaisesRegex(ValueError, "epoch"):
            self.poses.validate(pose.audit, self.now)
        with self.assertRaisesRegex(ValueError, "expired"):
            self.poses.validate(dict(pose.audit, tracking_epoch=self.source.history(self.now)[-1]["tracking_epoch"]),
                                self.now)


if __name__ == "__main__":
    unittest.main()
