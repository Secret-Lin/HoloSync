"""Offline Stack9 Quest ingress tests with synthetic QCAM/DPT2 and localhost sockets."""
import asyncio
import json
import struct
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from holosync.quest_rgbd import Y_UP_TO_Z_UP
from holosync.quest_stack_pose import QuestStackPose
from holosync.quest_stack_record import QuestRecording
from holosync.spatial import RigidTransform
from tests.test_quest_color_sort import HOST, packet, pose, qmeta
from tools.quest_stack_vision import QuestStackVision, detect_stack_frame, surface_support


class QuestVisionTest(unittest.IsolatedAsyncioTestCase):
    async def start(self, *, mounted=True, recording=None):
        self.rows = []
        self.log = Mock()
        self.poses = Mock(device_id="quest-test")
        self.transform = Y_UP_TO_Z_UP.copy()
        self.transform[:3, 3] = [.1, -.2, .3]

        def resolve(telemetry, context, rgb, depth, received):
            self.assertIs(telemetry, self.vision.telemetry)
            self.assertEqual(context, telemetry.context(received))
            return SimpleNamespace(workcell_from_world=self.transform, rgb_host_s=rgb, depth_host_s=depth,
                                   audit=dict(tracking_epoch=42))

        self.poses.resolve.side_effect = resolve
        self.socket = SimpleNamespace(remote_address=(HOST, 41000))
        self.subscribed = time.perf_counter()
        vision = QuestStackVision(HOST, HOST, self.poses if mounted else None, .03,
            device_connection=lambda device: (self.socket, self.subscribed) if device == "quest-test" else None,
            publish=self.rows.append, recorder=self.log, telemetry_port=0, camera_port=0, recording=recording)
        self.vision = await self.enterAsyncContext(vision)
        _, self.writer = await asyncio.open_connection(*vision.tcp.sockets[0].getsockname())
        self.addAsyncCleanup(self._close)
        await self.until(lambda: vision.camera.writer is not None)
        now = time.perf_counter()
        self.assertTrue(vision.telemetry.accept_pose(pose(1, now), HOST, now))
        vision.telemetry.fit, vision.telemetry.last_sync = {"scale": 1., "offset": 0.}, now

    async def _close(self):
        self.writer.close()
        await self.writer.wait_closed()

    async def until(self, check):
        async with asyncio.timeout(2):
            while not check():
                if self.vision._worker.done():
                    self.vision._worker.result()
                await asyncio.sleep(.005)

    async def send(self, n=1, *, depth=True, meta_changes=None):
        source = packet(n, colors=("red", "green", "blue"), depth=depth)
        t = time.perf_counter()
        meta = dict(qmeta(n, t), camera_pose_space="unity_world",
                    depth_capture_device_time_s=t + .0005 if depth else 0.)
        meta.update(meta_changes or {})
        cmd = json.dumps(meta).encode()
        await asyncio.sleep(.002)
        self.writer.write(struct.pack(">II", len(cmd)+4, 2) + cmd + struct.pack(">II", len(source)+4, 1) + source)
        await self.writer.drain()

    async def test_rgb_only_then_silent_qcam_releases_slot_and_reconnects(self):
        root = self.enterContext(tempfile.TemporaryDirectory())
        rec = self.enterContext(QuestRecording(root))
        await self.start(mounted=False, recording=rec)
        camera = self.vision.camera
        await self.send(223, depth=False, meta_changes={"depth_status":"waiting_for_texture"})
        q = rec.summary["qcam"]
        await self.until(lambda: q["received"] == 1)
        self.assertEqual(q["with_depth_flag"], 0)
        self.assertEqual(q["validated"], 0)
        self.assertEqual(rec.summary["frames_enqueued"], 0)
        self.assertIn("waiting_for_texture", q["last_rejection"])
        camera.last_frame -= camera.idle_s
        await self.until(lambda: camera.writer is None)
        self.assertEqual(q["idle_closes"], 1)
        await self._close()
        _, self.writer = await asyncio.open_connection(*self.vision.tcp.sockets[0].getsockname())
        await self.until(lambda: camera.writer is not None)
        await self.send(224)
        await self.until(lambda: rec.summary["frames_written"] == 1)
        self.assertEqual((q["connections"], q["received"], q["with_depth_flag"], q["validated"]),
                         (2, 2, 1, 1))
        self.assertEqual(self.rows, [])
        self.assertGreaterEqual(rec.summary["peak_frame_queue_ms"], 0.)

    async def test_world_observations_registered_and_revoked_with_ots(self):
        await self.start()
        await self.send()
        await self.until(lambda: self.rows)
        row, = self.rows
        json.dumps(row, allow_nan=False)
        self.assertEqual(row["audit"]["tracking_epoch"], 42)
        self.assertEqual(row["sensor_id"], "quest-rgbd")
        self.assertEqual(row["metadata"]["depth_format"], 3)
        timing = row["timing"]
        self.assertAlmostEqual(timing["rgb_to_tx_ms"],1.,places=3)
        self.assertAlmostEqual(timing["depth_to_tx_ms"],.5,places=3)
        self.assertAlmostEqual(timing["rgb_to_tx_ms"] + timing["tx_to_receive_ms"],
                               (row["received_at_s"]-row["observed_at_s"])*1000,places=3)
        self.assertGreaterEqual(timing["receive_to_fit_ms"],0.)
        self.assertGreaterEqual(timing["fit_ms"],0.)
        self.assertEqual(row["world_id"], "room")
        self.assertEqual(row["session_id"], "app")
        self.assertEqual(row["observed_at_s"], row["rgb_host_s"])
        self.assertAlmostEqual(row["depth_host_s"]-row["rgb_host_s"], .0005, places=6)
        self.assertEqual([d["color"] for d in row["detections"]], ["red", "green", "blue"])
        red = row["detections"][0]
        np.testing.assert_allclose(red["position"], [.1137, .175, .323], atol=.001)
        self.assertGreater(np.linalg.eigvalsh(red["covariance_m2"]).min(), 0)
        info = self.vision.status()
        self.assertTrue(info["active"])
        self.assertEqual(info["workcell_from_world"], self.transform.tolist())
        self.poses.validate.side_effect = ValueError("Marker lost")
        await self.until(lambda: self.rows[-1] is None)
        self.assertFalse(self.vision.status()["active"])
        self.assertIsNone(self.vision.status()["workcell_from_world"])

    async def test_no_calibration_records_quality_but_no_positions(self):
        await self.start(mounted=False)
        await self.send()
        await self.until(lambda: self.vision.status()["count"] == 3)
        record = self.log.write.call_args
        self.assertEqual(record.args, ("quest_rgbd_local_only",))
        self.assertIn("tx_to_receive_ms",record.kwargs["timing"])
        self.assertGreater(record.kwargs["metadata"]["valid_points"], 0)
        for item in record.kwargs["detections"]:
            self.assertEqual(set(item), {"color", "quality"})
        self.assertFalse(self.vision.status()["active"])
        self.assertEqual(self.rows, [])

    async def test_ots_gap_clears_previous_row_even_if_new_image_is_good(self):
        await self.start()
        await self.send()
        await self.until(lambda: self.rows)
        self.poses.resolve.side_effect = ValueError("No bracket")
        await self.send(2)
        await self.until(lambda: self.vision.status().get("sequence") == 2)
        self.assertIsNone(self.rows[-1])
        self.assertEqual(self.vision.status()["reason"], "No bracket")

    async def test_exposure_interpolation_with_real_registration_resolver(self):
        await self.start()
        # Synthetic calibrated mount and NatNet samples. Use the production
        # resolver to verify both timestamps, both coordinate changes and scale.
        poses = self.vision.poses = QuestStackPose.__new__(QuestStackPose)
        poses.spec = dict(device_id="quest-test", calibration_id="static", ots_reference_id="ots",
                          rigid_body_id=6, body_name="Quest")
        poses.device_id = poses.spec["device_id"]
        poses._marker_from_device = RigidTransform([-.04, 0., 0.])
        poses._workcell_from_ots = Y_UP_TO_Z_UP
        poses.source = Mock()
        t = time.perf_counter()
        state = self.vision.telemetry
        state.fit["residual_rms_seconds"] = .001
        await asyncio.sleep(.015)
        rows = []
        for i, stamp in enumerate([t, t+.012]):
            p = pose(2+i, stamp, pose_time_semantics="query_time_only",
                     position_unity=[0., 0., 0.], rotation_unity_xyzw=[0., 0., 0., 1.])
            self.assertTrue(state.accept_pose(p, HOST, stamp))
            rows.append(dict(frame=10+i, tracking_epoch=7, exposure_perf_s=stamp, marker_error=.0001,
                             pose=dict(position=[.14, .30, .20], rotation=[0., 0., 0., 1.])))
        poses.source.history.return_value = rows
        await self.send(meta_changes=dict(capture_device_time_s=t+.008,
                                         depth_capture_device_time_s=t+.004, transmit_device_time_s=t+.012))
        await self.until(lambda: self.rows)
        row, = self.rows
        np.testing.assert_allclose(row["workcell_from_world"], self.transform)
        self.assertEqual(row["audit"]["depth"]["frames"], [10, 11])
        self.assertEqual(row["audit"]["rgb"]["frames"], [10, 11])
        np.testing.assert_allclose(row["detections"][0]["position"], [.1137, .175, .323], atol=.001)

    async def test_sparse_measured_face_supports_only_the_synchronized_rig_observation(self):
        await self.start()
        candidate = dict(object_id="cube-1", color="red", position=[.1137, .175, .323])
        self.vision.fixed_observations = Mock(return_value=[candidate])
        # Preserve a sparse 5x5 grid. It cannot pass the standalone detector's
        # connected-component fit. The other samples are explicitly missing.
        image = bytearray(packet(1))
        raw = np.frombuffer(image, dtype="<u2", offset=image.index(b"DPT2")+200).reshape(172, 200)[::-1]
        raw[43:84, 92:133] = 0
        raw[47:80:8, 96:129:8] = round((2. - .22/.36)*65535/2.)
        with patch(__name__ + ".packet", return_value=image):
            await self.send()
            await self.until(lambda: self.rows)
        row, = self.rows
        self.vision.fixed_observations.assert_called_once_with(row["rgb_host_s"], row["depth_host_s"])
        self.assertEqual(row["detections"], [])
        support, = row["support"]
        self.assertEqual(support["object_id"], "cube-1")
        self.assertEqual(support["samples"], 25)
        self.assertNotIn("position", support)
        self.assertEqual(self.vision.status()["supported"], 1)
        self.assertEqual(self.vision.status()["count"], 0)

    async def test_support_rejects_wrong_color_depth_ambiguity_and_missing_depth(self):
        await self.start()
        context = self.vision.telemetry.context(time.perf_counter())
        stamp = time.perf_counter()
        mount = SimpleNamespace(workcell_from_world=self.transform, depth_host_s=stamp)
        frame, cubes = detect_stack_frame(packet(1), .03, context, stamp, stamp, stamp, stamp, mount)
        candidate = dict(object_id="cube-1", color="red", position=cubes[0]["position"])
        self.assertTrue(surface_support(frame, mount, .03, [candidate]))
        self.assertEqual(surface_support(frame, mount, .03, [dict(candidate, color="blue")]), [])
        self.assertEqual(surface_support(frame, mount, .03,
            [dict(candidate, position=[.1137, .275, .323])]), [])
        self.assertEqual(surface_support(frame, mount, .03,
            [candidate, dict(candidate, object_id="cube-2")]), [])
        frame.depth[:] = 0.
        self.assertEqual(surface_support(frame, mount, .03, [candidate]), [])

    async def test_no_silent_rgb_or_arrival_time_fallback(self):
        await self.start()
        await self.send(depth=False)
        await self.until(lambda: self.vision.status()["dropped"] == 1)
        await self.send(2, meta_changes={"depth_capture_device_time_s": 0.})
        await self.until(lambda: self.vision.status()["dropped"] == 2)
        await self.send(3, meta_changes={"local_world_id": "wrong"})
        await self.until(lambda: self.vision.status()["dropped"] == 3)
        self.vision.telemetry.fit = None
        await self.send(4)
        await self.until(lambda: self.vision.status()["dropped"] == 4)
        self.assertEqual(self.rows, [])
        self.poses.resolve.assert_not_called()

    async def test_resubscription_during_detection_revokes_old_exposure(self):
        await self.start()
        started, finish = threading.Event(), threading.Event()

        def slower(*args):
            started.set()
            finish.wait(1.)
            return detect_stack_frame(*args)

        with patch("tools.quest_stack_vision.detect_stack_frame", side_effect=slower):
            await self.send()
            await self.until(started.is_set)
            self.subscribed = time.perf_counter()
            finish.set()
            await self.until(lambda: self.vision.status()["dropped"] > 0)
        self.assertEqual(self.rows, [])
        self.assertFalse(self.vision.status()["active"])
