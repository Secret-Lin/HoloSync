"""Synthetic SDK frames only. Never open a RealSense device or start a controller."""
import json
from pathlib import Path
import tempfile
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from holosync.camera_worker import _worker
from holosync.color_sort_hardware import ClockDiscontinuityError, RealSenseCamera
from holosync.parallel_depth import DepthProjector, ParallelDepth


def intrinsics(w, h, f=5., cx=0., cy=0.):
    return dict(width=w, height=h, fx=f, fy=f, ppx=cx, ppy=cy, coeffs=[0.]*5, model="pinhole")


def calibration():
    return dict(sdk_depth_intrinsics=intrinsics(3, 2), sdk_color_intrinsics=intrinsics(3, 2),
                depth_to_color_rotation=np.eye(3).tolist(), depth_to_color_translation_m=[0., 0., 0.],
                depth_units_m=.001)


class ProjectorTests(unittest.TestCase):
    def test_holes_saturation_repeated_pixel_and_changed_calibration(self):
        raw = np.array([[1000, 700, 800], [0, 65535, 500]], dtype=np.uint16)
        p = DepthProjector()
        meta = calibration()
        first = p.project(raw, meta)
        self.assertEqual(first.dtype, np.float32)
        np.testing.assert_allclose(first, [[1., .7, .8], [np.nan, np.nan, .5]])
        # Three depths now address the same pixel. Only the nearest survives.
        meta["sdk_color_intrinsics"] = intrinsics(8, 6, .5, 2., 3.)
        meta["depth_units_m"] = .002
        second = p.project(raw, meta)
        self.assertEqual(second.shape, (6, 8))
        self.assertEqual(np.isfinite(second).sum(), 1)
        self.assertAlmostEqual(second[3, 2], 1.)
        np.testing.assert_allclose(first, [[1., .7, .8], [np.nan, np.nan, .5]])

    def test_real_extrinsic_direction_color_z_and_out_of_view(self):
        meta = calibration()
        meta.update(sdk_color_intrinsics=intrinsics(12, 8, 8., 5., 2.),
                    depth_to_color_rotation=[[.8, 0., -.6], [0., 1., 0.], [.6, 0., .8]],
                    depth_to_color_translation_m=[.02, .1, .01])
        raw = np.array([[1000, 0, 0], [0, 0, 1000]], dtype=np.uint16)
        # (0,0,1) maps outside. (.4,.2,1) -> (-.26,.3,1.05) -> (3.02,4.29).
        result = DepthProjector().project(raw, meta)
        self.assertAlmostEqual(result[4, 3], 1.05, places=6)
        self.assertEqual(np.isfinite(result).sum(), 1)
        meta["depth_to_color_translation_m"][2] = -2.
        self.assertFalse(np.isfinite(DepthProjector().project(raw, meta)).any())

    def test_invalid_profiles_are_unusable_as_depth(self):
        for key, value in (("depth_units_m", -1.), ("depth_to_color_rotation", np.zeros((3, 3))),
                           ("sdk_depth_intrinsics", dict(intrinsics(3, 2), coeffs=[.2, 0, 0, 0, 0])),
                           ("sdk_color_intrinsics", intrinsics(3, 2, 0.))):
            with self.subTest(key=key), self.assertRaises(ValueError):
                DepthProjector().project(np.ones((2, 3), np.uint16), {**calibration(), key: value})


def fake_camera():
    def sdk_frame(k, number, stamp, data):
        frame = Mock()
        frame.get_frame_number.return_value = number
        frame.get_frame_timestamp_domain.return_value = "global"
        frame.get_timestamp.return_value = stamp
        frame.get_data.return_value = data
        frame.profile.as_video_stream_profile.return_value.intrinsics = SimpleNamespace(**k)
        return frame

    color = sdk_frame(intrinsics(6, 4), 120, 9980., np.full((4, 6, 3), 200, np.uint8))
    depth = sdk_frame(intrinsics(3, 2), 101, 9970., np.full((2, 3), 500, np.uint16))
    depth.get_units.return_value = .002
    depth.profile.get_extrinsics_to.return_value = SimpleNamespace(
        rotation=[0., 1., 0., -1., 0., 0., 0., 0., 1.], translation=[.02, .01, .005])
    cam = RealSenseCamera.__new__(RealSenseCamera)
    cam.spec = dict(sensor_id="test", serial="abcd")
    cam.mapper = Mock()
    cam.mapper.map.side_effect = lambda stamp, domain: stamp/1000.
    cam.acquisition = dict(max_frame_age_s=.1, max_rgb_depth_skew_s=.02)
    cam.rs = SimpleNamespace(timestamp_domain=SimpleNamespace(global_time="global"))
    cam.pipeline, cam.depth_profile = Mock(), depth.profile
    cam.last_sequence = cam.last_depth_sequence = -1
    cam.last_depth_capture = -np.inf
    pair = cam.pipeline.wait_for_frames.return_value
    pair.get_depth_frame.return_value, pair.get_color_frame.return_value = depth, color
    return cam, color, depth


@patch("holosync.color_sort_hardware.time.monotonic", return_value=10.)
class CaptureTests(unittest.TestCase):
    def test_one_wait_rgb_clock_separate_depth_and_owned_buffers(self, clock):
        cam, color, depth = fake_camera()
        frame, raw = cam.read_color_depth()
        cam.pipeline.wait_for_frames.assert_called_once_with(1000)
        self.assertEqual((frame.sequence, frame.observed_at_s), (120, 9.98))
        self.assertEqual((frame.metadata["depth_frame_number"], frame.metadata["depth_capture_monotonic_s"]),
                         (101, 9.97))
        self.assertAlmostEqual(frame.metadata["rgb_depth_skew_s"], .01)
        np.testing.assert_equal(frame.metadata["depth_to_color_rotation"],
                                [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        color.get_data.return_value[:] = 0
        depth.get_data.return_value[:] = 0
        self.assertTrue((raw == 500).all())
        self.assertTrue((frame.native_color_rgb == 200).all())
        with self.assertRaisesRegex(ValueError, "Repeated"):
            cam.read_color_depth()

    def test_missing_reused_or_stale_depth_never_hides_rgb(self, clock):
        for reason in ("missing", "timestamp_domain", "skew", "repeated_sequence",
                       "repeated_timestamp", "stale_or_future", "invalid_depth"):
            with self.subTest(reason=reason):
                cam, color, depth = fake_camera()
                if reason == "missing":
                    cam.pipeline.wait_for_frames.return_value.get_depth_frame.return_value = None
                elif reason == "timestamp_domain":
                    depth.get_frame_timestamp_domain.return_value = "hardware"
                elif reason == "skew":
                    depth.get_timestamp.return_value = 9940.
                elif reason == "stale_or_future":
                    depth.get_timestamp.return_value = 8890.
                elif reason == "invalid_depth":
                    depth.get_units.return_value = float("nan")
                else:
                    cam.read_color_depth()
                    color.get_frame_number.return_value = 121
                    color.get_timestamp.return_value = 9990.
                    if reason == "repeated_timestamp":
                        depth.get_frame_number.return_value = 102
                frame, raw = cam.read_color_depth()
                self.assertIsNone(raw)
                self.assertIsNotNone(frame.native_color_rgb)
                self.assertEqual(frame.metadata["parallel_depth_status"], reason)
                self.assertNotIn("depth_capture_monotonic_s", frame.metadata)

    def test_clock_discontinuity_still_propagates(self, clock):
        cam, _, _ = fake_camera()
        cam.mapper.map.side_effect = [9.98, ClockDiscontinuityError("jump")]
        with self.assertRaises(ClockDiscontinuityError):
            cam.read_color_depth()


class SingleSlotTests(unittest.TestCase):
    def test_no_blocking_no_queue_no_result_reuse(self):
        started, release = Event(), Event()
        jobs = ParallelDepth()
        self.addCleanup(jobs.close)
        self.addCleanup(release.set)
        first, second, third = [SimpleNamespace(metadata=calibration()) for _ in range(3)]
        raw = np.full((2, 3), 250, np.uint16)

        def delayed(data, metadata):
            started.set()
            if not release.wait(3):
                raise TimeoutError()
            return data

        with patch.object(jobs._projector, "project", side_effect=delayed) as project:
            jobs.submit(first, raw)
            self.assertTrue(started.wait(2))
            self.assertIsNone(jobs.take(first))
            self.assertEqual(first.metadata["parallel_depth_status"], "late")
            jobs.submit(second, raw)
            self.assertIsNone(jobs.take(second))
            self.assertEqual(second.metadata["parallel_depth_status"], "busy")
            release.set()
            jobs._pending.result(timeout=2)
            self.assertIsNone(jobs.take(first))
            project.assert_called_once()
        jobs.submit(third, raw)
        jobs._pending.result(timeout=2)
        self.assertIsNone(jobs.take(second))
        np.testing.assert_allclose(jobs.take(third), .25)
        self.assertEqual(third.metadata["parallel_depth_status"], "ready")
        self.assertIsNone(jobs.take(third))

    def test_projection_failure_does_not_recycle_previous_result(self):
        jobs = ParallelDepth()
        self.addCleanup(jobs.close)
        bad = SimpleNamespace(metadata=calibration())
        jobs.submit(bad, np.zeros((1, 1), np.uint16))
        with self.assertRaises(ValueError):
            jobs._pending.result(timeout=2)
        self.assertIsNone(jobs.take(bad))
        self.assertEqual(bad.metadata["parallel_depth_status"], "projection_error")


class WorkerTests(unittest.TestCase):
    def test_only_detections_cross_ipc_and_evidence_retains_native_depth(self):
        cam, _, _ = fake_camera()
        cam.start, cam.close = Mock(return_value={}), Mock()
        tx, stop, ready, slots = Mock(), Mock(), Mock(), Mock()
        stop.is_set.side_effect = [False, True]
        jobs = ParallelDepth()
        self.addCleanup(jobs.close)

        def extract(frame, spec, side, *, component_masks):
            # Deterministically simulate segmentation being slower than depth.
            jobs._pending.result(timeout=2)
            component_masks.append(np.ones((3, 3), np.uint8))
            return [dict(color="red")]

        def attach(frame, spec, side, regions, masks, z):
            self.assertEqual((z.shape, len(masks)), ((4, 6), 1))
            regions[0]["depth"] = dict(samples=int(np.isfinite(z).sum()))

        with (tempfile.TemporaryDirectory() as directory,
              patch("holosync.camera_worker.signal.signal"), patch("cv2.setNumThreads"),
              patch("holosync.color_sort_hardware.RealSenseCamera", return_value=cam),
              patch("holosync.color_sort_hardware.time.monotonic", return_value=10.),
              patch("holosync.parallel_depth.ParallelDepth", return_value=jobs),
              patch("holosync.cube_multiview.extract_regions", side_effect=extract),
              patch("holosync.cube_depth_support.attach_depth", side_effect=attach) as annotate):
            _worker(tx, stop, ready, slots, cam.spec, dict(d1_evidence_dir=directory, d1_evidence_hz=1.),
                    None, dict(mode="rgb_multiview", parallel_depth=True), .03)
            cam.start.assert_called_once_with(color_only=False)
            cam.pipeline.wait_for_frames.assert_called_once()
            annotate.assert_called_once()
            (kind, (frame, items)), dropped = tx.send.call_args.args[0]
            self.assertEqual((kind, dropped, frame.metadata["parallel_depth_status"]), ("frame", 0, "ready"))
            self.assertIn("depth", items[0])
            self.assertEqual((frame.depth, frame.native_color_rgb, frame.rgb, frame.points_optical), (None,)*4)
            json.dumps([items, frame.metadata], allow_nan=False)
            folder = Path(directory) / "test"
            row = json.loads((folder / "frames.jsonl").read_text(encoding="utf8"))
            self.assertEqual(row["source"]["parallel_depth_status"], "ready")
            image = cv2.imdecode(np.frombuffer((folder / row["depth_mm"]).read_bytes(), np.uint8),
                                 cv2.IMREAD_UNCHANGED)
            np.testing.assert_equal(image, np.full((2, 3), 1000, np.uint16))
