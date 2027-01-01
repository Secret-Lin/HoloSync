"""A multiview RGB intersection contributes exactly one native position measurement."""
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, skipUnless
from unittest.mock import AsyncMock, Mock, patch

import numpy as np

from holosync.color_sort import ColorSortBoard
from holosync.research_fusion import ResearchFusion, research_platform_path
from holosync.research_workflow import fuse_triangulated_cohort


class TriangulatedWorkflowTests(IsolatedAsyncioTestCase):
    def setUp(self):
        self.t = 20.
        self.board = ColorSortBoard(clock=lambda: self.t+.04, frame_id="workcell_z_up",
                                    expected_camera_ids=["A", "B", "C"], targets={})
        self.recorder = Mock()
        self.measurement = dict(color="green", position=[.36, .12, .044], quality=.9,
                                covariance_m2=np.diag([4e-6, 9e-6, 16e-6]).tolist(),
                                sensors=["B", "C"], ray_rms_m=.001)

    async def run_step(self, solver, sequence, observations):
        self.t = 20. + sequence/30
        frames = [SimpleNamespace(sensor_id=s, observed_at_s=self.t+i*.003,
                                  received_at_s=self.t+.015+i*.002,
                                  metadata={"color_capture_monotonic_s": self.t+i*.003})
                  for i, s in enumerate(("A", "B", "C"))]
        await fuse_triangulated_cohort(self.board, solver, frames, observations, self.t,
                                       sequence, self.recorder, .4)

    async def test_intersection_needs_two_distinct_current_cameras(self):
        solver = Mock(solve=AsyncMock())
        for sensors in (["A"], ["A", "A"], ["A", "Z"]):
            with self.subTest(sensors=sensors), self.assertRaisesRegex(ValueError, "distinct"):
                await self.run_step(solver, 0, [dict(self.measurement, sensors=sensors)])
        solver.solve.assert_not_awaited()
        self.assertEqual(self.board.revision, 0)

    @skipUnless((research_platform_path() / "managers/fusion_manager.py").is_file(),
                "optional original research checkout absent")
    async def test_joint_factor_count_covariance_and_image_provenance(self):
        cfg = dict(cameras=[{"sensor_id": s, "serial": str(i)} for i, s in enumerate("ABC")],
                   frontend={"mode": "rgb_multiview"})
        try:
            solver = ResearchFusion(cfg)
        except ModuleNotFoundError as exc:
            if exc.name == "gtsam":
                self.skipTest("optional GTSAM package absent")
            raise
        other = dict(self.measurement, position=[.56, .12, .045], sensors=["A", "C"])
        with patch.object(solver._manager, "_on_pose_message", wraps=solver._manager._on_pose_message) as submit:
            await self.run_step(solver, 0, [self.measurement, other])
            self.assertEqual(submit.await_count, 2)
            first = submit.await_args_list[0].args[0]
            self.assertEqual(first.source, "rgb_rig/triangulation/seg3d/cube-000001")
            self.assertAlmostEqual(first.capture_time, self.t+.003)
            self.assertAlmostEqual(first.t_host, self.t+.019)
            np.testing.assert_allclose(first.covariance[3:, 3:], self.measurement["covariance_m2"])
            tracks = self.board.snapshot()["tracks"]
            self.assertEqual([t["sensors"] for t in tracks], [["B", "C"], ["A", "C"]])
            self.assertEqual(tracks[0]["camera_observations"], {})
            src = tracks[0]["triangulation"]
            self.assertEqual(src["image_capture_times_s"], {"B": self.t+.003, "C": self.t+.006})
            np.testing.assert_allclose(tracks[0]["position_covariance_m2"], self.measurement["covariance_m2"])
            self.assertEqual(self.recorder.write.call_args.kwargs["observations"], 2)
            self.assertEqual(self.recorder.write.call_args.kwargs["multiview"], 2)
            self.assertEqual(self.recorder.write.call_args.kwargs["input_joint_centroids"], 2)
            self.assertEqual(self.recorder.write.call_args.kwargs["input_image_supports"], 4)
            await self.run_step(solver, 1, [dict(self.measurement, sensors=["C", "A", "B"])])
            self.assertEqual(submit.await_count, 3)
            t = self.board.tracks["cube-000001"]
            self.assertEqual(t["sensors"], ["A", "B", "C"])
            self.assertNotIn("rotation_xyzw", t)
            self.assertEqual(self.board.tracks["cube-000002"]["last_seen"], 20.)
            await self.run_step(solver, 2, [])
            self.assertEqual(submit.await_count, 3)
            self.assertLess(t["last_seen"], self.board.snapshot()["observed_at_s"])
