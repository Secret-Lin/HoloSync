import unittest
from types import SimpleNamespace
from unittest.mock import Mock, AsyncMock

from holosync.color_sort import ColorSortBoard
from holosync.research_workflow import fuse_research_cohort


class ResearchWorkflowTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.now = 10.12
        self.board = ColorSortBoard(clock=lambda: self.now, frame_id="workcell_z_up",
                                    expected_camera_ids=["A", "B"], position_filter_captures=5)
        self.recorder = Mock()
        self.solver = Mock()
        self.solver.solve = AsyncMock()
        self.detections = [[dict(color="red", position=[x, .2, .02], quality=.9)]
                           for x in [.10, .104]]

    async def run_group(self, seq, out):
        stamp = 10 + seq * .03
        self.now = stamp + .12
        frames = [SimpleNamespace(sensor_id=s, observed_at_s=stamp + i*.008,
                                  received_at_s=stamp + .06 + i*.008) for i, s in enumerate("AB")]
        self.solver.solve.return_value = out
        await fuse_research_cohort(self.board, self.solver, frames, self.detections,
                                   stamp, seq, self.recorder, .4)

    def solution(self, x):
        return {"cube-000001": dict(position=[x,.2,.02], sensors=["B"], health="Degraded",
                                     covariance=[[.0001,0,0],[0,.0001,0],[0,0,.0001]])}

    async def test_only_native_output_published_with_original_times_and_selected_views(self):
        self.board.submit_observations = Mock(side_effect=AssertionError("legacy fusion invoked"))
        await self.run_group(0, self.solution(.101))
        await self.run_group(1, self.solution(.106))
        group, items = self.solver.solve.await_args.args
        self.assertEqual(group, 1)
        self.assertEqual([v["position"][0] for v in items[0]["views"].values()], [.1, .104])
        self.assertAlmostEqual(items[0]["views"]["B"]["observed_at_s"], 10.038)
        self.assertAlmostEqual(items[0]["views"]["A"]["received_at_s"], 10.09)
        snap = self.board.snapshot()
        t, = snap["tracks"]
        self.assertEqual(t["position"], [.106,.2,.02])
        self.assertEqual(t["fusion_backend"], "research")
        self.assertEqual(t["sensors"], ["B"])
        self.assertEqual(t["last_seen"], 10.03)
        self.assertEqual(t["position_estimator"]["method"], "FusionManager/iSAM2")
        self.assertEqual(self.recorder.write.call_args.kwargs["multiview"], 0)
        self.assertEqual(self.recorder.write.call_args.kwargs["observations"], 2)
        self.assertEqual(snap["fusion_audit"]["consumed_cohorts"], 2)

    async def test_empty_solver_does_not_refresh_track_or_fallback(self):
        await self.run_group(0, self.solution(.101))
        await self.run_group(1, {})
        self.assertEqual(self.board.snapshot()["tracks"][0]["last_seen"], 10.)
        self.assertEqual(self.recorder.write.call_args.kwargs["objects"], 0)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            await self.run_group(1, {})
        self.now += 1.
        self.board.poll()
        self.assertEqual(self.board.snapshot()["tracks"], [])

    async def test_same_color_separate_handles_and_no_fabricated_orientation(self):
        for view in self.detections:
            view.append(dict(color="red", position=[.4,.2,.02], quality=.9))
        await self.run_group(0, {})
        _, items = self.solver.solve.await_args.args
        self.assertEqual(len({o["name"] for o in items}), 2)
        for obj in items:
            self.assertEqual(set(obj["views"]), {"A","B"})
            self.assertNotIn("rotation_xyzw", obj["views"]["A"])

    async def test_expiry_after_native_update_stops_session(self):
        async def slow(*args):
            self.now += .5
            return self.solution(.101)
        self.solver.solve.side_effect = slow
        with self.assertRaisesRegex(RuntimeError, "expired"):
            await self.run_group(0, {})
        self.assertFalse(self.board.tracks)
        self.recorder.write.assert_not_called()

    async def test_unknown_result_cannot_forge_handle(self):
        with self.assertRaisesRegex(RuntimeError, "handle"):
            await self.run_group(0, {"external": {}})
        self.assertFalse(self.board.tracks)
