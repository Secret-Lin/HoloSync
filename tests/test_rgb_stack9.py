import json
from pathlib import Path
import unittest

import numpy as np

from holosync.rgb_stack9 import COLORS, assess_snapshot, format_status, load_layout


ROOT = Path(__file__).resolve().parents[1]


class Stacks(unittest.TestCase):
    def setUp(self):
        self.layout = load_layout(ROOT/"configs/rgb_stack9.example.json")
        self.normal = np.array(self.layout["table_normal_xyz"])
        self.side = self.layout["cube_side_m"]
        self.tracks = []
        for site in self.layout["sites"]:
            for layer, color in enumerate(COLORS):
                center = np.array(site["surface_center_xyz"]) + (layer + .5)*self.side*self.normal
                self.tracks.append(dict(color=color, object_id=f"{site['id']}-{color}", last_seen=100.,
                                        world_position=list(center), position=[-1., -2., -3.]))
        self.snap = dict(scene_fresh=True, observed_at_s=100., tracks=self.tracks, world_context=dict(
            frame_id="ots_world", units="m", transform_available=True, calibration_id=self.layout["calibration_id"]))

    def assess(self):
        return assess_snapshot(self.layout, self.snap)

    def test_uses_world_positions_and_checks_three_distinct_towers(self):
        report = self.assess()
        self.assertTrue(report["complete"])
        self.assertEqual(report["counts"], dict(red=3, green=3, blue=3))
        self.assertEqual(format_status(report).count("R/G/B"), 3)
        self.tracks[0]["color"], self.tracks[2]["color"] = "blue", "red"
        self.assertEqual(self.assess()["counts"], report["counts"])
        self.assertFalse(self.assess()["complete"])

    def test_unobserved_support_never_inferred_from_visible_upper_layers(self):
        self.tracks[0]["last_seen"] -= .033
        report = self.assess()
        self.assertEqual(report["sites"][0]["levels"], ["unobserved", "green", "blue"])
        self.assertEqual(report["counts"]["red"], 2)
        self.assertFalse(report["complete"])
        self.assertFalse(report["order_complete"])

    def test_free_stacks_use_measured_order_and_relative_spacing(self):
        for t in self.tracks:
            t["world_position"] = (np.array(t["world_position"]) + [.12,.018,.024]).tolist()
        r = self.assess()
        self.assertFalse(r["complete"])
        self.assertTrue(r["order_complete"])
        self.assertEqual([len(s["track_ids"]) for s in r["observed_stacks"]], [3,3,3])
        self.tracks[0]["color"], self.tracks[1]["color"] = self.tracks[1]["color"], self.tracks[0]["color"]
        swapped = self.assess()
        self.assertIn(["green","red","blue"], [s["levels"] for s in swapped["observed_stacks"]])
        self.assertFalse(swapped["order_complete"])
        self.tracks[0]["color"], self.tracks[1]["color"] = self.tracks[1]["color"], self.tracks[0]["color"]
        self.tracks[2]["world_position"] += self.normal * self.side
        floating = self.assess()
        self.assertFalse(floating["order_complete"])
        self.assertEqual(len(floating["tracks"]), 9)
        self.tracks.append(dict(self.tracks[0], object_id="duplicate"))
        duplicate = self.assess()
        self.assertEqual(sum(len(s["levels"]) for s in duplicate["observed_stacks"]), 10)
        self.assertFalse(duplicate["order_complete"])

    def test_stale_scene_and_different_calibration_cannot_match(self):
        self.snap["scene_fresh"] = False
        self.assertEqual(self.assess()["status"], "no_fresh_scene")
        self.snap["scene_fresh"] = True
        self.snap["world_context"]["calibration_id"] = "different"
        result = self.assess()
        self.assertEqual(result["status"], "frame_mismatch")
        self.assertFalse(result["complete"])
        self.assertEqual(sum(result["counts"].values()), 0)

    def test_ambiguous_duplicate_and_unbalanced_support(self):
        self.tracks.append(dict(self.tracks[2], object_id="another"))
        self.assertEqual(self.assess()["sites"][0]["levels"][2], "ambiguous")
        self.tracks.pop()
        self.tracks[1]["world_position"][0] += .008
        self.tracks[2]["world_position"][0] -= .008
        result = self.assess()
        self.assertEqual(result["sites"][0]["levels"], list(COLORS))
        self.assertFalse(result["sites"][0]["matched"])
        self.assertFalse(result["complete"])
        json.dumps(result, allow_nan=False)

    def test_measured_towers_can_be_offset_from_the_target_sites(self):
        from tools.observe_rgb_stacks import summarize
        for track in self.tracks:
            track["world_position"] = (np.array(track["world_position"])+[.035, 0., .024]).tolist()
        rows = [dict(self.assess(), observed_at_s=100+i/30) for i in range(4)]
        summary = summarize(rows, self.layout)
        self.assertEqual(len(summary["detected_footprints"]), 3)
        self.assertEqual(summary["observed_three_aligned_rgb_frames"], 4)
        self.assertEqual(summary["order_complete_frames"], 4)
        self.assertEqual(summary["designed_complete_frames"], 0)
        self.assertFalse(summary["timing"]["available"])

    def test_output_rate_uses_shared_snapshot_clock_and_counts_stalls(self):
        from tools.observe_rgb_stacks import publication_timing
        rows = [dict(observed_at_s=20+i/30., shared_output_monotonic_s=20.040+i/30.+(i>=300)*.8,
                     shared_output_perf_s=10000+i/30.+(i>=300)*.8) for i in range(602)]
        stats = publication_timing(rows)
        self.assertAlmostEqual(stats["output_hz"],601/(601/30+.8))
        self.assertEqual(stats["gaps_over_66_7ms"],1)
        self.assertEqual([w["count"] for w in stats["complete_10s_windows"]],[300,276])
        self.assertAlmostEqual(stats["latency_ms_p50_p95"][1],840.)

    def test_capture_writes_fresh_cohorts_and_frontend_samples(self):
        import asyncio
        import tempfile
        from unittest.mock import patch
        from tools.observe_rgb_stacks import capture

        async def observations(cfg, on_snapshot, *, duration=None, on_event=None):
            on_event("camera_observations", dict(cohort=3, source_capture_at_s=99.98,
                     message=dict(sensor_id="realsense-3", observed_at_s=100., frame_id="workcell_z_up",
                                  detections=[dict(color="red", position=[.1, .1, .05], quality=.92)])))
            on_event("camera_rgb_regions", dict(cohort=4, source_capture_at_s=100.,
                     message=dict(sensor_id="realsense-2", observed_at_s=100., frame_id="workcell_z_up",
                                  regions=[{"color":"blue","ray":[.5,.5,-.7071]}])))
            on_event("rgb_triangulation", dict(cohort=4, observed_at_s=100., measurements=[]))
            on_snapshot(self.snap)
            on_snapshot(self.snap)
            on_snapshot(dict(self.snap, scene_fresh=False))

        with tempfile.TemporaryDirectory() as tmp, patch("holosync.stack9_camera.observe", observations):
            folder = Path(tmp)
            asyncio.run(capture({}, self.layout, folder, 2.))
            frames = (folder/"frames.jsonl").read_text().splitlines()
            self.assertEqual(len(frames), 1)
            self.assertEqual(len(json.loads(frames[0])["tracks"]), 9)
            source_rows = [json.loads(row) for row in (folder/"views.jsonl").read_text().splitlines()]
            self.assertEqual(source_rows[0]["sensor"], "realsense-3")
            self.assertEqual(source_rows[1]["regions"][0]["color"], "blue")
            self.assertNotIn("detections", source_rows[1])
            self.assertEqual(json.loads((folder/"triangulation.jsonl").read_text())["measurements"], [])
            self.assertIn("shared_output_monotonic_s", json.loads(frames[0]))
            self.assertEqual(json.loads((folder/"capture_health.json").read_text())["no_fresh_scene"], 1)

    def test_sightings_at_different_times_do_not_complete_towers(self):
        from tools.observe_rgb_stacks import summarize
        rows = []
        for frame in range(12):
            for i, track in enumerate(self.tracks):
                track["last_seen"] = 100. if i % 3 == frame % 3 else 99.
            rows.append(dict(self.assess(), observed_at_s=100+frame/30))
        summary = summarize(rows, self.layout)
        self.assertEqual(len(summary["detected_footprints"]), 3)
        self.assertEqual(summary["observed_three_rgb_frames"], 0)
        self.assertEqual(summary["frames_three_each"], 0)
        self.assertTrue(all(len(t["color_xyz"]) == 3 for t in summary["detected_footprints"]))
