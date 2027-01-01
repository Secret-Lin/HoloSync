"""Stopped release, scoped human evidence and recovery. No hardware."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from holosync.color_sort import ColorSortError
from holosync.rgb_stack9 import COLORS, load_layout
from holosync.stack9_disturbance import analyze
from holosync.stack9_incremental import ReviewState
from holosync.stack9_layer_review import layer_question, answer_layer
from holosync.stack9_reviewed_layout import reviewed_sites
from holosync.stack9_scene import StationaryScene
from holosync.stack9_shared import Stack9Board
from holosync.stack9_station_profile import LAYOUT
from holosync.station_init import DEFAULT_STATION, read_json
from tools import stack9_takeover as tk
from tools.stack9_review_notice import _content


@unittest.skipUnless(LAYOUT.is_file() and DEFAULT_STATION.is_file(), "Requires an approved private panel survey")
class LayerReviewTests(unittest.TestCase):
    def setUp(self):
        self.layout = load_layout(LAYOUT)
        self.geometry = read_json(DEFAULT_STATION)["robot"]["gripper_geometry"]
        self.n = np.array(self.layout["table_normal_xyz"])
        self.x = np.cross(self.n, [0,0,1])
        self.x /= np.linalg.norm(self.x)

    def prepare(self, layer, offset=0., site="S1"):
        surface, = [np.array(s["surface_center_xyz"])*1000 for s in self.layout["sites"] if s["id"]==site]
        tracks = []
        for i,c in enumerate(COLORS):
            for j in range(4):
                p = surface + self.n*14.75 + (100+100*(4*i+j))*self.x
                tracks.append(dict(object_id=f"{c}-{j}",color=c,xyz_mm=p.tolist()))
        for i in range(layer-1):
            tracks[4*i]["xyz_mm"] = (surface+(i+.5)*29.5*self.n).tolist()
        self.inv = dict(tracks=deepcopy(tracks),observed_at_s=.5,tolerance_mm=9.)
        source = tracks[4*(layer-1)]
        target = surface + self.n*(layer-.5)*29.5
        self.move = dict(site=site,layer=layer,color=source["color"],object_id=source["object_id"],
                         source_center_ots_m=(np.array(source["xyz_mm"])/1000).tolist(),
                         place_center_ots_m=(target/1000).tolist(),
                         support_centers_ots_m=[(np.array(tracks[4*i]["xyz_mm"])/1000).tolist()
                                                for i in range(layer-1)])
        source.update(xyz_mm=(target+self.x*offset).tolist(),object_id="new-handle")
        self.tracks = tracks
        self.before = self.window(1.)
        self.after = self.window(2.)
        self.q = self.ask(self.before)

    def window(self, t):
        scene = StationaryScene(self.layout,max_age_s=.75)
        for i in range(7):
            scene.add(dict(tracks=deepcopy(self.tracks),counts=dict.fromkeys(COLORS,4),observed_at_s=t+i*.03))
        return scene

    def ask(self, scene):
        return layer_question(scene,self.geometry,self.inv,self.move,after=.85,now=1.2)

    def answer(self):
        return answer_layer(self.after,self.geometry,self.inv,self.move,self.q,cutoff=1.8,now=2.2)

    def test_all_sites_roles_and_separate_authorization(self):
        for site in ["S1","S2","S3","S4"]:
            for layer in (1,2,3):
                with self.subTest(site=site,layer=layer):
                    self.prepare(layer,site=site)
                    before = deepcopy(self.inv)
                    measured, receipt, view = self.answer()
                    self.assertEqual(receipt["color"],COLORS[layer-1])
                    self.assertEqual(receipt["xyz_mm"],measured["xyz_mm"])
                    self.assertEqual(receipt["source_clear_frames"],7)
                    self.assertFalse(receipt["motion_authorized"] or receipt["entry_authorized"])
                    self.assertEqual(view,self.layout)
                    self.assertEqual(before,self.inv)
                    self.assertIn("单层",_content(self.q)[0])

    def test_stale_or_conflicting_evidence_cannot_override(self):
        for issue in ("changed","duplicate","hold","wrong","source","reused","clock","epoch","frame","other"):
            with self.subTest(issue=issue):
                self.prepare(1,13.1)
                row = self.after.recent[2]
                track = row["tracks"][0]
                if issue=="changed":
                    track["xyz_mm"] = (np.array(track["xyz_mm"])-11*self.x).tolist()
                elif issue=="duplicate":
                    row["tracks"].append(dict(track,object_id="extra"))
                elif issue=="hold": track.update(evidence="held_obstacle")
                elif issue=="wrong": track.update(color="green")
                elif issue=="source": row["tracks"].append(self.inv["tracks"][0])
                elif issue=="reused": self.after = self.before
                elif issue=="clock": row["observed_at_s"] = self.after.recent[1]["observed_at_s"]
                elif issue=="epoch": self.after.continuity_epoch += 1
                elif issue=="frame": row["frame_id"] = "different_world"
                elif issue=="other": self.q["items"][0]["site"]="S2"
                self.assertIsNone(self.answer())

    def test_hard_limit_and_support_are_never_relaxed(self):
        for layer,offset in ((1,14.8),(2,10.1),(3,10.1)):
            self.prepare(layer,offset)
            self.assertIsNone(self.q)
        self.prepare(2)
        self.after.recent[0]["tracks"].pop(0)
        self.assertIsNone(self.answer())

    def test_measured_base_changes_only_its_column_not_station_or_completion(self):
        self.prepare(1,13.1)
        state = ReviewState(self.inv,pending=self.move)
        self.assertEqual(tk._offer(self.before,self.geometry,state,None,1.2),self.q)
        self.assertFalse(self.after.intervention_placement(self.geometry,self.move,now=2.2,newer_than=1.8)[0])
        board = Stack9Board(self.layout)
        board.update_task("HUMAN_TAKEOVER",move=self.move,inventory=self.inv,review=self.q)
        changed = deepcopy(self.q)
        changed["items"][0]["layer"] = 2
        with self.assertRaises(ColorSortError):
            board.report_named(changed,done_at_s=1.8)
        self.assertTrue(board.report_named(self.q,done_at_s=1.8))
        with self.assertRaises(ColorSortError):
            board.report_named(self.q,done_at_s=1.8)
        feed = Mock()
        feed.review_window.return_value = self.after,None
        folder = Path(self.enterContext(TemporaryDirectory()))
        never = Mock(side_effect=AssertionError("DONE cannot authorize motion"))
        with patch.object(tk,"time",SimpleNamespace(monotonic=lambda:2.2)):
            report, path, issue = tk._review(feed,SimpleNamespace(wait_seconds=1.),self.layout,
                self.geometry,None,folder,1.8,lambda:"",never,never,state,
                wait_for_stability=True,placement_only=True,request=self.q)
        self.assertIsNone(issue)
        self.assertIsNone(state.pending)
        self.assertIsNone(path)
        self.assertFalse(report["complete"])
        self.assertEqual(reviewed_sites(self.after.layout),{"S1"})
        self.assertFalse(reviewed_sites(self.layout))
        board.update_task("READY",inventory=state.inventory)
        task = board.snapshot()["stack9"]
        self.assertEqual(task["site_prefix_layers"]["S1"],1)
        self.assertEqual(task["reviewed_sites"],[])
        self.assertFalse(task["layer_reviews"]["S1"]["motion_authorized"])
        self.assertEqual(state.inventory["tracks"][0]["xyz_mm"],self.tracks[0]["xyz_mm"])

    def test_rescan_distinct_from_done(self):
        keys = iter(["",*"RESCAN","\r",""])
        self.assertEqual(tk.prompt(lambda:next(keys),"DONE",allow_rescan=True)[1],"RESCAN")

    def test_new_layer_question_is_not_answered_by_an_earlier_plain_done(self):
        self.prepare(1,13.1)
        state = ReviewState(self.inv,pending=self.move)
        feed = Mock()
        feed.review_window.return_value = self.after,None
        folder = Path(self.enterContext(TemporaryDirectory()))
        with patch.object(tk,"time",SimpleNamespace(monotonic=lambda:2.2)):
            report, _, issue = tk._review(feed,SimpleNamespace(wait_seconds=1.),self.layout,
                self.geometry,None,folder,1.8,lambda:"",None,None,state,wait_for_stability=True)
        self.assertIsNone(report)
        self.assertIn("Inspect the named stack",issue)
        self.assertEqual(state.pending,self.move)
        self.assertNotIn("layer_reviews",state.inventory)
        feed.adopt_reviewed_layout.assert_not_called()

    def test_losing_visibility_does_not_revoke_but_proven_removal_does(self):
        self.prepare(1,13.1)
        _, receipt, view = self.answer()
        inv = dict(tracks=deepcopy(self.tracks),layer_reviews={"S1":receipt},observed_at_s=2.18)
        hidden = self.window(3.)
        for row in hidden.recent:
            row["tracks"].pop(0)
        change = analyze(view,inv,hidden.recent,after=2.9,now=3.2)
        self.assertIn("S1",change.inventory["layer_reviews"])
        # A physically surveyed point on the pick panel, clear of the column.
        self.tracks[0]["xyz_mm"] = [338.845,14.879,-268.064]
        moved = self.window(4.)
        outcome = analyze(view,inv,moved.recent,after=3.9,now=4.2)
        self.assertEqual(outcome.affected_sites,("S1",))
        self.assertEqual(outcome.inventory["layer_reviews"],{})
