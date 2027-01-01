"""Offline collaboration turns with surveyed geometry and real stopped-window matching."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

from holosync.rgb_stack9 import COLORS, load_layout
from holosync.stack9_collaboration import (CollaborationDemo, is_collaboration, reviewed_inventory,
                                          turn_question)
from holosync.stack9_shared import Stack9Board, ColorSortError
from holosync.stack9_disturbance import analyze
from holosync.stack9_incremental import Inconclusive, record_placed
from holosync.stack9_station_profile import LAYOUT, survey_for


@skipUnless(LAYOUT.is_file(), "Requires an approved private panel survey")
class CollaborationTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.demo = CollaborationDemo(self.folder)
        self.layout = load_layout(LAYOUT)
        self.survey = survey_for(self.layout)
        self.normal = np.asarray(self.layout["table_normal_xyz"])
        self.side = 1000*self.layout["cube_side_m"]
        self.sites = {s["id"]: np.array(s["surface_center_xyz"])*1000
                      for s in self.layout["sites"]}
        self.now = 1.
        fake_clock = SimpleNamespace(monotonic=lambda:self.now)
        clock = patch("holosync.stack9_collaboration.time",fake_clock)
        clock.start()
        self.addCleanup(clock.stop)
        self.inventory = self.scene()

    def table(self, x, y):
        point = np.array(self.survey.ots_from_workcell.point((x/1000,y/1000,0.)))*1000
        surface = np.array(self.survey.project(point)["surface_center_xyz"])*1000
        return (surface + self.side*.5*self.normal).tolist()

    def target(self, site, level):
        # Deliberately shift measured supports away from registered centres.
        return (self.sites[site]+[3.,0.,0.]+(level-.5)*self.side*self.normal).tolist()

    def scene(self, depths=(2,2,1,2)):
        tracks = []
        for i,depth in enumerate(depths):
            site = f"S{i+1}"
            for level,color in enumerate(COLORS,1):
                pos = (self.target(site,level) if level<=depth else
                       self.table(350+100*i if i<3 else 250,160 if color=="blue" else 300))
                tracks.append(dict(color=color,object_id=f"{site}-{color}",xyz_mm=pos))
        return dict(tracks=tracks,observed_at_s=.5)

    def card(self):
        return self.demo.card(self.layout,self.inventory)

    def exposures(self, moves):
        # IDs and order change in every frame. Only positions and colours persist.
        rows = []
        for index in range(7):
            tracks = [dict(color=t["color"],object_id=f"frame-{index}-{j}",
                           xyz_mm=list(moves.get(t["object_id"],t["xyz_mm"])))
                      for j,t in enumerate(self.inventory["tracks"])]
            rows.append(dict(observed_at_s=self.now+(index+1)/30.,
                             tracks=tracks[index:]+tracks[:index]))
        return rows

    def observe(self, moves, *, edit=None, card=None):
        turn = self.card() if card is None else card
        rows = self.exposures(moves)
        if edit:
            edit(rows)
        cutoff = self.now
        end = self.now+.25
        scope = "blue" if turn["collaboration"]=="move_blues" else None
        change = analyze(self.layout,self.inventory,rows,after=cutoff,now=end,loose_set_color=scope)
        row = change.inventory
        row["held_conflicts"] = []
        self.now = end
        result = self.demo.accept(turn,self.layout,self.inventory,row,change,rows,cutoff,end)
        self.inventory = row
        return result

    def green(self):
        return self.observe({"S3-green":self.target("S3",2)})

    def named_turn(self, moves, *, defect=None):
        for t in self.inventory["tracks"]:
            if t["color"]=="red" and not t.get("verified_red"):
                t["verified_red"] = dict(xyz_mm=t["xyz_mm"],observed_at_s=.5)
        card = dict(self.card(),retry_after_done=True,review_sites=sorted(self.sites))
        board = Stack9Board(self.layout)
        question = turn_question(card)
        board.update_task("HUMAN_TAKEOVER",inventory=self.inventory,review=question)
        with self.assertRaises(ColorSortError):
            board.report_named(dict(question,stage=99),done_at_s=self.now)
        self.assertTrue(board.report_named(question,done_at_s=self.now))
        with self.assertRaises(ColorSortError):
            board.report_named(question,done_at_s=self.now)
        proof = board.snapshot()["stack9"]["last_report"]
        with self.assertRaises(Inconclusive):
            reviewed_inventory(card,self.layout,self.inventory,proof,self.now+.05)
        with self.assertRaises(Inconclusive):
            reviewed_inventory(card,self.layout,self.inventory,dict(proof,evidence=.1),self.now)
        prior = reviewed_inventory(card,self.layout,self.inventory,proof,self.now)
        rows = self.exposures(moves)
        for index,r in enumerate(rows):
            for t in r["tracks"]:
                if t["color"]=="red":
                    t["xyz_mm"][2] += 11 if index%2 else 7
        if defect:
            defect(rows)
        raw = deepcopy(rows)
        change = analyze(self.layout,prior,rows,after=self.now,now=self.now+.25,
                         loose_set_color="blue" if card["stage"]==2 else None)
        row = change.inventory
        row["held_conflicts"] = []
        event = self.demo.accept(card,self.layout,self.inventory,row,change,rows,
                                 self.now,self.now+.25,report=proof)
        self.assertEqual(raw,rows)
        self.assertFalse(event["motion_authorized"])
        self.assertEqual(event["covered_bases"],sorted(self.sites))
        self.assertEqual(28,sum(map(len,row["covered_base_observations"].values())))
        self.assertTrue(all(not t["visible"] and t["evidence"]=="held_obstacle"
                            for t in row["tracks"] if t["color"]=="red"))
        self.inventory=row
        self.now+=.25

    def test_shared_check_reaches_all_three_turns_without_replaying_actions(self):
        self.named_turn({"S3-green":self.target("S3",2)})
        top = self.robot_blue("S4")
        self.named_turn(self.exchange())
        self.robot_blue("S1")
        self.named_turn({top:self.table(240,310)})
        self.assertEqual([t["stage"] for t in self.demo.turns],[1,2,3])
        self.assertEqual(self.demo.turns[-1]["after"]["S4"],2)

    def test_shared_check_cannot_hide_duplicate_departure_or_new_obstacle(self):
        def duplicate(rows):
            t = next(t for t in rows[0]["tracks"] if t["color"]=="red")
            rows[0]["tracks"].append(dict(t,object_id="extra"))
        def missing(rows):
            rows[-1]["tracks"]=[t for t in rows[-1]["tracks"] if t["xyz_mm"]!=self.target("S3",2)]
        def occupied(rows):
            rows[3]["tracks"].append(dict(object_id="other",color="blue",xyz_mm=self.card()["source_mm"]))
        def outside(rows):
            for r in rows:
                next(t for t in r["tracks"] if t["color"]=="red")["xyz_mm"][0]+=40
        for edit in (duplicate,missing,occupied,outside):
            with self.subTest(edit=edit),self.assertRaises(Inconclusive):
                self.named_turn({"S3-green":self.target("S3",2)},defect=edit)
        self.assertEqual(self.demo.turns,[])

    def robot_blue(self, site):
        source = next(t for t in self.inventory["tracks"] if t["color"]=="blue"
                      and np.dot(t["xyz_mm"],self.normal)<40)
        move = dict(site=site,layer=3,color="blue",
                    source_center_ots_m=(np.array(source["xyz_mm"])/1000).tolist())
        placed = dict(object_id="new-top",color="blue",xyz_mm=self.target(site,3))
        self.now += 2.
        self.demo.replanned(move)
        record_placed(self.inventory,move,placed,self.now,9.)
        self.demo.placed(move,self.now,"camera")
        return source["object_id"]

    def exchange(self):
        loose = self.card()["loose_mm"]
        ids = [t["object_id"] for t in self.inventory["tracks"] if t["xyz_mm"] in loose]
        return {slot:self.table(350+100*i,300) for i,slot in enumerate(ids)}

    def test_green_turn_follows_the_last_measured_red_support(self):
        for i in range(4):
            with self.subTest(last=i+1):
                self.inventory = self.scene([1 if j==i else 2 for j in range(4)])
                card = self.card()
                self.assertTrue(is_collaboration(card))
                self.assertEqual((card["stage"],card["count"],card["site"]),(1,7,f"S{i+1}"))
                self.assertEqual(card["collaboration"],"place_green")
                np.testing.assert_allclose(card["target_mm"],self.target(card["site"],2))
                self.assertFalse(card["motion_authorized"] or card["entry_authorized"])
                card["source_mm"][0] += 15.
                self.assertNotEqual(card,self.card())

    def test_no_card_for_wrong_stage_and_incomplete_inventory(self):
        self.assertIsNone(self.demo.card(self.layout,None))
        for depths in ((1,1,1,1),(2,1,1,2),(2,2,2,2),(3,2,1,1),(3,3,3,3)):
            self.assertIsNone(self.demo.card(self.layout,self.scene(depths)))
        broken = self.scene()
        broken["tracks"] = [t for t in broken["tracks"] if t["object_id"]!="S3-green"]
        with self.assertRaises(Inconclusive):
            self.demo.card(self.layout,broken)
        self.green()
        for depths in ((2,2,2,2),(3,2,2,2),(3,2,2,3)):
            self.assertIsNone(self.demo.card(self.layout,self.scene(depths)))
        self.robot_blue("S4")
        self.assertEqual((self.card()["stage"],len(self.card()["loose_mm"])),(2,3))
        self.observe(self.exchange())
        self.assertIsNone(self.card())
        self.assertIsNone(self.demo.card(self.layout,self.scene((3,3,2,2))))

    def test_green_requires_named_point_empty_source_and_live_support(self):
        target = {"S3-green":self.target("S3",2)}
        old = self.card()["source_mm"]
        def hide_red(rows):
            rows[2]["tracks"] = [t for t in rows[2]["tracks"] if t["xyz_mm"]!=self.target("S3",1)]
        def held_red(rows):
            next(t for t in rows[4]["tracks"] if t["xyz_mm"]==self.target("S3",1))["visible"]=False
        def occupied(rows):
            rows[3]["tracks"].append(dict(color="green",object_id="extra",xyz_mm=old))
        for moves,edit in (({},None),({"S3-green":self.table(220,300)},None),
                           (target,hide_red),(target,held_red),(target,occupied)):
            with self.subTest(edit=edit,moves=moves),self.assertRaises(Inconclusive):
                self.observe(moves,edit=edit)
        with self.assertRaises(Inconclusive):
            self.observe(target,card=dict(self.card(),site="S2"))
        self.assertFalse(self.demo.turns)
        self.assertIsNone(self.demo.pending_replan)
        report = self.green()
        self.assertEqual(report["after"],dict.fromkeys(self.sites,2))
        self.assertEqual(report["events"],[])
        self.assertAlmostEqual(report["done_to_evidence_ms"],250.)
        self.assertAlmostEqual(report["last_exposure_age_ms"],1000./60)
        self.assertAlmostEqual(report["scatter_p95_mm"],0.)

    def test_no_turn_credit_for_stale_short_or_blocked_window(self):
        card = self.card()
        rows = self.exposures({"S3-green":card["target_mm"]})
        change = analyze(self.layout,self.inventory,rows,after=1.,now=1.25)
        for evidence,cutoff,end,holds in ((rows[1:],1.,1.25,[]),(rows,rows[0]["observed_at_s"],1.25,[]),
                                           (rows,1.,1.2,[]),(rows,1.,1.25,[{"region":"unbound"}])):
            with self.subTest(cutoff=cutoff,end=end,holds=holds),self.assertRaises(Inconclusive):
                self.demo.accept(card,self.layout,self.inventory,dict(change.inventory,held_conflicts=holds),
                                 change,evidence,cutoff,end)
        self.assertFalse(self.demo.turns)
        self.assertFalse((self.folder/"collaboration.jsonl").exists())

    def test_only_three_loose_blues_may_change_and_only_s4_may_be_removed(self):
        self.green()
        top = self.robot_blue("S4")
        moves = self.exchange()
        broken = deepcopy(self.inventory)
        broken["tracks"] = [t for t in broken["tracks"] if t["object_id"]!=next(iter(moves))]
        with self.assertRaises(Inconclusive):
            self.demo.card(self.layout,broken)
        for invalid in ({},dict(list(moves.items())[:2]),{**moves,top:self.table(250,160)}):
            with self.assertRaises(Inconclusive):
                self.observe(invalid)
        self.assertEqual(len(self.demo.turns),1)
        report = self.observe(moves)
        self.assertCountEqual(report["positions_mm"],moves.values())
        self.assertEqual(report["before"],report["after"])
        other = self.robot_blue("S1")
        self.assertEqual((self.card()["stage"],self.card()["site"]),(3,"S4"))
        for invalid in ({},{other:self.table(250,160)}):
            with self.assertRaises(Inconclusive):
                self.observe(invalid)
        self.assertEqual(len(self.demo.turns),2)
        self.assertIsNone(self.demo.recovery)

    def test_rebuild_is_counted_once_only_after_the_third_turn(self):
        self.green()
        top = self.robot_blue("S4")
        self.observe(self.exchange())
        self.robot_blue("S1")
        event = self.observe({top:self.table(250,160)})
        self.assertEqual((event["before"]["S4"],event["after"]["S4"]),(3,2))
        self.assertIsNone(self.demo.recovery)
        self.assertIsNone(self.card())
        self.assertFalse(self.demo.finish(True)["demonstrated"])
        self.now += 5.
        self.robot_blue("S4")
        self.assertAlmostEqual(self.demo.recovery["elapsed_s"],7.)
        self.assertFalse(self.demo.finish(False)["demonstrated"])
        self.robot_blue("S2")
        self.robot_blue("S3")
        result = self.demo.finish(True)
        self.assertTrue(result["demonstrated"])
        self.assertEqual(json.loads((self.folder/"collaboration-result.json").read_text(encoding="utf8")),
                         result)
        logs = [json.loads(line) for line in (self.folder/"collaboration.jsonl").read_text(encoding="utf8").splitlines()]
        self.assertEqual([r["turn"] for r in logs if r["event"]=="plan_ready"],
                         ["place_green","move_blues","remove_blue"])
        self.assertEqual(sum(r["event"]=="s4_rebuilt" for r in logs),1)
        self.assertTrue(all(not r["motion_authorized"] and not r["entry_authorized"] for r in logs))
