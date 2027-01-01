"""Read-only takeover hints. No cameras, network, VM or motion client."""
import unittest
from types import SimpleNamespace

import numpy as np

from holosync.quest_stack_evidence import marker_targets, task_text
from holosync.quest_stack_operator import QuestOperator
from tools.stack9_review_display import _details


LAYOUT = dict(layout_kind="surveyed_panels",cube_side_m=.0295,table_normal_xyz=[0.,1.,0.],
              layers_bottom_to_top=["red","green","blue"],
              sites=[dict(id=f"S{n}",surface_center_xyz=[n*.1,0.,1.]) for n in range(1,5)])
MOVE = dict(site="S2",layer=2,color="green",source_center_ots_m=[.02,.015,.999],
            place_center_ots_m=[.2,.04425,1.])
SOURCE = dict(kind="source",label="原取块处",xyz_mm=[20.,15.,999.])
POINT = dict(kind="concern",label="疑点",xyz_mm=[291.,190.,455.])


class ReviewPoints(unittest.TestCase):
    def shown(self, card, move=MOVE):
        transform = np.eye(4)
        transform[:3,3] = [.1,.01,0.]
        return marker_targets(LAYOUT,"TAKEOVER",card,move,transform)

    def test_surveyed_perimeter_marks_one_measured_concern_only(self):
        row = dict(tracks=[dict(color="red",object_id=f"cube-{i}",xyz_mm=[200.+i,15.,450.])
                           for i in (1,2)])
        reason = " | ".join(f"PICK AREA | cube-{i} red | panel seam | OTS mm" for i in (1,2))
        guidance = _details(LAYOUT,reason,inventory=row)
        self.assertEqual(len(guidance["markers"]),2)
        card = dict(category=guidance["category"],review_points=guidance["markers"])
        target, = self.shown(card)
        self.assertEqual((target["site"],target["layer"],target["color"]),("CHECK ONLY",0,"red"))
        np.testing.assert_allclose(target["position"],[.101,.005,.45])
        title, detail, label = task_text({},"TAKEOVER",card,MOVE,layout=LAYOUT)
        self.assertIn("CHECK ONLY",title)
        self.assertIn("Do not move",detail)
        self.assertEqual(label,"")

    def test_first_concern_beats_source_without_inheriting_source_color(self):
        card = dict(category="vision",review_points=[SOURCE, POINT])
        target, = self.shown(card)
        self.assertEqual((target["site"],target["color"]),("CHECK ONLY","area"))
        np.testing.assert_allclose(target["position"],[.191,.18,.455])
        card["review_points"] = [SOURCE]
        target, = self.shown(card)
        self.assertEqual((target["site"],target["color"]),("CHECK ONLY","green"))
        np.testing.assert_allclose(target["position"],[-.08,.005,.999])
        card["category"] = "twin_clearance"
        self.assertEqual(self.shown(card),[])

    def test_named_layers_site_and_manual_placement_have_priority(self):
        card = dict(category="vision",review_points=[POINT])
        for detail in (dict(sites=["S3"],named=[dict(site="S3",level=2)]),
                       dict(site_points=[[300.,44.25,1000.]])):
            target, = self.shown(dict(card,**detail))
            self.assertEqual((target["site"],target["layer"]),("S3",2))
            title,_,_ = task_text({},"TAKEOVER",dict(card,**detail),MOVE,layout=LAYOUT)
            self.assertNotIn("CHECK ONLY",title)
        task = dict(card,manual_move=True)
        self.assertEqual([t["site"] for t in self.shown(task)],["SRC","S2"])
        self.assertEqual([t["site"] for t in self.shown(dict(task,relocation=[80.,15.,999.]))],
                         ["SRC","STAGE"])
        self.assertEqual([t["site"] for t in marker_targets(LAYOUT,"READY",card,MOVE,np.eye(4))],["SRC"])
        self.assertEqual(marker_targets(LAYOUT,"RUNNING",card,MOVE,np.eye(4)),[])

    def test_no_invented_location_or_desktop_overview(self):
        refs = [(np.asarray(s["surface_center_xyz"])*1000).tolist() for s in LAYOUT["sites"]]
        for bad in (None, [], [1,2], [1,2,float("nan")], [1,2,"3"], [True,2,3]):
            card = dict(category="vision",site_points=refs,review_points=[dict(POINT,xyz_mm=bad)])
            self.assertEqual(self.shown(card),[])
        self.assertEqual(self.shown(dict(category="vision",site_points=refs)),[])

    def test_display_only_review_replaces_hints_on_prompt_change(self):
        layout = dict(LAYOUT,calibration_id="test")
        cfg = dict(fusion={},world_reference=dict(calibration_id="test",
                   ots_from_workcell=dict(position=[0.,0.,0.],rotation=[0.,0.,0.,1.])))
        display = SimpleNamespace(device_id="test",view=lambda *_:(np.eye(4),"world"))
        op = QuestOperator(layout,cfg,quest_host="127.0.0.1",mode="LIVE",panel_device_id="test",
                           display_poses=display)
        op.board = SimpleNamespace(snapshot=lambda:dict(revision=1,stack9=dict(status="HUMAN_TAKEOVER")),
                                   revision=1)
        op.vision = SimpleNamespace(status=lambda:dict(message="local only",active=False),telemetry=None)
        op.paired = True
        guidance = dict(category="vision",markers=[SOURCE,POINT])
        op.review(dict(selected=MOVE),guidance)
        self.assertEqual(op.snapshot()["stack9_operator"]["targets"],[])
        with op.waiting(("DONE",)):
            report = op.snapshot()["stack9_operator"]
            self.assertEqual([t["site"] for t in report["targets"]],["CHECK ONLY"])
            self.assertEqual(report["allowed"],["DONE","CANCEL"])
            self.assertFalse(report["step"])
        op.review({},dict(category="vision",markers=[]))
        with op.waiting(("DONE",)):
            self.assertEqual(op.snapshot()["stack9_operator"]["targets"],[])
        self.assertIsNone(op.poses)
        self.assertIsNone(op.evidence)
