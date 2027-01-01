"""Offline tests. Real sockets on loopback only. No motion client or camera hardware."""
import json
import time
import unittest
from pathlib import Path
from contextlib import nullcontext
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from websockets.sync.client import connect

from holosync.quest_stack_operator import QuestOperator
from holosync.quest_stack_evidence import cross_check, marker_targets
from holosync.stack9_operator import operator_session, current_operator, display_action, display_transfer
from holosync.stack9_shared import Stack9Session
from tools import rizon_stack9_quest as launcher
from tools import stack9_takeover as takeover
from tools.rizon_stack9 import load_layout, LAYOUTS
from holosync.stack9_scene import StationaryScene


def command(snapshot, action):
    op = snapshot["stack9_operator"]
    return dict(type="stack9_command",request_id="test"+action,protocol_version=1,
                color_sort_session_id=snapshot["color_sort_session_id"],decision=action,
                expected_revision=snapshot["revision"],operation_id=op["prompt_id"],object_id=op["ticket"])


class LauncherTests(unittest.TestCase):
    base = ["--bind","127.0.0.1","--quest-host","127.0.0.1"]

    def test_surveyed_panel_requires_explicit_nonspatial_context(self):
        common = self.base+["--layout","surveyed","--panel-only"]
        for bad in (["--demo"], ["--sensors"], ["--run","--pose-config","foo.json"],
                    ["--check","--preview"], ["--run","--s1-session","old"],
                    ["--check","--enable"], ["--run","--show-markers"]):
            with self.subTest(bad=bad), patch("sys.stderr"), self.assertRaises(SystemExit):
                launcher.parse(common+bad)
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            launcher.parse(self.base+["--panel-only","--run"])
        for mode in ("--run","--check"):
            args = launcher.parse(common+[mode])
            flags = launcher.station_args(args)
            self.assertIn(mode,flags)
            self.assertIn("--digital-twin",flags)
            self.assertIn("--stack9-trial",flags)
            self.assertNotIn("--s1-session",flags)
            self.assertNotIn("--enable",flags)
            self.assertEqual(flags[flags.index("--layout")+1],"surveyed")
            self.assertEqual("--share-host" in flags,mode=="--run")

    def test_panel_uses_identity_only_and_refuses_stale_selection(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/"preview.json"
            session = path.parent/"session"
            report = session/"calibration_v2"/"quest-test"/"W"/"abc"/"calibration_report.json"
            report.parent.mkdir(parents=True)
            (session/"devices").mkdir()
            capture = dict(kind="quest_stack_capture",capture_finished_utc="now",station_id="station01",
                           workcell_calibration_id="current",ots_reference_id="world")
            layout = dict(station_id="station01",calibration_id="current",world_reference_id="world")
            path.write_text(json.dumps(dict(kind="quest_sensor_preview",schema_version=1,
                                 report=str(report.relative_to(path.parent)),calibration_id="abc")))
            (session/"session.json").write_text(json.dumps(capture))
            (session/"devices"/"index.json").write_text(json.dumps({"quest-test":"poses.jsonl"}))
            report.write_text(json.dumps(dict(device_id="quest-test",calibration_id="abc",
                                  ots_reference_id="world",session=str(session),result="CALIBRATION_REJECTED")))
            self.assertEqual(launcher.panel_device_id(path,layout),"quest-test")
            with self.assertRaises(ValueError):
                launcher.panel_device_id(path,dict(layout,world_reference_id="obsolete"))
            (session/"devices"/"index.json").write_text(json.dumps({"quest-other":"poses.jsonl"}))
            with self.assertRaises(ValueError):
                launcher.panel_device_id(path,layout)

    def test_panel_uses_real_launcher_with_no_mount_or_legacy_session(self):
        common = self.base+["--layout","surveyed","--panel-only"]
        layout,cfg = launcher.rehearsal_context()
        with patch.dict(launcher.stack9.LAYOUTS,{"surveyed":"new"}), \
                patch.object(launcher.stack9,"load_layout",return_value=layout) as read, \
                patch.object(launcher.stack9,"configuration",return_value=cfg), \
                patch.object(launcher,"panel_device_id",return_value="quest-test"), \
                patch.object(launcher,"QuestStackPose",side_effect=AssertionError("production pose")), \
                patch.object(launcher,"PreviewPose",side_effect=AssertionError("preview pose")), \
                patch.object(launcher,"commissioning",return_value=0) as check, \
                patch.object(launcher.stack9,"main",return_value=2) as run:
            self.assertEqual(launcher.main(common+["--check"]),0)
            read.assert_called_once_with("new")
            args,op,_ = check.call_args.args
            self.assertEqual(op.panel_device_id,"quest-test")
            self.assertIsNone(op.poses)
            self.assertTrue(args.check)
            run.assert_not_called()
            self.assertEqual(launcher.main(common+["--run","--enable"]),2)
            flags, = run.call_args.args
            self.assertIn("--enable",flags)
            self.assertNotIn("--s1-session",flags)
            self.assertIsNone(current_operator.get())

    def test_panel_layout_only_in_preview_and_explicit_site_markers(self):
        from holosync.quest_stack_preview import preview_targets, survey_preview
        from holosync.workcell_registration import measurement_digest
        option = ["--survey-layout","preview.json"]
        for mode in ("--run","--check","--sensors","--demo"):
            with self.subTest(mode=mode), patch("sys.stderr"), self.assertRaises(SystemExit):
                launcher.parse(self.base+[mode]+option)
        args = launcher.parse(self.base+["--sensors","--preview"]+option)
        self.assertFalse(args.show_markers)
        layout = load_layout(Path(__file__).resolve().parents[1]/"configs/rgb_stack12.example.json")
        layout.update(layout_kind="survey_preview",motion_authorized=False,work_surface_offset_m=0.)
        with TemporaryDirectory() as d:
            path = Path(d)/"preview.json"
            path.write_text(json.dumps(layout))
            (path.parent/"geometry.json").write_text(json.dumps(dict(motion_authorized=False,
                issues=[],profile_digest=measurement_digest(layout))))
            loaded = survey_preview(path,layout)
            targets = preview_targets(SimpleNamespace(layout=loaded),np.eye(4),None)
            self.assertEqual([x["site"] for x in targets],["S1","S2","S3","S4"])
            for target,s in zip(targets,layout["sites"]):
                expected = s["surface_center_xyz"]+np.array(layout["table_normal_xyz"])*.01475
                np.testing.assert_allclose(target["position"],expected)
            with self.assertRaises(ValueError):
                survey_preview(path,dict(layout,world_reference_id="other"))
            layout["sites"][1]["surface_center_xyz"][0] += .001
            path.write_text(json.dumps(layout))
            with self.assertRaises(ValueError):
                survey_preview(path,layout)

    def test_cli_demo_no_launch(self):
        with patch.object(launcher.stack9,"main",side_effect=AssertionError("station started")), \
                patch.object(launcher.stack9,"load_layout",side_effect=AssertionError("real sites")), \
                patch.object(launcher.stack9,"configuration",side_effect=AssertionError("real cameras")), \
                patch.object(launcher,"QuestStackPose",side_effect=AssertionError("real mount")), \
                patch.object(launcher,"commissioning",return_value=0) as start:
            self.assertEqual(launcher.main(self.base+["--demo"]),0)
        _,op,cfg = start.call_args.args
        self.assertEqual(op.mode,"DEMO")
        self.assertIsNone(op.poses)
        self.assertNotEqual(op.layout["frame"],"ots_world")
        self.assertFalse(cfg["world_reference"]["transform_available"])
        self.assertNotIn("world_reference_id",op.layout)

    def test_non_demo_rejects_mismatched_station(self):
        for mode in ("--sensors","--check","--run"):
            with self.subTest(mode=mode), patch.object(launcher.stack9,"load_layout",return_value={}), \
                    patch.object(launcher.stack9,"configuration",side_effect=ValueError("wrong world")) as check, \
                    patch.object(launcher,"rehearsal_context",side_effect=AssertionError("fallback to demo")), \
                    patch.object(launcher,"commissioning",side_effect=AssertionError("monitor started")), \
                    patch.object(launcher.stack9,"main",side_effect=AssertionError("station started")):
                self.assertEqual(launcher.main(self.base+[mode]),2)
                check.assert_called_once()

    def test_preview_only_from_sensor_entry_and_no_station_trial(self):
        for mode in ("--demo","--run","--check"):
            with self.subTest(mode=mode),patch("sys.stderr"),self.assertRaises(SystemExit):
                launcher.parse(self.base+[mode,"--preview"])
            with self.subTest(mode=mode),patch("sys.stderr"),self.assertRaises(SystemExit):
                launcher.parse(self.base+[mode,"--show-markers"])
        self.assertFalse(launcher.parse(self.base+["--sensors","--preview"]).show_markers)
        self.assertTrue(launcher.parse(self.base+["--sensors","--preview","--show-markers"]).show_markers)
        with patch("sys.stderr"),self.assertRaises(SystemExit):
            launcher.parse(self.base+["--sensors","--preview","--pose-config","other.json"])
        layout,cfg = launcher.rehearsal_context()
        with patch.object(launcher.stack9,"main",side_effect=AssertionError("motion entry")), \
                patch.object(launcher.stack9,"load_layout",side_effect=AssertionError("legacy layout")), \
                patch.object(launcher.stack9,"configuration",return_value=cfg), \
                patch("tools.quest_stack_pose.active_workcell",return_value={}), \
                patch.object(launcher,"preview_layout",return_value=layout), \
                patch.object(launcher,"PreviewPose",return_value=nullcontext(object())), \
                patch.object(launcher,"commissioning",return_value=0) as start:
            self.assertEqual(launcher.main(self.base+["--sensors","--preview","--with-fixed"]),0)
            self.assertEqual(start.call_args.args[1].mode,"PREVIEW")
            self.assertTrue(start.call_args.args[0].with_fixed)


class Tests(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        self.layout = load_layout(Path(__file__).resolve().parents[1]/"configs/rgb_stack12.example.json")
        self.cfg = dict(fusion=dict(quality_threshold=.55,fusion_radius_m=.014,scene_max_age_s=.75),
            world_reference=dict(calibration_id=self.layout["calibration_id"],
                                 ots_from_workcell=dict(position=[.1,0,0],rotation=[0,0,0,1])))
        self.op = QuestOperator(self.layout,self.cfg,quest_host="127.0.0.1",mode="LIVE",camera_port=0,telemetry_port=0)
        self.faux = SimpleNamespace(remote_address=("127.0.0.1",10000))
        self.op.board = Stack9Session(self.root,self.layout).board
        self.move = dict(site="S2",color="green",layer=2,object_id="green-6",
                         source_center_ots_m=[.33,.015,.032], place_center_ots_m=[.35,.047,.49])

    def pair(self):
        self.op.connect(self.faux,"quest-test")
        self.op.subscribe(self.faux)
        self.assertFalse(self.op.pair("not correct"))
        self.assertTrue(self.op.pair(self.op.code))

    def test_preview_targets_follow_only_fresh_live_observations_and_no_legacy_sites(self):
        op = self.op
        op.mode = "PREVIEW"
        op.override = ("SENSORS","Preview","No goals")
        op.poses = SimpleNamespace(view=lambda *_:(op.ots,"w"),device_id="quest-test",spec={"calibration_id":"trial"})
        self.pair()
        t = time.perf_counter()
        key = dict(device_id=op.device,world_id="w",session_id="test",sequence=2)
        status = dict(**key,active=True,message="OK",count=2)
        op.vision = SimpleNamespace(status=lambda:status,telemetry=object())
        def current():
            page = op.snapshot()["stack9_operator"]
            self.assertEqual(page["phase"],"SENSORS")
            self.assertEqual(page["allowed"],[])
            self.assertEqual(page["markers_valid"],bool(page["targets"]))
            return page["targets"]
        self.assertEqual(current(),[])
        op.observe(dict(**key,observed_at_s=t,rgb_host_s=t,depth_host_s=t,detections=[
            dict(position=[.33,.01,.2],color="green",quality=.85),
            dict(position=[.21,.02,.4],color="red",quality=.3)]))
        self.assertEqual(current(),[])
        op.show_markers = True
        self.assertEqual(len(current()),1)
        np.testing.assert_allclose(current()[0]["position"],[.33,.01,.2])
        status["sequence"] += 1
        self.assertEqual(current(),[])
        op.preview_fixed = True
        with operator_session(op):
            scene = StationaryScene(self.layout,max_age_s=.75)
        frame = dict(frame_id="ots_world",calibration_id=self.layout["calibration_id"],
                     observed_at_s=time.monotonic()-.02,tracks=[
                         dict(color="green",object_id="cube-3",xyz_mm=[320,15,32]),
                         dict(color="red",object_id="bad",xyz_mm=[520,15,32],visible=False)])
        scene.recent.append(frame)
        self.assertEqual(len(current()),1)
        np.testing.assert_allclose(current()[0]["position"],[.22,.015,.032])
        frame["tracks"].extend(dict(color="blue",object_id=f"cube-{i}",xyz_mm=[320,15,i*40])
                               for i in range(4,16))
        op.show_markers = False
        self.assertEqual(current(),[])
        op.show_markers = True
        self.assertEqual([t["site"] for t in current()],[f"cube-{i}" for i in range(3,15)])
        frame["tracks"][0]["visible"] = False
        self.assertEqual([t["site"] for t in current()],[f"cube-{i}" for i in range(4,16)])
        frame["observed_at_s"] -= 1
        self.assertEqual(current(),[])
        frame.update(observed_at_s=time.monotonic(),calibration_id="obsolete")
        self.assertEqual(current(),[])
        op.poses.view=lambda *_:(_ for _ in ()).throw(ValueError("lost OTS"))
        self.assertEqual(current(),[])

    def test_panel_prompts_are_separate_from_spatial_evidence(self):
        op = QuestOperator(self.layout,self.cfg,quest_host="127.0.0.1",mode="LIVE",panel_device_id="quest-test")
        op.board = self.op.board
        self.op = op
        with self.assertRaises(ValueError):
            op.connect(self.faux,"quest-other")
        self.pair()
        op.vision = SimpleNamespace(status=lambda:dict(message="Quest local only / no OTS", active=False))
        op.observe(dict(device_id="quest-test",detections=[{"color":"blue"}]))
        self.assertIsNone(op.evidence)
        self.assertEqual(op.fixed_observations(1.,1.),[])
        op.board.update_task("PROCESSING",move=self.move)
        with self.assertRaises(ValueError):
            op.receive(self.faux,command(op.snapshot(),"START"))
        op.board.update_task("HUMAN_TAKEOVER")
        with op.waiting(("DONE",)):
            current = op.snapshot()
            info = current["stack9_operator"]
            self.assertFalse(info["markers_valid"])
            self.assertEqual(info["targets"],[])
            self.assertEqual(info["ots"],"OFF")
            self.assertIn("local only",info["sensor"])
            self.assertIn("PC image",info["detail"])
            op.receive(self.faux,command(current,"DONE"))
            self.assertEqual(op.consume()[1],"DONE")
        op.board.update_task("READY",move=self.move)
        op.ready(self.move)
        with op.waiting(("RESUME","RESUME ONE")):
            current = op.snapshot()
            self.assertFalse(current["stack9_operator"]["targets"])
            op.receive(self.faux,command(current,"RESUME"))
            self.assertEqual(op.consume()[1],"RESUME")

    def test_no_implicit_authority(self):
        with self.assertRaises(ValueError):
            self.op.connect(SimpleNamespace(remote_address=("127.0.0.3",0)),"quest-test")
        self.op.poses = SimpleNamespace(device_id="quest-test")
        with self.assertRaises(ValueError):
            self.op.connect(self.faux,"other")
        self.pair()
        with self.assertRaises(ValueError):
            with self.op.waiting(("RESUME",)):
                self.fail()
        self.op.board.update_task("PROCESSING",move=self.move)
        running = self.op.snapshot()
        self.assertFalse(running["stack9_operator"]["allowed"])
        self.assertEqual(running["stack9_operator"]["phase"],"RUNNING")
        for word in ("START","CANCEL","RESUME ONE","DONE","RESUME"):
            with self.assertRaises(ValueError):
                self.op.receive(self.faux,command(running,word))
        self.assertTrue(self.op.connection("quest-test"))
        self.assertIsNone(self.op.connection("other"))

    def test_one_shot_revision_reconnect_and_expiry(self):
        self.pair()
        op = self.op
        op.board.update_task("READY",move=self.move)
        op.ready(self.move)
        with op.waiting(("RESUME","RESUME ONE")):
            current = command(op.snapshot(),"RESUME ONE")
            for change in (dict(object_id="old"),dict(decision="DONE"),dict(expected_revision=True),
                           dict(expected_revision=999),dict(color_sort_session_id="old"),dict(operation_id="old")):
                with self.assertRaises(ValueError):
                    op.receive(self.faux,dict(current,**change))
            op.tickets[0]=(current["object_id"],time.monotonic()-2.1)
            with self.assertRaises(ValueError):
                op.receive(self.faux,current)
            fresh = command(op.snapshot(),"RESUME ONE")
            receipt = op.receive(self.faux,fresh)
            op.disconnect(self.faux)
            self.assertFalse(op.expire(receipt))
            self.assertIsNone(op.consume())
            self.pair()
            with self.assertRaises(ValueError):
                op.receive(self.faux,fresh)
            latest = command(op.snapshot(),"RESUME ONE")
            ticket = op.receive(self.faux,latest)
            self.assertEqual(op.consume()[1],"RESUME ONE")
            self.assertTrue(op.expire(ticket))
            with self.assertRaises(ValueError):
                op.receive(self.faux,latest)
        self.assertIsNone(op.consume())
        self.assertFalse(op.snapshot()["stack9_operator"]["allowed"])

    def test_reporter_named_and_final_no_motion(self):
        with operator_session(self.op):
            session = Stack9Session(self.root,self.layout,host="127.0.0.1")
            session.transport.publish = lambda:None
            self.pair()
            request = dict(scope="support",items=[dict(site="S2")])
            session.update("HUMAN_TAKEOVER",review=request)
            with self.op.waiting(("DONE",)):
                self.op.receive(self.faux,command(self.op.snapshot(),"DONE"))
                cutoff = self.op.consume()[0]
            session.report(request,cutoff)
            self.assertIn("quest/quest-test",session.board.snapshot()["stack9"]["last_report"]["reporters"])
            session.update("HUMAN_TAKEOVER")
            question = session.ask(time.monotonic()-.01)
            with self.op.waiting(("DONE",)):
                snap = self.op.snapshot()
                self.assertTrue(snap["stack9_operator"]["final_review"])
                self.op.receive(self.faux,command(snap,"DONE"))
                stamp = self.op.consume()[0]
            summary = session.confirm(question,stamp)
            self.assertTrue(summary["complete"])
            self.assertFalse(summary["stack9"]["motion_authorized"])
            self.assertIn("quest/quest-test",summary["stack9"]["human_evidence"]["reporters"])
            self.assertEqual(self.op.actor(stamp+1),"station-console")
        self.assertIsNone(current_operator.get())

    def test_color_time_and_ambiguity_gates(self):
        f = dict(frame_id="ots_world",calibration_id=self.layout["calibration_id"],observed_at_s=19.94,
                 tracks=[dict(object_id="g",color="green",xyz_mm=[300.,15.,32.])])
        row = dict(sequence=1,observed_at_s=19.90,device_id="q",world_id="w",session_id="test",
                   rgb_host_s=19.95,depth_host_s=19.90,
                   detections=[dict(color="green",position=[.201,.015,.032],quality=.7)])
        def check():
            return cross_check(row,[f],self.layout,self.op.ots,self.op.fusion,20.)
        self.assertAlmostEqual(check()["observations"][0]["residual_mm"],1.)
        self.assertFalse(check()["control_input"])
        f["observed_at_s"]=19.82
        self.assertEqual(check()["matched"],0)
        f["observed_at_s"]=19.94
        f["tracks"].append(dict(f["tracks"][0],object_id="g2"))
        self.assertEqual(check()["observations"][0]["status"],"ambiguous")
        f["tracks"].pop()
        row["detections"][0]["quality"]=.3
        self.assertEqual(check()["observations"][0]["status"],"low_quality")
        row["detections"][0].update(quality=.8,color="blue")
        self.assertEqual(check()["matched"],0)
        self.assertEqual(f["tracks"][0]["xyz_mm"],[300.,15.,32.])

    def test_motion_displays_only_committed_current_endpoint_without_controls(self):
        op = self.op
        self.pair()
        op.poses = SimpleNamespace(view=lambda *_:(op.ots,"w"))
        op.vision = SimpleNamespace(status=lambda:dict(message="OK",active=False),telemetry=object())
        path = object()
        def read():
            report = op.snapshot()["stack9_operator"]
            self.assertFalse(report["allowed"])
            self.assertFalse(report["ticket"])
            self.assertEqual(report["markers_valid"],bool(report["targets"]))
            return [(t["site"],t["layer"]) for t in report["targets"]]
        with operator_session(op):
            self.assertEqual(read(),[])
            op.board.update_task("PROCESSING",move=self.move)
            self.assertEqual(read(),[])
            display_transfer(path,self.move)
            display_action(object(),"above_source")
            self.assertEqual(read(),[])
            for action in ("power","open_empty","raise_at_home","above_source","down_to_source"):
                display_action(path,action)
                self.assertEqual(read(),[("SRC",0)])
            for action in ("grip","lift_loaded","carry","lower_to_support"):
                display_action(path,action)
                self.assertEqual(read(),[("S2",2)])
            for action in ("release","withdraw","return_overhead","unrecognized"):
                display_action(path,action)
                self.assertEqual(read(),[])
            display_transfer(path,dict(self.move,object_id="another"))
            display_action(path,"above_source")
            self.assertEqual(read(),[])
            display_transfer(path,self.move)
            display_action(path,"carry")
            op.board.update_task("VERIFYING",move=self.move)
            self.assertEqual(read(),[])
            display_transfer()
            self.assertIsNone(op.display_step)

    def test_no_overview_or_stale_step_when_a_prompt_has_no_named_action(self):
        op = self.op
        def marks(card,guidance):
            op.review(card,guidance)
            targets = marker_targets(self.layout,"TAKEOVER",op.review_card,op.move,np.eye(4))
            return [(t["site"],t["layer"]) for t in targets]
        references = [dict(kind="site",xyz_mm=(np.asarray(s["surface_center_xyz"])*1000).tolist())
                      for s in self.layout["sites"]]
        self.assertEqual(marks(dict(selected=self.move),dict(category="vision",markers=references)),[])
        self.assertEqual(marks({},dict(category="other")),[])
        s = self.layout["sites"][2]
        xyz = np.asarray(s["surface_center_xyz"])+1.5*self.layout["cube_side_m"]*np.array(self.layout["table_normal_xyz"])
        self.assertEqual(marks({},dict(category="stack_check",markers=[dict(kind="site",xyz_mm=xyz*1000)])),
                         [(s["id"],2)])
        self.assertEqual(marks(dict(review_request=dict(scope="support",items=[dict(site="S2")])),
                               dict(category="support_check",markers=references)),[("S2",2)])
        all_sites = [s["id"] for s in self.layout["sites"]]
        q = dict(scope="whole_task",sites=all_sites)
        self.assertEqual(marks(dict(review_request=q),dict(category="task_confirmation")),[(s,3) for s in all_sites])
        task = dict(self.move,site="S2",layer=3,color="blue")
        self.assertEqual(marks(dict(review_request=q),dict(category="manual_fallback",manual_task=task,
                         markers=[dict(kind="source",xyz_mm=[300,14,45])])),[("SRC",0),("S2",3)])
        self.assertEqual(marks(dict(selected=self.move),dict(category="manual",manual_move=True,
                         markers=[dict(kind="source",xyz_mm=[300,14,45]),dict(kind="stage",xyz_mm=[400,14,45])])),
                         [("SRC",0),("STAGE",1)])
        self.assertEqual(marks(dict(selected=self.move),dict(category="twin_clearance",manual_move=False,
                         markers=[dict(kind="source",xyz_mm=[300,14,45])])),[])
        self.assertFalse(op.review_card["manual_move"])
        self.assertEqual([m["site"] for m in marker_targets(self.layout,"READY",{},self.move,np.eye(4))],["SRC"])

    def test_anchors_bound_to_camera_world_and_loss(self):
        op = self.op
        self.pair()
        op.poses = SimpleNamespace(view=lambda *_:(op.ots,"w"))
        op.board.update_task("HUMAN_TAKEOVER",move=self.move)
        op.review(dict(selected=self.move,assistance=dict(self.move,source_mm=[330,15,32])),
                  dict(category="twin_clearance",manual_move=True,markers=[dict(kind="source",xyz_mm=[330,15,32])]))
        t = time.perf_counter()
        identity = dict(device_id=op.device,world_id="w",session_id="test",sequence=1)
        state = dict(**identity,active=True,message="OK",count=1,workcell_from_world=np.eye(4).tolist())
        op.vision = SimpleNamespace(status=lambda:state,telemetry=object())
        with operator_session(op):
            scene = StationaryScene(self.layout,max_age_s=.75)
        scene.recent.append(dict(frame_id="ots_world",calibration_id=self.layout["calibration_id"],
                         observed_at_s=time.monotonic()-.02,tracks=[dict(color="green",object_id="a",xyz_mm=[330,15,32])]))
        self.assertEqual(op.fixed_observations(t,t-.05)[0]["object_id"],"a")
        op.observe(dict(**identity,observed_at_s=t-.05,rgb_host_s=t,depth_host_s=t-.05,detections=[]))
        with op.waiting(("DONE","ALL")):
            report = op.snapshot()["stack9_operator"]
            self.assertIn("Manual placement",report["title"])
            self.assertTrue(report["markers_valid"])
            np.testing.assert_allclose(report["targets"][0]["position"],[.23,.015,.032])
            np.testing.assert_allclose(report["targets"][1]["position"],[.25,.047,.49])
            self.assertIn("Match 0",report["sensor"])
            op.observe(None)
            # Loss of depth alone does not invalidate a fresh independently tracked display.
            self.assertTrue(op.snapshot()["stack9_operator"]["markers_valid"])
            self.assertNotIn("Match 0",op.snapshot()["stack9_operator"]["sensor"])
            op.poses.view=lambda *_:(_ for _ in ()).throw(ValueError("lost tracking"))
            self.assertFalse(op.snapshot()["stack9_operator"]["markers_valid"])
        self.assertFalse(marker_targets(self.layout,"RUNNING",{},self.move,op.ots))

    def test_loopback_live_prompt(self):
        self._loopback_live_prompt()
        self.assertFalse((self.root/"quest_recording").exists())

    def test_recorded_prompt_and_consumed_decisions_exclude_credentials(self):
        self.op.record_quest = True
        self._loopback_live_prompt()
        directory = self.root/"quest_recording"
        raw = (directory/"events.jsonl").read_text(encoding="utf-8")
        for key in ("pair_code", "prompt_id", "ticket", "operation_id"):
            self.assertNotIn('"'+key+'"',raw)
        events = [json.loads(line) for line in raw.splitlines()]
        for name in ("decision_received","accepted"):
            self.assertEqual([e["decision"] for e in events if e["event"]==name],["DONE","RESUME"])
        self.assertTrue(any(e["event"]=="panel_sent" and e["panel"]["phase"]=="COMPLETE" for e in events))
        self.assertIsNone(json.loads((directory/"summary.json").read_text())["error"])

    def _loopback_live_prompt(self):
        op = self.op
        sock = None
        def recv_until(predicate):
            for _ in range(30):
                response = json.loads(sock.recv(timeout=3))
                if predicate(response):
                    return response
            self.fail("Missing station response")
        def code(_):
            nonlocal sock
            sock = connect(f"ws://127.0.0.1:{session.transport.port}",proxy=None)
            self.addCleanup(sock.close)
            sock.send(json.dumps(dict(type="hello",device_id="quest-test",protocol_version=1)))
            recv_until(lambda x:x["type"]=="snapshot")
            sock.send(json.dumps(dict(type="color_sort_snapshot",request_id="1",protocol_version=1)))
            op_view = recv_until(lambda x:"stack9_operator" in x)["stack9_operator"]
            self.assertFalse(op_view["paired"])
            return op_view["pair_code"]
        with operator_session(op),patch("builtins.input",side_effect=code):
            session = Stack9Session(self.root,self.layout,host="127.0.0.1",port=0)
            with session:
                session.update("HUMAN_TAKEOVER")
                with op.waiting(("DONE","ALL")):
                    snap = recv_until(lambda x:"DONE" in x.get("stack9_operator",{}).get("allowed",[]))
                    cmd = command(snap,"DONE")
                    sock.send(json.dumps(cmd))
                    deadline = time.monotonic()+2
                    while op.consume() is None:
                        if time.monotonic()>deadline:
                            self.fail("No command received")
                        time.sleep(.01)
                    recv_until(lambda x:x["type"]=="stack9_ack")
                    sock.send(json.dumps(cmd))
                    recv_until(lambda x:x["type"]=="error")
                session.update("READY",move=self.move)
                op.ready(self.move)
                sent = False
                def key():
                    nonlocal sent
                    if op.allowed and not sent:
                        ev = recv_until(lambda x:"RESUME" in x.get("stack9_operator",{}).get("allowed",[]))
                        sock.send(json.dumps(command(ev,"RESUME")))
                        sent = True
                    if sent and time.monotonic()>deadline+3:
                        raise TimeoutError()
                self.assertIsInstance(takeover.prompt(key,"RESUME"),float)
                session.verified()
                snap = recv_until(lambda x:x.get("complete"))
                self.assertEqual(snap["stack9_operator"]["phase"],"COMPLETE")
            self.assertFalse(session.transport.thread.is_alive())
            self.assertIsNone(session.transport.error)
        self.assertNotIn("pair_code",(self.root/"quest-operator.jsonl").read_text())

    def test_station_launcher_flags(self):
        base = ["--bind","127.0.0.1","--quest-host","127.0.0.1"]
        self.assertFalse(launcher.parse(base+["--run"]).record_quest)
        archive = launcher.parse(base+["--run","--enable","--layout","surveyed",
            "--collaboration-demo","--candidate-overlay","--collision-demo","--twin-preview","--record-quest"])
        self.assertTrue(archive.record_quest)
        self.assertNotIn("--record-quest",launcher.station_args(archive))
        live = launcher.station_args(launcher.parse(base+["--run","--enable"]))
        for flag in ("--digital-twin","--layout","between-tags","--stack9-trial","--enable"):
            self.assertIn(flag,live)
        check = launcher.station_args(launcher.parse(base+["--check"]))
        self.assertNotIn("--enable",check)
        self.assertNotIn("--run",check)
        self.assertNotIn("--resume-session",live)

    def test_windows_clocks_and_same_row_for_depth_and_rgb(self):
        self.pair()
        op = self.op
        scene = SimpleNamespace(recent=[],layout=self.layout)
        op.watch(scene)
        scene.recent.append(dict(frame_id="ots_world",calibration_id=self.layout["calibration_id"],
              observed_at_s=20.92,tracks=[dict(object_id="a",color="blue",xyz_mm=[110,40,80])]))
        with patch("holosync.quest_stack_operator.time.monotonic",return_value=21.), \
                patch("holosync.quest_stack_operator.time.perf_counter",return_value=21.155):
            choices = op.fixed_observations(21.08,21.025)
            self.assertEqual(len(choices),1)
            self.assertAlmostEqual(choices[0]["fixed_at_s"],21.075)
            np.testing.assert_allclose(choices[0]["position"],[.01,.04,.08])
            row=dict(device_id=op.device,session_id="test",world_id="w",sequence=22,observed_at_s=21.025,
                     rgb_host_s=21.08,depth_host_s=21.025,support=[dict(object_id="a")],
                     detections=[dict(color="blue",position=choices[0]["position"],quality=.95)])
            op.observe(row)
            self.assertEqual(op.evidence["matched"],1)
            self.assertEqual(len(op.evidence["support"]),1)
            scene.recent.clear()  # A transfer invalidates the fixed-camera observation.
            op.observe(row)
            self.assertEqual(op.evidence["matched"],0)
            self.assertFalse(op.evidence["support"])

    def test_stopped_prompt_may_expire_or_be_superseded(self):
        op = self.op
        self.pair()
        op.board.update_task("HUMAN_TAKEOVER")
        with op.waiting(("DONE","ALL")):
            cmd = command(op.snapshot(),"ALL")
            op.expires = time.monotonic()-1.
            with self.assertRaises(ValueError):
                op.receive(self.faux,cmd)
            new = command(op.snapshot(),"DONE")
            self.assertNotEqual(cmd["operation_id"],new["operation_id"])
            op.receive(self.faux,new)
            op.board.update_task("VERIFYING")
            self.assertIsNone(op.consume())
        op.board.update_task("READY",move=self.move)
        with op.waiting(("RESUME","RESUME ONE")):
            with self.assertRaises(ValueError):
                op.receive(self.faux,cmd)
            receipt = op.receive(self.faux,command(op.snapshot(),"RESUME ONE"))
            receipt["received"] -= 1.
            self.assertIsNone(op.consume())

    def test_named_release_only_marks_requested_stack_and_empty_source(self):
        self.pair()
        op = self.op
        q = dict(scope="release_stack",items=[dict(site="S4")],source_mm=[220.,18.,68.])
        op.board.update_task("HUMAN_TAKEOVER",review=q)
        op.review(dict(selected=self.move,review_request=q),dict(category="release_stack"))
        with op.waiting(("DONE",)):
            view = op.snapshot()["stack9_operator"]
            self.assertIn("S4",view["title"])
            self.assertIn("EMPTY",view["detail"])
            self.assertFalse(view["final_review"])
            marks = marker_targets(self.layout,"TAKEOVER",op.review_card,op.move,np.eye(4))
            self.assertEqual([(t["site"],t["layer"]) for t in marks],[("EMPTY",0),("S4",3)])

    def test_covered_base_done_only_confirms_one_stack_and_uses_its_measured_marker(self):
        from holosync.stack9_shared import ColorSortError
        from tools.stack9_review_display import takeover_guidance
        from tools.stack9_review_notice import _content
        item = dict(site="S3",color="red",layer=1,xyz_mm=[302.,17.,70.],upper_mm=[301.,46.,68.])
        question = dict(scope="covered_base",site="S3",items=[item],
                        motion_authorized=False,entry_authorized=False)
        card = dict(review_request=question,selected=self.move,reason="Ambiguous or duplicate red location")
        guidance = takeover_guidance(self.layout, **card)
        self.assertEqual(guidance["category"],"covered_base")
        self.assertIn("S3",guidance["title"])
        self.assertIn("请勿搬块",guidance["title"])
        self.assertFalse(guidance["manual_move"])
        self.assertEqual([m["xyz_mm"] for m in guidance["markers"]],[item["xyz_mm"]])
        self.assertEqual(_content(question)[1][0][0],"S3")
        with operator_session(self.op):
            session = Stack9Session(self.root,self.layout,host="127.0.0.1")
            session.transport.publish = lambda:None
            self.pair()
            self.op.enable_twin_preview()
            self.op.twin.hold = {"old":"old risk"}
            session.update("HUMAN_TAKEOVER",review=question,reason=card["reason"])
            self.op.review(card,guidance)
            self.assertIsNone(self.op.twin.hold)
            self.assertFalse(self.op.move)
            with self.op.waiting(("DONE",)):
                snap = self.op.snapshot()
                panel = snap["stack9_operator"]
                self.assertEqual(panel["allowed"],["DONE","CANCEL"])
                self.assertIn("CHECK ONLY | S3",panel["title"])
                self.assertIn("Do not move",panel["detail"])
                self.assertIn("READY before RESUME",panel["detail"])
                import textwrap
                self.assertLessEqual(len(textwrap.wrap(panel["detail"],width=48)),3)
                self.assertFalse(panel["step"])
                self.assertFalse(panel["final_review"])
                marks = marker_targets(self.layout,"TAKEOVER",self.op.review_card,self.op.move,np.eye(4))
                self.assertEqual([(m["site"],m["color"],m["layer"]) for m in marks],[("S3","red",1)])
                np.testing.assert_allclose(marks[0]["position"],np.asarray(item["xyz_mm"])*.001)
                self.op.receive(self.faux,command(snap,"DONE"))
                cutoff = self.op.consume()[0]
            with self.assertRaises(ColorSortError):
                session.report(dict(question,items=[dict(item,upper_mm=[301.,46.,99.])]),cutoff)
            answer = session.report(question,cutoff)
            self.assertEqual(answer["question"]["covered_base"],question)
            self.assertEqual(answer["question"]["sites"],["S3"])
            self.assertIn("quest/quest-test",answer["reporters"])
            self.assertGreaterEqual(answer["evidence"],answer["threshold"])
            self.assertFalse(answer["motion_authorized"] or answer["entry_authorized"])
            self.assertEqual(session.board.snapshot()["stack9"]["status"],"VERIFYING")
            self.assertFalse(session.board.snapshot()["complete"])
            with self.assertRaises(ColorSortError):
                session.report(question,cutoff)

    def test_covered_base_cannot_mix_columns_layers_or_grant_authority(self):
        from holosync.stack9_shared import ColorSortError
        item = dict(site="S3",color="red",layer=1,xyz_mm=[302.,17.,70.],upper_mm=[301.,46.,68.])
        question = dict(scope="covered_base",site="S3",items=[item],
                        motion_authorized=False,entry_authorized=False)
        for fields in (dict(site="S2"),dict(items=[item,item]),dict(items=[dict(item,layer=2)]),
                       dict(items=[dict(item,upper_mm=[0.,0.,float("nan")])]),
                       dict(motion_authorized=True),dict(entry_authorized=True)):
            with self.assertRaises(ColorSortError):
                self.op.board.update_task("HUMAN_TAKEOVER",review=dict(question,**fields))
        item["observed_at_s"] = 50.
        self.op.board.update_task("HUMAN_TAKEOVER",review=question)
        with self.assertRaises(ColorSortError):
            self.op.board.report_named(question,done_at_s=50.)
        self.assertTrue(self.op.board.report_named(question,done_at_s=51.))

    def test_wrong_pair_no_camera_ingress_and_local_input_wins(self):
        op = self.op
        op.connect(self.faux,"quest-test")
        op.subscribe(self.faux)
        self.assertFalse(op.snapshot()["camera_ingress"])
        self.assertIsNone(op.connection(op.device))
        self.assertTrue(op.pair(op.code))
        self.assertEqual(op.snapshot()["camera_ingress"],"quest_qcam")
        op.board.update_task("HUMAN_TAKEOVER")
        with operator_session(op):
            chars = iter([None,*"DONE","\r",None])
            cutoff = takeover.prompt(lambda: next(chars),"DONE")
        self.assertEqual(op.actor(cutoff),"station-console")
        self.assertFalse(op.snapshot()["stack9_operator"]["allowed"])

    def test_demo_default_and_whole_task_never_launch_station(self):
        layout,cfg = launcher.rehearsal_context()
        op = QuestOperator(layout,cfg,quest_host="127.0.0.1",mode="DEMO")
        with patch.object(launcher.stack9,"main",side_effect=AssertionError("station started")), \
                patch("tools.rizon_session.console_keys",return_value=nullcontext(lambda:None)), \
                patch.object(launcher.time,"sleep"):
            for first in ("DONE","ALL"):
                session = Stack9Session(self.root,layout)
                session.transport.publish=lambda:None
                op.board=session.board
                answers = [time.monotonic(),"RESUME"] if first=="DONE" else [(time.monotonic(),"ALL"),0.]
                def answer(key,word,**kwargs):
                    action = answers.pop(0)
                    return action if action else time.monotonic()+.01
                with patch.object(takeover,"prompt",side_effect=answer):
                    self.assertEqual(launcher.rehearsal(session,op),0)
                self.assertTrue(session.board.snapshot()["complete"])
                self.assertEqual(answers,[])

    def test_repair_only_from_the_wait_and_cancel_is_not_a_motion_request(self):
        op = self.op
        op.connect(self.faux,"quest-test")
        op.subscribe(self.faux)
        op.board.update_task("HUMAN_TAKEOVER")
        stream = iter([None,"P",*op.code,"\r"])
        sent = False
        def key():
            nonlocal sent
            if op.paired and not sent:
                op.receive(self.faux,command(op.snapshot(),"CANCEL"))
                sent=True
            return next(stream,None)
        with operator_session(op),self.assertRaises(KeyboardInterrupt):
            takeover.prompt(key,"DONE")
        self.assertTrue(sent)
        self.assertFalse(op.allowed)
        self.assertFalse(op.board.snapshot()["stack9"]["motion_authorized"])
