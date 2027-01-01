"""In-process Stack9 task events, separate from motion authorizations."""
from copy import deepcopy
from contextlib import redirect_stdout, redirect_stderr, nullcontext
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from holosync.color_sort import ColorSortBoard, ColorSortError
from holosync.stack9_shared import Stack9Board, Stack9Session
from tools import rizon_stack9 as cli, stack9_takeover as tk


def layout():
    return cli.load_layout(Path(__file__).resolve().parents[1]/"configs/rgb_stack12.example.json")


class SharedTaskTests(unittest.TestCase):
    def setUp(self):
        self.board = Stack9Board(layout(),threshold=.8)

    def question(self):
        self.board.update_task("HUMAN_TAKEOVER",holds=[dict(site="S3",color="green")])
        return self.board.ask_whole_task(now=5.)

    def answer(self,q,actor="a",confidence=1.,when=6.):
        return self.board.confirm_whole_task(q,actor=actor,confidence=confidence,done_at_s=when)

    def test_reporter_gate_deduplicates_and_publishes_only_explicit_verdict(self):
        self.assertIsInstance(self.board,ColorSortBoard)
        q = self.question()
        self.assertFalse(self.answer(q,"a",.45))
        self.assertFalse(self.answer(q,"a",.4))
        partial = self.board.snapshot()
        self.assertFalse(partial["complete"])
        self.assertEqual(partial["stack9"]["human_evidence"]["evidence"],.45)
        self.assertTrue(self.answer(q,"b",.35,7.))
        state = self.board.snapshot()
        self.assertTrue(state["complete"])
        self.assertEqual(state["tracks"],[])
        self.assertFalse(state["scene_fresh"])
        self.assertEqual(state["progress"],{"red":4,"green":4,"blue":4})
        self.assertTrue(all(i["status"]=="succeed" for i in state["stack9"]["objects"]))
        self.assertEqual(state["stack9"]["human_evidence"]["threshold"],.8)
        self.assertEqual(state["stack9"]["held_conflicts"],[dict(site="S3",color="green")])
        self.assertFalse(state["stack9"]["camera_consensus"])
        self.assertFalse(state["stack9"]["motion_authorized"])
        self.assertFalse(state["stack9"]["entry_authorized"])
        with self.assertRaises(ColorSortError):
            self.answer(q)
        with self.assertRaises(ColorSortError):
            self.board.update_task("READY")

    def test_unbound_late_wrong_scope_and_cross_run_rejected(self):
        self.board.update_task("PROCESSING")
        with self.assertRaises(ColorSortError):
            self.board.ask_whole_task(now=1.)
        q = self.question()
        for args in (dict(when=5.),dict(when=float("nan")),dict(actor=" "),dict(actor=" a"),
                     dict(confidence=True),
                     dict(confidence=1.01),dict(confidence=float("nan"))):
            with self.assertRaises(ColorSortError):
                self.answer(q,**args)
        for change in (dict(session_id="other"),dict(sites=["S1"]),dict(revision=q["revision"]-1),
                       dict(scope="completed_stack"),dict(calibration_id="other"),dict(prompt_id="other")):
            with self.assertRaises(ColorSortError):
                self.answer(dict(q,**change))
        self.assertFalse(self.answer(q,confidence=.4))
        updated = self.question()
        with self.assertRaises(ColorSortError):
            self.answer(q)
        self.assertFalse(self.answer(updated,"b",.4))
        self.board.update_task("CANCELLED")
        with self.assertRaises(ColorSortError):
            self.answer(updated)
        with self.assertRaises(ColorSortError):
            self.board.finish_verified()
        self.assertFalse(self.board.snapshot()["complete"])

    def test_three_site_layout_cannot_request_all_four(self):
        board = Stack9Board(cli.load_layout(Path(__file__).resolve().parents[1]/"configs/rgb_stack9.example.json"))
        board.update_task("HUMAN_TAKEOVER")
        with self.assertRaises(ColorSortError):
            board.ask_whole_task(now=1.)

    def test_only_named_question_is_a_report_and_cannot_complete(self):
        request = dict(scope="completed_stack",items=[dict(site="S1")])
        self.board.update_task("HUMAN_TAKEOVER",review=request)
        with self.assertRaises(ColorSortError):
            self.board.report_named(dict(request,items=[dict(site="S3")]),done_at_s=20.)
        self.assertTrue(self.board.report_named(request,done_at_s=20.))
        report = self.board.snapshot()
        self.assertEqual(report["stack9"]["status"],"VERIFYING")
        self.assertFalse(report["complete"])
        self.assertEqual(report["stack9"]["last_report"]["question"]["sites"],["S1"])
        with self.assertRaises(ColorSortError):
            self.board.report_named(request,done_at_s=21.)
        with self.assertRaises(ColorSortError):
            self.board.finish_verified(stacks={"S1":"HUMAN_CONFIRMED"})

    def test_existing_operation_stream_and_inventory_not_mutated(self):
        inv = dict(observed_at_s=1.,tracks=[dict(object_id="slot",xyz_mm=[-100,0,20],color="red")])
        original = deepcopy(inv)
        step = dict(object_id="slot",site="S1",layer=1,color="red")
        self.board.update_task("READY",inventory=inv)
        self.board.update_task("PROCESSING",move=step)
        planned = self.board.snapshot()
        self.assertEqual(planned["operations"][0]["target"],"S1")
        self.assertEqual(planned["operations"][0]["status"],"processing")
        self.assertEqual(planned["tracks"][0]["status"],"processing")
        self.assertEqual(planned["tracks"][0]["position"],[-.1,0.,.02])
        self.assertEqual(self.board.poll()["tracks"][0]["object_id"],"slot")
        self.assertEqual(self.board.revision,planned["revision"])
        self.board.update_task("VERIFYING",move=step)
        self.assertEqual(self.board.snapshot()["operations"][0]["status"],"awaiting_review")
        self.assertEqual(inv,original)
        site = layout()["sites"][0]
        inv["tracks"][0].update(xyz_mm=[1000*x+14.75*y for x,y in
            zip(site["surface_center_xyz"],layout()["table_normal_xyz"])], measured_at_s=9.)
        self.board.update_task("PLACED",inventory=inv,move=step)
        state = self.board.snapshot()
        self.assertEqual(state["observed_at_s"],9.)
        self.assertEqual(state["operations"][0]["status"],"succeeded")
        self.assertEqual(state["progress"]["red"],1)
        self.assertFalse(state["complete"])
        self.board.update_task("PROCESSING",move=dict(step,site="S2"))
        q=self.question()
        self.answer(q)
        self.assertEqual(sum(op['status']=='cancelled' for op in self.board.snapshot()['operations']),1)

    def test_layer_counts_never_implicitly_finish(self):
        self.board.update_task("PLACED",depths=dict.fromkeys(self.board.sites,3))
        state = self.board.snapshot()
        self.assertEqual(state["progress"],state["goal"])
        self.assertFalse(state["complete"])
        self.board.finish_verified()
        state = self.board.snapshot()
        self.assertTrue(state["complete"])
        self.assertTrue(state["stack9"]["camera_consensus"])

    def test_mixed_final_camera_and_named_hidden_layer(self):
        with TemporaryDirectory() as root, Stack9Session(root,layout()) as session:
            snap=session.verified(review=dict(scope="final",items=[dict(site="S3")]))
            self.assertTrue(snap["complete"])
            self.assertEqual(snap["stack9"]["stack_states"]["S3"],"HUMAN_CONFIRMED")
            self.assertEqual(snap["stack9"]["stack_states"]["S2"],"CAMERA_CONFIRMED")
            self.assertEqual(snap["stack9"]["verification"],"OPERATOR_AND_CAMERA")

    def test_prior_scene_retained_and_stop_required(self):
        with TemporaryDirectory() as temp, Stack9Session(temp,layout()) as shared, redirect_stdout(StringIO()):
            root=Path(temp)
            path=root/"final-scene.json"
            path.write_text('{"complete":false,"scene":null}',encoding="utf8")
            shared.update("HUMAN_TAKEOVER")
            q=shared.ask(4.)
            with patch.object(tk,"require_stopped",side_effect=RuntimeError("active")),self.assertRaises(RuntimeError):
                tk._finish_whole_task(shared,root,q,None,5.,print)
            self.assertFalse(shared.board.snapshot()["complete"])
            code=tk._finish_whole_task(shared,root,q,None,6.,lambda *args,**kwargs:None)
            self.assertEqual(code,0)
            result=json.loads(path.read_text(encoding="utf8"))
            self.assertFalse(result["prior_scene"]["complete"])
            self.assertTrue(result["complete"])
            self.assertEqual(result["scene"]["status"],"COMPLETE")
            self.assertFalse(result["scene"]["placement_verified"])

    def test_all_only_opens_review_at_explicit_stopped_prompt(self):
        def keys():
            return iter(["","A","L","L","\r",""]).__next__
        with redirect_stdout(StringIO()):
            self.assertEqual(tk.prompt(keys(),"DONE",allow_all=True)[1],"ALL")
            for word in ("DONE","RESUME","RESUME ONE"):
                with self.assertRaises(ValueError):
                    tk.prompt(keys(),word)

    def test_cli_wires_one_board_and_configured_threshold_before_home(self):
        cfg = dict(cameras=[dict(color_profile=[1920,1080,30])],fusion=dict(manual_fail_threshold=.91))
        events = []
        def home(*args,**kwargs):
            events.append("home")
            return dict(stack9_authorized=True)
        def scene(args,root,*_args,**_kwargs):
            session = args.stack9_shared
            events.append("scene")
            self.assertIs(session.board,session.transport.service.color_sort)
            self.assertEqual((session.transport.host,session.transport.port),("127.0.0.1",9871))
            self.assertEqual(session.board.manual_fail_threshold,.91)
            self.assertFalse(session.board.snapshot()["complete"])
            session.verified()
            return 0
        with (TemporaryDirectory() as tmp,redirect_stdout(StringIO()),redirect_stderr(StringIO()),
              patch.object(cli,"ROOT",Path(tmp)),
              patch.dict(cli.LAYOUTS,{"between-tags":Path(__file__).resolve().parents[1]/"configs/rgb_stack12.example.json"}),
              patch.object(cli,"read_json",return_value={"robot":{"gripper_geometry":{},"configured_tcp":{}}}),
              patch.object(cli,"configuration",return_value=cfg),
              patch.object(cli,"check_camera_reference"), patch.object(cli,"configure_image_evidence"),
              patch.object(cli,"motion_context",return_value=((None,None,None),{})),
              patch.object(cli,"CameraFeed",side_effect=AssertionError("No device access")),
              patch("holosync.stack9_twin.check_model"),
              patch("holosync.stack9_transport.Stack9Transport._start",side_effect=lambda:events.append("bind")),
              patch("tools.rizon_stack9_session.stack9_home_control",return_value=nullcontext()),
              patch("tools.stack9_link.batch_link",return_value=nullcontext()),
              patch("tools.rizon_three_pick.run_home_stage",side_effect=home),
              patch("tools.rizon_stack9_session.bind_station_home"),
              patch.object(cli,"run_live_scene",side_effect=scene)):
            code=cli.main(["--run","--digital-twin","--layout","between-tags","--image-hz","0",
                           "--share-host","127.0.0.1","--share-port","9871"])
            self.assertEqual(code,0)
            self.assertEqual(events,["bind","home","scene"])
            verdict=json.loads(next(Path(tmp).rglob("shared-state.json")).read_text(encoding="utf8"))
            self.assertEqual(verdict["stack9"]["status"],"COMPLETE")
