"""Independent synthetic state-machine tests. No VM, sockets, hardware or motion."""
import json
import math
import sys
import threading
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from holosync.rizon_three_pick import Clearance, FourFingerOpening, Trial
from holosync.rizon_grasp_height import GraspHeight, height_binding, load_grasp_height
from holosync.rizon_home import home_geometry
from holosync.workcell_registration import measurement_digest
from holosync.rizon_natnet import RizonBallNatNet
from holosync.rizon_orientation import Orientation, turn_plan
from holosync.spatial import RigidTransform, rotate
from tools.rizon_three_pick import Operator, run_session


def pose(t):
    return dict(position=list(t.position), rotation=list(t.rotation))


class Clearances(unittest.TestCase):
    def test_table_relative_height_bound_to_station_and_tool(self):
        ref = dict(kind="configured_tcp", position_units="m", robot_serial="R", tool_id="T",
                   elements_tool="tool", ots_reference_id="station", handeye_source_sha256="hash",
                   position_in_flange=[0,0,.2], rotation_in_flange=[0,0,0,1], cube_side_mm=29.5)
        geo = dict(kind="four_finger",opening_x_mm=100.,opening_y_mm=100.)
        table = dict(normal_ots=[0,1,0],points_ots_mm=[[0,0,0],[1,0,0],[0,0,1]],side_mm=29.5)
        profile = dict(kind="four_finger_grasp_height_v2",frame="surveyed_table_normal_mm",
                       binding=height_binding(ref,table,geo),closing_tip_motion="upward",
                       open_tip_contact_tcp_above_table_mm=25.273,extension_axis="tcp_positive_z",
                       open_tip_extension_mm=25.,source_capture="fixture")
        with TemporaryDirectory() as folder:
            path = Path(folder)/"height.json"
            def save(data):
                path.write_text(json.dumps(dict(data,sha256=measurement_digest(data))))
            save(profile)
            self.assertAlmostEqual(load_grasp_height(ref,table,geo,path).target_mm,25.273)
            raised = dict(profile,kind="four_finger_grasp_height_v3",grasp_raise_mm=5.)
            save(raised)
            self.assertAlmostEqual(load_grasp_height(ref,table,geo,path).target_mm,30.273)
            for bad in (None,True,-1.,29.):
                save(dict(raised,grasp_raise_mm=bad))
                with self.assertRaises(ValueError):
                    load_grasp_height(ref,table,geo,path)
            save(profile)
            for r,t in [(dict(ref,position_in_flange=[0,0,.21]),table),
                        (ref,dict(table,normal_ots=[0,0,1])), (dict(ref,tool_id="other"),table)]:
                with self.assertRaises(ValueError):
                    load_grasp_height(r,t,geo,path)
            for changes in (dict(clearance_mm=3.),dict(closing_tip_motion="downward"),
                            dict(extension_axis="ots_negative_y"),dict(open_tip_extension_mm=0.),
                            dict(open_tip_extension_mm=50.),dict(kind="four_finger_grasp_height_v1")):
                save(dict(profile,**changes))
                with self.assertRaises(ValueError):
                    load_grasp_height(ref,table,geo,path)
            path.write_text(json.dumps(profile))
            with self.assertRaisesRegex(ValueError,"checksum"):
                load_grasp_height(ref,table,geo,path)

    def test_four_openings_no_vertical_assumptions(self):
        ref = dict(robot_serial="R",tool_id="gripper_v1",cube_side_mm=29.5)
        data = dict(robot_serial="R",tool_id="gripper_v1",kind="four_finger",
                    opening_x_mm=100.,opening_y_mm=100.)
        measured = FourFingerOpening.from_station(data,ref)
        self.assertEqual(measured.spacing_mm,140.)
        self.assertEqual(vars(measured),dict(opening_x_mm=100.,opening_y_mm=100.))
        self.assertEqual(FourFingerOpening(80.,110.).spacing_mm,150.)
        for bad in (dict(opening_x_mm=48.),dict(opening_y_mm=48.),dict(opening_y_mm=None),
                    dict(opening_x_mm=math.nan),dict(robot_serial="other"),dict(tool_id="other")):
            with self.assertRaises(ValueError):
                FourFingerOpening.from_station({**data,**bad},ref)

    def test_measured_margins(self):
        for case in ((43.5, 7., 7.), (52., 19.5, 18.), (200., 12., 200.)):
            Clearance(*case).check(29.5)
        for case in ((43.49, 9., 10.), (201., 9., 10.), (52., 6.99, 8.),
                     (52., 19.51, 8.), (52., 9., 6.99), (52., 9., 201.),
                     (math.inf, 9., 10.), (52., math.nan, 10.), (52., 9., math.nan)):
            with self.subTest(case=case), self.assertRaises(ValueError):
                Clearance(*case).check(29.5)


class ThreePickTrial(unittest.TestCase):
    def setUp(self):
        # Nonzero origins, tool offsets and differing base/EE/OTS axes catch
        # accidental absolute-point transforms applied to translation commands.
        self.base = RigidTransform((.07, .015, -.02), (-1., 0., 0., 1.))
        self.mount = RigidTransform((.02, -.005, .076), (0., 0., 1., 1.))
        self.down = RigidTransform(rotation=(1., 0., 0., 1.)).rotation
        point = (.007, -.009, .126)
        self.ref = dict(marker_name="Rizon4_EE", rigid_body_id=2, model_hash="original",
                        kind="configured_tcp", position_units="m", rotation_in_flange=[0,0,0,1],
                        cube_side_mm=29.5, position_in_marker=point,
                        position_in_flange=self.mount.point(point))
        self.fit = dict(ots_from_robot=pose(self.base), flange_from_marker=pose(self.mount))
        self.table = dict(normal_ots=[0., 1., 0.])
        self.targets = [dict(id=k, center_ots_m=[x, .01475, .12], ball_ots_m=[x, .0345, .12])
                        for k, x in zip("ABC", (.18, .31, .44))]
        self.clearance = Clearance(52., 12., 18.)
        self.frame = 0

    def trial(self, letter="A"):
        return Trial(self.ref, self.fit, self.table, self.targets, letter, self.clearance)

    def four_trial(self,raise_mm=0.):
        t = Trial(self.ref,self.fit,self.table,self.targets,"B",FourFingerOpening(80.,80.),
                  grasp_height=GraspHeight(25.273,25.,"fixture",raise_mm))
        self.advance(t,t.goal+[0,93.,0])
        t.phase = "DOWN"
        return t

    def test_raised_grasp_shifts_down_grip_and_return_but_not_tip_geometry(self):
        t = self.four_trial(5.)
        self.assertEqual(t.grasp_height.tip_window_mm,(5.,6.))
        self.assertFalse(t.grasp_height.in_window(25.78,.78))
        self.assertTrue(t.grasp_height.in_window(30.76,5.76))
        with self.assertRaisesRegex(ValueError,"Below four-finger"):
            t.grasp_height.descent_mm(27.28,2.28)
        grip = t.goal+[0.,18.,0.]
        grip,command = self.advance(t,grip)
        self.assertTrue(command.startswith("DESCEND"))
        self.assertAlmostEqual(grip[1],30.750,places=5)
        self.assertEqual(t.phase,"GRIP")
        # Feedback can settle below the command. Use that height for return,
        # without adding the D-only margin a second time.
        grip[1] -= .398
        for op in ("CLOSE","MOVE","MOVE","OPEN"):
            grip,command = self.advance(t,grip)
            self.assertEqual(command.split()[0],op)
            if op=="CLOSE":
                self.assertAlmostEqual(t.last["tip_mm"],5.352,places=5)
            if t.phase=="BACK":
                self.assertAlmostEqual(grip[1],36.352,places=5)
        self.assertAlmostEqual(grip[1],30.352,places=5)
        self.assertEqual(t.phase,"CLEAR")

    def test_raised_terminal_step_replays_low_feedback_without_relaxing_grip(self):
        # Last four settled downward residuals from 20261208_191516_447319,
        # plus ideal feedback and both sides outside the permitted band.
        for bias in (.0,.4157,.549,.4202,.398,.875,-.4):
            with self.subTest(downward_bias=bias):
                t = self.four_trial(5.)
                grip,command = self.advance(t,t.goal+[0.,33.216-14.75,0.])
                self.assertTrue(command.startswith("DESCEND"))
                self.assertEqual(t.phase,"GRIP")
                self.assertAlmostEqual(grip[1],30.750)
                grip[1] -= bias
                out,records = [],[]
                op = Operator(t,out.append,records.append)
                op.pre_start = [0.]*7
                def tick(key):
                    _,flange,now = self.sample(t,grip)
                    coords = " ".join(map(str, (*flange.position, *flange.rotation)))
                    return op.state(f"PK STATE {op.seq+1} ACTIVE {coords}",None,now,key)
                for _ in range(6):
                    self.assertTrue(tick("G").startswith("PONG"))
                if not 30. <= grip[1] <= 31.:
                    with self.assertRaisesRegex(ValueError,"estimated open tip .*No close command"):
                        tick("G")
                    self.assertIsNone(t.pending)
                    self.assertFalse(any("G: " in m for m in out))
                else:
                    self.assertTrue(tick("G").startswith("PONG"))
                    self.assertTrue(any("G: " in m for m in out))
                    self.assertAlmostEqual(records[-1]["descent_height_error_mm"],-bias)
                    self.assertTrue(tick("D").startswith("PONG"))
                    self.assertTrue(tick("G").startswith("CLOSE "))

    def test_raised_descent_preserves_higher_reference_and_legacy_targets(self):
        for contact,offset,expected in ((25.273,0.,25.273),(25.9,5.,30.9),(24.9,5.,30.75)):
            profile = GraspHeight(contact,25.,"fixture",offset)
            self.assertAlmostEqual(profile.descent_target_mm,expected)
            self.assertEqual(profile.descent_mm(25.5+offset,.5+offset),0.)
            self.assertGreaterEqual(profile.descent_target_mm,profile.target_mm)

    def test_four_finger_descent_and_contact_guard(self):
        with self.assertRaisesRegex(ValueError,"grasp height"):
            Trial(self.ref,self.fit,self.table,self.targets,"B",FourFingerOpening(80.,80.))
        t = self.four_trial()
        grip = t.goal+[0,19.499,0]
        for step in (3.,3.,2.976):
            before = grip.copy()
            grip,cmd = self.advance(t,grip)
            self.assertTrue(cmd.startswith("DESCEND"))
            self.assertAlmostEqual(float((before-grip) @ t.normal),step,places=5)
        self.assertEqual(t.phase,"GRIP")
        self.assertAlmostEqual(grip[1],25.273,places=5)
        t.observe(*self.sample(t,grip))
        self.assertAlmostEqual(t.last["tip_mm"],.273,places=5)
        self.assertTrue(t.can_grip(t.last))
        for phase in ("DOWN","GRIP","RELEASE"):
            t.phase = phase
            with self.assertRaisesRegex(ValueError,"below four-finger"):
                t.observe(*self.sample(t,t.goal+[0,10.20,0]))
            self.assertIsNone(t.last)

    def test_four_finger_offset_rotates_with_tool_without_changing_tcp(self):
        t = self.four_trial()
        t.phase = "ALIGN"
        a = math.radians(4.)
        q = RigidTransform(rotation=(0.,0.,math.sin(a/2),math.cos(a/2))).compose(
            RigidTransform(rotation=self.down)).rotation
        grip = t.goal + [2.,90.,0.]
        s = t.observe(*self.sample(t,grip,attitude=q))
        np.testing.assert_allclose(s["grip"],grip,atol=1e-8)
        np.testing.assert_allclose(s["tip"]-grip,[25.*math.sin(a),-25.*math.cos(a),0.],atol=1e-8)
        self.assertAlmostEqual(s["tip_planar"],2.+25.*math.sin(a))
        cmd = t.action("ALIGN",s["time"])
        delta = rotate(t.base.rotation,list(map(float,cmd.split()[1:])))
        np.testing.assert_allclose(delta,-s["tip_xy"],atol=1e-6)
        np.testing.assert_allclose(t.done("MOVE"),grip-s["tip_xy"])

    def test_four_finger_contact_hold_no_extra_descent_or_second_offset_on_return(self):
        t = self.four_trial()
        grip = t.goal+[0,10.523,0]
        for word in (None,"CLOSE","MOVE","MOVE","OPEN"):
            grip,command = self.advance(t,grip)
            self.assertEqual(command.split()[0] if command else None,word)
            if t.phase=="BACK":
                self.assertAlmostEqual(grip[1],31.273,places=5)
        self.assertAlmostEqual(grip[1],25.273,places=5)
        self.assertEqual(t.phase,"CLEAR")

    def test_four_finger_grip_needs_stable_feedback_and_new_key(self):
        t = self.four_trial()
        out, records = [], []
        op = Operator(t,out.append,records.append)
        op.pre_start = [0.]*7
        def tick(height,key):
            _,flange,now = self.sample(t,t.goal+[0,height,0])
            coords = " ".join(map(str, (*flange.position, *flange.rotation)))
            return op.state(f"PK STATE {op.seq+1} ACTIVE {coords}",None,now,key)
        for _ in range(7):
            self.assertTrue(tick(12.,"").startswith("PONG"))
        for _ in range(7):
            self.assertTrue(tick(10.523,"G").startswith("PONG"))
        self.assertEqual(t.phase,"GRIP")
        self.assertTrue(any("G: " in m for m in out))
        self.assertAlmostEqual(records[-1]["tcp_above_table_mm"],25.273)
        self.assertAlmostEqual(records[-1]["open_tip_above_table_mm"],.273)
        self.assertTrue(tick(10.523,"D").startswith("PONG"))
        self.assertTrue(tick(10.523,"G").startswith("CLOSE "))

    def test_four_finger_final_feedback_high_cannot_retry_or_close(self):
        t = self.four_trial()
        self.advance(t,t.goal+[0,13.,0])
        self.assertEqual(t.phase,"GRIP")
        _,flange,now = self.sample(t,t.goal+[0,15.,0])
        t.observe(None,flange,now)
        for word in ("DOWN","GRIP"):
            with self.assertRaises(ValueError):
                t.action(word,now)

    def home_trial(self):
        t = self.trial("B")
        home = RigidTransform((t.goal+[20.,93.,0.])/1000.,self.down)
        t.home = self.base.inverse().compose(home)
        plan = turn_plan(home.compose(t.tool.inverse()),self.base,t.normal,None,
                         t.tcp_m,t.goal/1000.,tilt_only=True)
        t.turn = Orientation(plan,self.base)
        return t

    def deferred_trial(self):
        home = self.home_trial().home
        table = dict(self.table,points_ots_mm=[[0.,0.,0.]],side_mm=29.5)
        return Trial(self.ref,self.fit,table,None,"B",FourFingerOpening(80.,80.),
                     home=home,grasp_height=GraspHeight(25.273,25.,"fixture",5.),tilt_only=True)

    def confirm_initial_open(self,t,grip):
        for phase in ("POWER","OPEN"):
            self.assertEqual(t.phase,phase)
            _,f,now = self.sample(t,grip)
            t.observe(None,f,now)
            with self.assertRaisesRegex(ValueError,"Incorrect confirmation"):
                t.action("HOME",now)
            self.assertEqual(t.action(phase,now),phase)
            with self.assertRaisesRegex(ValueError,"Incorrect confirmation"):
                t.action("HOME",now)
            with self.assertRaisesRegex(ValueError,"Unmatched"):
                t.done("HOME_BEGIN")
            t.done(phase)
        self.assertEqual(t.phase,"HOME")
        self.assertIsNone(t.route)

    def home_without_b(self):
        t = self.deferred_trial()
        grip = np.array([320.,94.75,120.])
        row,flange,now = self.sample(t,grip)
        row["balls"].pop(1)
        t.observe(row,flange,now)
        self.assertIsNone(t.last["planar"])
        self.assertAlmostEqual(t.last["height"],80.)
        self.assertEqual(t.action("START",now),"START")
        t.done("START")
        self.confirm_initial_open(t,grip)
        for _ in range(12):
            _,flange,now = self.sample(t,grip)
            t.observe(None,flange,now)
            cmd,*vec = t.action("HOME",now).split()
            self.assertTrue(cmd.startswith("HOME_"))
            if vec:
                grip += rotate(self.base.rotation,list(map(float,vec)))
            t.done(cmd)
            if cmd=="HOME_DONE":
                break
        self.assertEqual(t.phase,"ACQUIRE")
        self.assertIsNone(t.targets)
        self.assertIsNone(t.turn)
        return t,grip,now

    def test_after_home_fresh_lock_goes_to_turn_without_repeating_io(self):
        t,grip,since = self.home_without_b()
        states,log = [],[]
        op = Operator(t,log.append,states.append)
        op.pre_start = [0.]*7
        op.blocked_until = since
        def tick(kind,key="P"):
            row,flange,now = self.sample(t,grip)
            row["tracking_epoch"]=1
            if kind=="two":
                row["balls"].pop(1)
            if kind=="early":
                row["exposure_perf_s"]=since-.01
            if kind=="new":
                for p in row["balls"]:
                    p[0] += .008
            coords=" ".join(map(str,(*flange.position,*flange.rotation)))
            return op.state(f"PK STATE {op.seq+1} ACTIVE {coords}",row,now,key)
        for kind in ["early"]*2+["two"]*20+["new"]*14:
            self.assertTrue(tick(kind).startswith("PONG"))
            self.assertIsNone(t.targets)
        self.assertTrue(tick("new").startswith("PONG"))
        self.assertEqual(t.phase,"TURN")
        self.assertFalse(op.prompt)
        np.testing.assert_allclose(t.goal,[318.,14.75,120.])
        np.testing.assert_allclose(t.turn.locked_origin,t.home_pivot.position)
        self.assertTrue(any("TARGETS LOCKED after HOME" in m for m in log))
        self.assertTrue(all(s["target_ball_status"]=="not_locked" for s in states))
        for _ in range(7):
            self.assertTrue(tick("two").startswith("PONG"))
        for key in ("P","O"):
            self.assertTrue(tick("two",key).startswith("PONG"))
        self.assertEqual(t.phase,"TURN")
        self.assertTrue(tick("two","V").startswith("PONG"))
        self.assertEqual(t.phase,"ALIGN")

    def test_initial_home_from_open_tip_height_with_no_cube_markers(self):
        t = self.deferred_trial()
        grip = np.array([310.,25.273,120.])
        row,f,now = self.sample(t,grip)
        row["balls"]=[]
        t.observe(row,f,now)
        self.assertEqual(t.action("START",now),"START")
        t.done("START")
        self.confirm_initial_open(t,grip)
        commands = []
        for _ in range(32):
            _,f,now = self.sample(t,grip)
            s = t.observe(None,f,now)
            self.assertIsNone(t.targets)
            op,*values = t.action("HOME",now).split()
            commands.append(op)
            self.assertIn(op,("HOME_BEGIN","HOME_LIFT","HOME_MOVE","HOME_DONE"))
            if values:
                delta = np.array(rotate(t.base.rotation,list(map(float,values))))
                if s["height"] < 68.:
                    self.assertEqual(op,"HOME_LIFT")
                if op=="HOME_LIFT":
                    self.assertGreater(delta[1],0.)
                    np.testing.assert_allclose(delta[[0,2]],0.,atol=1e-7)
                    if s["height"] < 30.:
                        self.assertLessEqual(delta[1],3.000001)
                grip += delta
            t.done(op)
            if op=="HOME_DONE":
                break
        self.assertEqual(t.phase,"ACQUIRE")
        self.assertTrue(t.home_results[0]["initial_withdrawal"])
        self.assertEqual(commands[:2],["HOME_BEGIN","HOME_LIFT"])
        self.assertIn("HOME_MOVE",commands)
        self.assertIsNone(t.targets)

    def test_low_departure_rechecks_floor_and_lateral_drift(self):
        t = self.deferred_trial()
        grip = np.array([310.,25.273,120.])
        self.advance(t,grip)
        self.confirm_initial_open(t,grip)
        for position in (grip+[0.,-.4,0.],):
            with self.assertRaisesRegex(ValueError,"Home entry"):
                t.observe(*self.sample(t,position))
        self.advance(t,grip)
        with self.assertRaisesRegex(ValueError,"corridor drift"):
            t.observe(*self.sample(t,grip+[2.51,2.,0.]))

    def test_no_below_table_home_and_no_io_after_failed_lock(self):
        t = self.deferred_trial()
        for h in (10.20,0.,126.):
            row,f,now = self.sample(t,[310.,14.75+h,120.])
            row["balls"]=[]
            with self.assertRaisesRegex(ValueError,"Home entry"):
                t.observe(row,f,now)
        t,grip,since = self.home_without_b()
        _,f,now = self.sample(t,grip)
        t.observe(None,f,now)
        with self.assertRaisesRegex(ValueError,"Incorrect confirmation"):
            t.action("POWER",now)
        with self.assertRaisesRegex(ValueError,"timed out"):
            t.acquire(None,since+15.1,since)
        self.assertIsNone(t.targets)
        _,f,now = self.sample(t,grip+[3.,0.,0.])
        with self.assertRaisesRegex(ValueError,"Home pose not maintained"):
            t.observe(None,f,now)

    def test_disabled_with_occluded_b_requires_explicit_enable_then_start(self):
        t = self.deferred_trial()
        op = Operator(t,lambda _:None,lambda _:None,allow_enable=True)
        def tick(mode,key=""):
            row,f,now = self.sample(t,[320.,25.273,120.])
            row["balls"].pop(1)
            row["tracking_epoch"]=1
            coords=" ".join(map(str,(*f.position,*f.rotation)))
            return op.state(f"PK STATE {op.seq+1} {mode} {coords}",row,now,key)
        for key in [""]*8+list("ENABLE"):
            self.assertTrue(tick("DISABLED",key).startswith("PONG"))
        self.assertTrue(tick("DISABLED","\r").startswith("ENABLE "))
        op.done(f"PK DONE {op.seq} ENABLE",50.+self.frame*.04)
        for _ in range(12):
            self.assertTrue(tick("IDLE").startswith("PONG"))
        self.assertEqual(op.confirmation,"START")
        self.assertTrue(op.prompt)
        self.assertIsNone(t.control_anchor)

    def test_operator_requires_new_keys_and_typed_home_after_open_at_low_height(self):
        t = self.deferred_trial()
        grip = np.array([310.,25.78,120.])
        self.advance(t,grip)
        log = []
        op = Operator(t,log.append,lambda _:None)
        op.pre_start = [0.]*7
        def tick(key=""):
            _,f,now = self.sample(t,grip)
            coords = " ".join(map(str,(*f.position,*f.rotation)))
            mode = "MOVING" if op.pending else "ACTIVE"
            return op.state(f"PK STATE {op.seq+1} {mode} {coords}",None,now,key)
        for phase,key,early in (("POWER","P","O"),("OPEN","O","H")):
            for _ in range(22):
                self.assertTrue(tick(early).startswith("PONG"))
            self.assertTrue(op.prompt)
            self.assertEqual(t.phase,phase)
            self.assertTrue(tick(key).startswith(phase+" "))
            request = op.pending
            self.assertTrue(tick(early).startswith("PONG"))
            op.done(f"PK DONE {request} {phase}",50.+self.frame*.04)
            self.assertFalse(op.prompt)
            self.assertIsNone(t.route)
        for _ in range(24):
            self.assertTrue(tick().startswith("PONG"))
        self.assertTrue(any("Visually confirm OPEN and EMPTY" in msg for msg in log))
        self.assertEqual(t.phase,"HOME")
        self.assertIsNone(t.route)
        for key in "HOME":
            self.assertTrue(tick(key).startswith("PONG"))
            self.assertIsNone(t.route)
        self.assertTrue(tick("\r").startswith("HOME_BEGIN "))

    def test_low_start_raises_before_traversing_and_resets_turn_pivot_only_at_home(self):
        t = self.home_trial()
        grip = t.goal+[2.7,48.,0.]
        self.advance(t,grip)
        self.confirm_initial_open(t,grip)
        self.assertEqual(t.phase,"HOME")
        self.assertIsNone(t.turn.origin)
        ops = []
        for _ in range(16):
            _,flange,now = self.sample(t,grip)
            s = t.observe(None,flange,now)
            if t.phase == "TURN":
                break
            cmd,*vec = t.action(t.phase,now).split()
            ops.append(cmd)
            if vec:
                step = np.array(rotate(self.base.rotation,list(map(float,vec))))
                if cmd == "HOME_LIFT":
                    np.testing.assert_allclose(step[[0,2]],0.,atol=1.e-7)
                    self.assertGreater(step[1],0.)
                if cmd == "HOME_MOVE":
                    self.assertGreaterEqual(s["height"],90.)
                grip += step
            t.done(cmd)
        self.assertEqual(ops,["HOME_BEGIN"]+["HOME_LIFT"]*5+["HOME_MOVE"]*2+["HOME_DONE"])
        np.testing.assert_allclose(t.turn.locked_origin,t.last["robot"].position,atol=1.e-8)
        self.assertAlmostEqual(t.initial_height,93.,places=6)
        self.assertEqual(len(t.home_results),1)
        self.assertEqual(t.phase,"TURN")
        grip,_ = self.advance(t,grip)
        self.assertEqual(t.phase,"ALIGN")

    def test_reject_unsafe_home_entry_and_drift_during_lift(self):
        t = self.home_trial()
        for start in ([0,29.,0],[12.,48.,0],[0,126.,0]):
            with self.assertRaisesRegex(ValueError,"Home entry"):
                t.observe(*self.sample(t,t.goal+start))
        grip = t.goal+[0,48.,0.]
        self.advance(t,grip)
        self.confirm_initial_open(t,grip)
        t.observe(*self.sample(t,grip))
        self.assertEqual(t.action("HOME",t.last["time"]),"HOME_BEGIN")
        t.done("HOME_BEGIN")
        with self.assertRaisesRegex(ValueError,"corridor drift"):
            t.observe(*self.sample(t,grip+[2.501,2.,0]))
        self.assertIsNone(t.last)

    def test_home_no_progress_and_wrong_orientation_block_motion(self):
        t = self.home_trial()
        grip = t.goal+[0,48.,0.]
        yaw = math.radians(6.)/2
        attitude = RigidTransform(rotation=(0,math.sin(yaw),0,math.cos(yaw))).compose(
            RigidTransform(rotation=self.down)).rotation
        with self.assertRaisesRegex(ValueError,"orientation difference"):
            t.observe(*self.sample(t,grip,attitude=attitude))
        self.advance(t,grip)
        self.confirm_initial_open(t,grip)
        for cmd in ("HOME_BEGIN","HOME_LIFT"):
            t.observe(*self.sample(t,grip))
            self.assertEqual(t.action("HOME",t.last["time"]).split()[0],cmd)
            t.done(cmd)
        t.observe(*self.sample(t,grip))
        with self.assertRaisesRegex(ValueError,"No progress"):
            t.action("HOME",t.last["time"])

    def sample(self, trial, grip_mm, *, rise=0., attitude=None, discrepancy_mm=0.):
        self.frame += 1
        now = 50. + self.frame * .04
        q = self.down if attitude is None else attitude
        origin = np.asarray(grip_mm) / 1000. - rotate(q, self.ref["position_in_flange"])
        in_ots = RigidTransform(origin, q)
        ee = in_ots.compose(self.mount)
        in_base = self.base.inverse().compose(
            RigidTransform(origin + [discrepancy_mm / 1000., 0., 0.], q))
        balls = [list(t["ball_ots_m"]) for t in self.targets]
        balls["ABC".index(trial.letter)][1] += rise / 1000.
        row = dict(name="Rizon4_EE", rigid_body_id=2, model_hash="original",
                   frame=self.frame, host_receive_perf_s=now, pose=pose(ee), balls=balls)
        return row, in_base, now

    def advance(self, trial, grip, *, rise=0.):
        """Consume one observation, at most one action and its matching acknowledgement."""
        row, flange, now = self.sample(trial, grip, rise=rise)
        trial.observe(row, flange, now)
        phase = trial.phase
        command = trial.action(phase, now)
        if command is None:
            self.assertIsNone(trial.pending)
            return grip, None
        self.assertEqual(trial.phase, phase)
        with self.assertRaises(ValueError):
            trial.action(phase, now)
        with self.assertRaises(ValueError):
            trial.done("UNRELATED")
        op, *values = command.split()
        if op in ("MOVE", "DESCEND"):
            self.assertEqual(op == "DESCEND", phase == "DOWN")
            delta = np.array(rotate(self.base.rotation, list(map(float, values))))
            self.assertGreater(np.linalg.norm(delta), 0.)
            self.assertLessEqual(np.linalg.norm(delta), 10.01)
            grip = grip + delta
            np.testing.assert_allclose(trial.done(op), grip, atol=1.e-5)
        else:
            self.assertIsNone(trial.done(op))
        self.assertIsNone(trial.pending)
        with self.assertRaises(ValueError):
            trial.done(op)
        return grip, command

    def to_grip(self, trial):
        grip = trial.goal + [24., 80., -18.]
        for name in ("START", "POWER", "OPEN"):
            grip, command = self.advance(trial, grip)
            self.assertEqual(command, name)
        count = 0
        while trial.phase == "ALIGN":
            grip, cmd = self.advance(trial, grip)
            if cmd:
                count += 1
                self.assertEqual(trial.phase, "ALIGN")
                self.assertLessEqual(count, 4)
                self.assertAlmostEqual(grip[1] - trial.goal[1], 80.)
        self.assertEqual(count, 3)
        np.testing.assert_allclose(grip, trial.goal + [0., 80., 0.], atol=1.e-5)
        self.assertEqual(trial.phase, "DOWN")
        while trial.phase == "DOWN":
            previous = grip
            grip, _ = self.advance(trial, grip)
            self.assertLess(grip[1], previous[1])
            self.assertGreaterEqual(grip[1], trial.goal[1])
        self.assertEqual(trial.phase, "GRIP")
        self.assertAlmostEqual(grip[1] - trial.goal[1], 1., places=5)
        return grip

    def test_three_separate_sessions_confirm_each_move_and_verify_return(self):
        for letter in "ABC":
            with self.subTest(letter=letter):
                trial = self.trial(letter)
                self.assertFalse(trial.lift_verified or trial.placed)
                grip = self.to_grip(trial)
                grip, command = self.advance(trial, grip)
                self.assertEqual(command, "CLOSE")
                self.assertEqual(trial.phase, "UP")
                grip, _ = self.advance(trial, grip)
                self.assertEqual(trial.phase, "BACK")
                self.assertFalse(trial.lift_verified)
                self.assertAlmostEqual(grip[1] - trial.goal[1], 7., places=5)
                grip, _ = self.advance(trial, grip, rise=6.)
                self.assertTrue(trial.lift_verified)
                self.assertEqual(trial.phase, "RELEASE")
                self.assertAlmostEqual(grip[1] - trial.goal[1], 1., places=5)
                grip, command = self.advance(trial, grip)
                self.assertEqual(command, "OPEN")
                self.assertEqual(trial.phase, "CLEAR")
                while trial.phase == "CLEAR":
                    grip, _ = self.advance(trial, grip)
                self.assertEqual(trial.phase, "FINISH")
                grip, command = self.advance(trial, grip)
                self.assertIsNone(command)
                self.assertEqual(trial.phase, "COMPLETE")
                self.assertTrue(trial.placed)
                np.testing.assert_allclose(grip, trial.goal + [0., 80., 0.], atol=1.e-5)

    def test_tcp_controls_both_height_and_alignment_without_legacy_marker_offset(self):
        self.ref.update(position_in_flange=[0,0,.200], position_in_marker=[.1,.2,.3])
        trial = self.trial("B")
        trial.phase = "ALIGN"
        s = trial.observe(*self.sample(trial, trial.goal + [4.622, 113.8, -2.029]))
        self.assertAlmostEqual(s["height"], 113.8)
        self.assertAlmostEqual(s["planar"], math.hypot(4.622, 2.029))
        self.assertAlmostEqual(s["discrepancy"], 0.)
        cmd = trial.action("ALIGN", s["time"])
        delta = rotate(self.base.rotation, list(map(float, cmd.split()[1:])))
        np.testing.assert_allclose(delta, [-4.622, 0., 2.029], atol=1.e-6)
        self.ref["kind"] = "operator_accepted_grasp_center"
        with self.assertRaisesRegex(ValueError, "configured TCP"):
            self.trial()

    def test_start_requires_fresh_identified_ee_and_three_stationary_balls(self):
        trial = self.trial()
        grip = trial.goal + [0., 80., 0.]
        row, flange, now = self.sample(trial, grip)
        for changed in (None, dict(row, pose=None), dict(row, host_receive_perf_s=now-.11),
                        dict(row, name="other"), dict(row, rigid_body_id=3),
                        dict(row, model_hash="redefined"), dict(row, balls=row["balls"][:-1]),
                        dict(row, balls=row["balls"][1:]), dict(row, balls=row["balls"]+row["balls"][:1])):
            with self.assertRaises(ValueError):
                trial.observe(changed, flange, now)
        displaced = self.sample(trial, grip, rise=3.)
        with self.assertRaisesRegex(ValueError, "ball"):
            trial.observe(*displaced)
        with self.assertRaises(ValueError):
            trial.action("START", now)

    def test_height_drift_and_stale_confirmation(self):
        trial = self.trial()
        grip = trial.goal + [0., 80., 0.]
        row, flange, now = self.sample(trial, grip)
        trial.observe(row, flange, now)
        with self.assertRaises(ValueError):
            trial.action("START", now + .11)
        self.advance(trial, grip)
        with self.assertRaisesRegex(ValueError, "drift"):
            trial.observe(*self.sample(trial, grip + [0., 5., 0.]))
        obs = trial.observe(*self.sample(trial, grip, discrepancy_mm=8.1))
        self.assertIn("disagreement", obs["observation_issue"])
        self.assertAlmostEqual(obs["planar"], 8.1)
        with self.assertRaisesRegex(ValueError, "flange"):
            trial.observe(*self.sample(trial, grip, attitude=(0., 0., 0., 1.)))

    def test_all_balls_hidden_from_start_request_through_manual_lift_and_release(self):
        trial = self.trial("B")
        grip = trial.goal + [22., 80., -12.]
        trial.observe(*self.sample(trial, grip))
        self.assertEqual(trial.action("START",trial.last["time"]), "START")
        row, flange, now = self.sample(trial, grip)
        row["balls"] = []
        self.assertIsNone(trial.observe(row, flange, now)["ball"])
        trial.done("START")
        ops = []
        for _ in range(60):
            row, flange, now = self.sample(trial, grip)
            row["balls"] = []
            self.assertIsNone(trial.observe(row, flange, now)["ball"])
            command = trial.action(trial.phase,now)
            if command:
                op,*args = command.split()
                ops.append(op)
                if op in ("MOVE", "DESCEND"):
                    grip += rotate(self.base.rotation, list(map(float,args)))
                trial.done(op)
            if trial.phase == "COMPLETE":
                break
        self.assertEqual(trial.phase,"COMPLETE")
        self.assertEqual(ops.count("CLOSE"),1)
        self.assertTrue(trial.lift_confirmed and trial.placed)
        self.assertFalse(trial.lift_verified or trial.return_verified)
        self.assertIsNone(trial.closed_ball)
        np.testing.assert_allclose(grip,trial.goal+[0,80,0],atol=1.e-5)

    def test_passive_natnet_snapshot_skips_a_busy_publisher(self):
        source = RizonBallNatNet.__new__(RizonBallNatNet)
        source._lock = threading.Lock()
        source._row = dict(time=time.monotonic(), frame=12)
        with source._lock:
            self.assertIsNone(source.latest(blocking=False))
        self.assertEqual(source.latest(blocking=False)["frame"],12)

    def test_reacquisition_resumes_logging_but_does_not_prove_a_lift_across_epochs(self):
        t = self.trial("B")
        grip = self.to_grip(t)
        row, flange, now = self.sample(t,grip)
        t.observe(dict(row,tracking_epoch=1),flange,now)
        t.action("GRIP",now)
        t.done("CLOSE")
        grip,_ = self.advance(t,grip)
        states = []
        op = Operator(t,lambda _:None,states.append)
        op.pre_start, op.epoch = [0.]*7, 1
        for k in (1,2):
            row, flange, now = self.sample(t,grip,rise=6.)
            coords = " ".join(map(str, (*flange.position, *flange.rotation)))
            op.state(f"PK STATE {k} ACTIVE {coords}",dict(row,tracking_epoch=2),now)
        self.assertIn("epoch 1 -> 2",states[0]["observation_issue"])
        self.assertEqual(states[1]["target_ball_status"],"observed")
        self.assertTrue(t.action("BACK",now).startswith("MOVE "))
        self.assertFalse(t.lift_verified)

    def test_start_offset_is_frozen_and_optical_loss_or_jump_cannot_change_control(self):
        t = self.trial("B")
        grip = t.goal+[0,93,0]
        with self.assertRaisesRegex(ValueError,"disagreement"):
            t.observe(*self.sample(t,grip,discrepancy_mm=8.1))
        row, flange, now = self.sample(t,grip,discrepancy_mm=4.)
        t.observe(row,flange,now)
        t.action("START",now)
        np.testing.assert_allclose(t.control_anchor["offset_mm"],[-4.,0,0],atol=1.e-9)
        np.testing.assert_allclose(t.observe(None,flange,now)["grip"],grip,atol=1.e-9)
        t.done("START")
        t.phase = "DOWN"
        b = row["balls"][1]
        jump,_,_ = self.sample(t,grip+[150,50,0],attitude=(0.,0.,0.,1.))
        for bad in (None, jump, dict(row,balls=[b,b]),dict(row,balls=[np.add(b,[.003,0,0])]),
                    dict(row,model_hash="changed"),dict(row,pose=None),dict(row,host_receive_perf_s=now-.3)):
            obs = t.observe(bad,flange,now)
            self.assertTrue(obs["observation_issue"] or obs["target_issue"])
            np.testing.assert_allclose(obs["grip"],grip,atol=1.e-9)
        _, moved, now = self.sample(t,grip-[0,10,0],discrepancy_mm=4.)
        obs = t.observe(row,moved,now)
        self.assertAlmostEqual(obs["height"],83.)
        self.assertAlmostEqual(obs["planar"],0.)
        self.assertIsNotNone(obs["ball"])

    def test_legacy_guest_is_stopped_before_enable_or_start(self):
        messages = []
        op = Operator(self.trial(),messages.append,lambda _:self.fail(),allow_enable=True)
        guest = ("print('PK READY HOME_V1',flush=True); assert input() == 'STOP'; "
                 "print('PK NOT_STARTED')")
        result = run_session([sys.executable,"-c",guest],op,lambda _:self.fail(),lambda:"",messages.append)
        self.assertEqual(result["status"],"NOT_STARTED")
        self.assertIn("HOME_V2",result["stop_reason"])
        self.assertFalse(result["enable_requested"] or result["start_confirmed"])

    def test_d_uses_current_height_and_requires_its_own_ack(self):
        t = self.trial("B")
        self.advance(t,t.goal+[0,90,0])
        t.phase = "DOWN"
        for height, length in ((87.84,10.),(15.,3.),(1.61,.61)):
            obs = t.observe(*self.sample(t,t.goal+[1.1,height,.4]))
            cmd,*vec = t.action("DOWN",obs["time"]).split()
            self.assertEqual(cmd,"DESCEND")
            np.testing.assert_allclose(rotate(self.base.rotation,list(map(float,vec))),
                                       -length*t.normal,atol=1.e-8)
            with self.assertRaisesRegex(ValueError,"Unmatched"):
                t.done("MOVE")
            t.done("DESCEND")
        self.assertEqual(t.phase,"GRIP")

    def test_no_grip_prompt_after_nominal_final_step_outside_height_window(self):
        t = self.trial("B")
        self.to_grip(t)
        messages = []
        op = Operator(t,messages.append,lambda _:None)
        op.pre_start = [0.]*7
        for k in range(1,8):
            _,flange,now = self.sample(t,t.goal+[0,2.6,0])
            coords = " ".join(map(str, (*flange.position, *flange.rotation)))
            line = f"PK STATE {k} ACTIVE {coords}"
            if k < 7:
                op.state(line,None,now)
            else:
                with self.assertRaisesRegex(ValueError,"outside grasp window"):
                    op.state(line,None,now,"G")
        self.assertFalse(op.prompt)
        self.assertIsNone(op.pending)
        self.assertFalse(any("G: " in msg for msg in messages))

    def test_conflict_is_recorded_without_discarding_d_or_stopping_motion(self):
        t = self.trial("B")
        self.advance(t,t.goal+[0,93,0])
        t.phase = "DOWN"
        messages, states = [], []
        op = Operator(t,messages.append,states.append)
        op.pre_start = [0.]*7
        def tick(kind, key=""):
            row, flange, now = self.sample(t,t.goal+[0,93,0])
            row["tracking_epoch"] = 1
            if kind == "missing":
                row["balls"] = []
            if kind == "shifted":
                row["balls"][1][0] += .003
            if kind == "nan":
                row["balls"][0][0] = float("nan")
            if kind == "lost":
                row = None
            mode = "MOVING" if op.pending else "ACTIVE"
            coords = " ".join(map(str, (*flange.position, *flange.rotation)))
            return op.state(f"PK STATE {op.seq+1} {mode} {coords}",row,now,key)
        for _ in range(8):
            tick("lost")
        self.assertTrue(op.prompt)
        self.assertTrue(tick("shifted","D").startswith("DESCEND "))
        self.assertEqual(states[-1]["target_ball_status"],"conflict")
        self.assertIn("B top ball offset",states[-1]["target_issue"])
        for kind in ("lost","missing","shifted","nan","seen"):
            self.assertTrue(tick(kind).startswith("PONG"))
            self.assertEqual(states[-1]["control_source"],"rdk_start_anchor")
            json.dumps(states[-1],allow_nan=False)
        self.assertFalse(any("HOLD |" in msg for msg in messages))

    def test_lateral_stop_preserves_rejected_frame_and_never_authorizes_motion(self):
        t = self.trial("B")
        t.observe(*self.sample(t,t.goal+[0,93,0],discrepancy_mm=.35))
        t.action("START",t.last["time"])
        t.done("START")
        t.phase = "DOWN"
        messages, states = [], []
        op = Operator(t,messages.append,states.append)
        op.pre_start = [0.]*7
        op.pending = 476
        row, flange, _ = self.sample(t,t.goal+[2.501,88.,0.],discrepancy_mm=.35)
        coords = " ".join(map(str, (*flange.position, *flange.rotation)))
        def observe(_):
            op.seq = 517  # Inject the saved mid-motion state after capability negotiation.
            return dict(row, tracking_epoch=1, host_receive_perf_s=time.perf_counter())
        guest = ("print('PK READY HOME_V2'); print('PK FEATURE CYCLE_V4'); print('PK STATE 518 MOVING "+coords+"',flush=True); "
                 "assert input() == 'STOP'; print('PK STOP_CONFIRMED')")
        result = run_session([sys.executable,"-c",guest],op,observe,lambda:"",messages.append)
        self.assertEqual(result["status"], "STOP_CONFIRMED")
        self.assertFalse(result["complete"])
        self.assertIsNone(t.last)
        self.assertEqual(states, [])
        fault = json.loads(json.dumps(result["lateral_fault"],allow_nan=False))
        self.assertEqual((fault["seq"],fault["motion_seq"],fault["frame"]), (518,476,row["frame"]))
        self.assertEqual(fault["balls"],row["balls"])
        self.assertEqual(fault["target"],"B")
        self.assertAlmostEqual(fault["planar_mm"],2.501)
        self.assertAlmostEqual(fault["limit_mm"],2.5)
        np.testing.assert_allclose(fault["lateral_ots_mm"],[2.501,0.,0.],atol=1.e-9)
        np.testing.assert_allclose(fault["rdk_tcp_ots_mm"],t.goal+[2.851,88.,0.])

    def test_mid_align_angle_over_one_degree_is_logged_while_waiting_for_guest(self):
        t = self.trial("A")
        self.advance(t, t.goal+[0,93,0])
        t.phase = "ALIGN"
        t.turn = Orientation(dict(goal_ots_xyzw=self.down), self.base)
        half_angle = math.radians(1.02) / 2
        tilted = RigidTransform(rotation=self.down).compose(
            RigidTransform(rotation=(math.sin(half_angle), 0., 0., math.cos(half_angle))))
        row, flange, now = self.sample(t, t.goal+[20.,93.,0.], attitude=tilted.rotation)
        messages, states = [], []
        op = Operator(t, messages.append, states.append)
        op.pre_start = [0.]*7
        op.pending = 285
        op.seq = 2114
        coords = " ".join(map(str, (*flange.position, *flange.rotation)))
        reply = op.state(f"PK STATE 2115 MOVING {coords}", dict(row, tracking_epoch=1), now)
        self.assertEqual(reply, "PONG 2115")
        self.assertEqual(op.pending, 285)
        self.assertEqual(t.phase, "ALIGN")
        self.assertIsNone(op.orientation_fault)
        sample, = json.loads(json.dumps(states, allow_nan=False))
        self.assertEqual((sample["target_letter"], sample["phase"], sample["seq"]), ("A", "ALIGN", 2115))
        rdk_angle, optical_angle = sample["angle_errors_deg"]
        self.assertAlmostEqual(rdk_angle, 1.02)
        self.assertIsNone(optical_angle)

    def test_hidden_at_closure_then_visible_unlifted_ball_prevents_false_success(self):
        t = self.trial("C")
        grip = self.to_grip(t)
        row, flange, now = self.sample(t,grip)
        t.observe(dict(row,balls=[]),flange,now)
        self.assertEqual(t.action("GRIP",now),"CLOSE")
        t.done("CLOSE")
        grip,_ = self.advance(t,grip)
        s = t.observe(*self.sample(t,grip,rise=0.))
        self.assertIsNotNone(s["target_issue"])
        self.assertFalse(t.lift_verified or t.lift_confirmed)
        self.assertTrue(t.action("BACK",s["time"]).startswith("MOVE "))
        self.assertTrue(t.lift_confirmed)
        self.assertFalse(t.lift_verified)

    def test_no_lateral_correction_near_table_and_no_false_lift(self):
        trial = self.trial("B")
        grip = self.to_grip(trial)
        with self.assertRaisesRegex(ValueError, "Lateral"):
            trial.observe(*self.sample(trial, grip + [3., 0., 0.]))
        grip, _ = self.advance(trial, grip)
        grip, _ = self.advance(trial, grip)
        row, flange, now = self.sample(trial, grip-[0,3,0], rise=6.)
        trial.observe(None, flange, now)
        with self.assertRaisesRegex(ValueError, "lift"):
            trial.action("BACK", now)
        grip, _ = self.advance(trial, grip, rise=3.5)
        self.assertFalse(trial.lift_verified)
        self.assertTrue(trial.lift_confirmed)
        _, cmd = self.advance(trial, grip, rise=2.9)
        self.assertEqual(cmd,"OPEN")
        self.assertFalse(trial.return_verified)

    def test_reach_limit_in_base_frame_includes_start_and_travel_endpoint(self):
        # Target C is placed at the same Z as the base. The grip starts 50 mm
        # closer. A horizontal offset of 998 mm passes at table level but the
        # high approach point lies outside the 1000 mm sphere.
        for horizontal, start_dx, reject in ((.900, -50., False), (.995, -50., False),
                                             (.998, -50., True), (1.001, -50., True), (.990, 20., True)):
            with self.subTest(horizontal=horizontal, start_dx=start_dx):
                for key in ("ball_ots_m", "center_ots_m"):
                    point = self.targets[2][key]
                    point[0] = self.base.position[0] + horizontal
                    point[2] = self.base.position[2]
                trial = self.trial("C")
                sample = self.sample(trial, trial.goal + [start_dx, 80., 0.])
                if reject:
                    with self.assertRaisesRegex(ValueError, "reach"):
                        trial.observe(*sample)
                else:
                    trial.observe(*sample)

    def test_initial_and_post_pick_home_allow_same_base_radius(self):
        home = RigidTransform((.7, 0., 0.))
        for returning in (False, True):
            for radius in (.871, 1., 1.0001):
                with self.subTest(returning_from_pick=returning, radius=radius):
                    tcp = RigidTransform((radius, 0., 0.))
                    args = (home, tcp, RigidTransform(), [0., 1., 0.], 95.)
                    if radius <= 1.:
                        home_geometry(*args, returning_from_pick=returning)
                    else:
                        with self.assertRaisesRegex(ValueError, "1000 mm"):
                            home_geometry(*args, returning_from_pick=returning)

    def test_invalid_table_wrong_label_and_inadequate_spacing(self):
        with self.assertRaises(ValueError):
            self.trial("D")
        self.table["normal_ots"] = [0., 0., 1.]
        with self.assertRaises(ValueError):
            self.trial()
        self.table["normal_ots"] = [0., 1., 0.]
        self.targets[1]["center_ots_m"][0] = .27
        with self.assertRaisesRegex(ValueError, "Separate"):
            self.trial()
