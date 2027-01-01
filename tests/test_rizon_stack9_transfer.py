import math
import json
from contextlib import nullcontext, redirect_stdout
from io import StringIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from holosync.rizon_grasp_height import GraspHeight
from holosync.rizon_stack9_motion import build_transfer, stack9_home
from holosync.spatial import RigidTransform
from tools.rizon_keyboard import KeyboardTrial
from tools.rizon_stack9_session import StackOperator, execute_stack_batch, execute_transfer
from tools.rizon_three_pick import _controller_snapshot


def example(layer):
    base = RigidTransform([.25,.1,.02], [math.sqrt(.5),0,0,math.sqrt(.5)])
    home = RigidTransform([.5,.06,.12], [1,0,0,0])
    colors = ["red", "green", "blue"]
    layout = dict(sites=[dict(id="S1", surface_center_xyz=[.2,0,.1])],
                  layers_bottom_to_top=colors, table_normal_xyz=[0,1,0], cube_side_m=.0295,
                  observation_tolerance_m=dict(planar=.010, height=.009))
    move = dict(object_id="t2", color=colors[layer-1], layer=layer, site="S1",
                source_center_ots_m=[.15,.018,.12], place_center_ots_m=[.2,(layer-.5)*.0295,.1])
    return move, layout, base, home, GraspHeight(25.273,25.,"measurement",5.)


class TestStackTransfer(unittest.TestCase):
    def test_batch_home_is_old_overhead_without_a_second_lift(self):
        move, layout, base, low, grasp = example(1)
        old = build_transfer(move, layout, base, low, grasp)
        high = stack9_home(layout, base, low, grasp)
        self.assertEqual(high, old.overhead_home)
        self.assertEqual(high.rotation, low.rotation)
        self.assertAlmostEqual(high.position[2], .16925)
        self.assertEqual(high, stack9_home(layout, base, high, grasp))
        layout["sites"].insert(0, dict(id="S2", surface_center_xyz=[.25, 5.e-9, .1]))
        self.assertEqual(stack9_home(layout, base, low, grasp), high)
        second = dict(move, site="S2", place_center_ots_m=[.25,.01475,.1])
        transfer = build_transfer(second, layout, base, high, grasp)
        self.assertEqual(transfer.home, transfer.overhead_home)
        self.assertEqual(transfer.actions[2].position_base_m, high.position)
        self.assertEqual(transfer.actions[-1].position_base_m, high.position)
        previous = build_transfer(second, layout, base, low, grasp)
        for before, after in zip(previous.actions, transfer.actions, strict=True):
            self.assertEqual(before.command, after.command)
            if before.position_base_m is not None:
                self.assertLess(math.dist(before.position_base_m, after.position_base_m), 1.e-12)

    def test_tcp_waypoints_relative_to_support_each_layer(self):
        for layer in range(1,4):
            args = example(layer)
            transfer = build_transfer(*args)
            self.assertEqual([a.command for a in transfer.actions],
                             ["POWER","OPEN","STACK_UP","STACK_ACROSS","STACK_DOWN","CLOSE",
                              "STACK_UP","STACK_ACROSS","STACK_DOWN","OPEN","STACK_UP","STACK_ACROSS"])
            actions = {a.name:a.position_base_m for a in transfer.actions}
            self.assertAlmostEqual(actions["down_to_source"][2], .02+.03075)
            self.assertAlmostEqual(actions["lower_to_support"][2], .02+.03075+(layer-1)*.0295)
            self.assertLess(math.dist(actions["lift_loaded"][:2], actions["down_to_source"][:2]), 1e-12)
            self.assertLess(math.dist(actions["withdraw"][:2], actions["lower_to_support"][:2]), 1e-12)
            self.assertAlmostEqual(actions["carry"][2]-.02-.03075, .0295*3+.030)
            self.assertEqual(actions["raise_at_home"], actions["return_overhead"])

    def test_unexpected_source_and_color_fail(self):
        args = example(2)
        with self.assertRaisesRegex(ValueError, "layer"):
            build_transfer(dict(args[0], color="blue"), *args[1:])
        with self.assertRaisesRegex(ValueError, "tabletop"):
            build_transfer(dict(args[0], source_center_ots_m=[.15,.045,.12]), *args[1:])
        with self.assertRaisesRegex(ValueError, "site/layer"):
            build_transfer(dict(args[0], place_center_ots_m=[.24,.04425,.10]), *args[1:])

    def host(self):
        transfer = build_transfer(*example(1))
        trial = KeyboardTrial(dict(robot_serial="Rizon 4-EXAMPLE", position_mm=[0,0,200], rotation_xyzw=[0,0,0,1]))
        checked = []
        def verify():
            checked.append(op.next_index)
            return True
        op = StackOperator(trial, transfer, verify, lambda _:None, lambda _:None)
        op.start_confirmed = True
        op.trial.phase = "TRANSFER"
        op.target = transfer.home
        return op, checked

    def state(self, op, now, *, actual=None, mode="ACTIVE"):
        tcp = actual or op.target
        flange = tcp.compose(op.trial.tool.inverse())
        payload = " ".join(map(str, (*flange.position,*flange.rotation)))
        return op.state(f"PK STATE {op.seq+1} {mode} "+payload, None, now)

    def test_host_fixture_each_command_once_and_release_on_target_only(self):
        op, checked = self.host()
        for i, action in enumerate(op.transfer.actions):
            reply = self.state(op, i+1.)
            self.assertEqual(reply.split()[0], action.command)
            self.assertEqual(self.state(op,i+1.1,mode="MOVING" if action.position_base_m else "ACTIVE"),
                             f"PONG {op.seq}")
            op.done(f"PK DONE {op.pending} {action.command}",i+1.2)
        self.assertEqual(self.state(op,20.), "STOP")
        self.assertEqual(op.trial.phase,"COMPLETE")
        self.assertEqual(checked,[0,4])

    def test_stale_scene_and_missed_endpoint_stop_before_action(self):
        op,_ = self.host()
        op.verify_scene = lambda:False
        with self.assertRaisesRegex(ValueError,"stale"):
            self.state(op,1.)
        self.assertIsNone(op.pending)
        op.next_index=5
        wrong=RigidTransform([v+.003 for v in op.target.position],op.target.rotation)
        with self.assertRaisesRegex(ValueError,"endpoint"):
            self.state(op,2.,actual=wrong)
        self.assertIsNone(op.pending)

    def test_twin_after_jaw_dwell_can_withhold_horizontal_command(self):
        op,checked=self.host()
        op.next_index=3
        op.verify_approach=lambda:dict(valid=False,retry=True,reason="Digital Twin checking planned sweep")
        self.assertEqual(self.state(op,2.),f"PONG {op.seq}")
        self.assertIsNone(op.pending)
        op.verify_approach=lambda:dict(valid=False,retry=False,reason="TWIN HOLD")
        with self.assertRaisesRegex(ValueError,"above_source: TWIN HOLD"):
            self.state(op,2.01)
        self.assertIsNone(op.pending)
        self.assertFalse(checked)

    def test_transient_camera_gap_pongs_at_power_and_descent_then_issues_exactly_one_command(self):
        for index in (0, 4):
            with self.subTest(index=index):
                op, _ = self.host()
                events, console = [], []
                op.next_index = index
                op.record_check, op.emit = events.append, console.append
                observation = dict(valid=False, retry=True, reason="stable samples 4/7", evidence={"frames": 4})
                op.verify_scene = lambda: observation
                for stamp in (1., 1.05, 2.1):
                    self.assertEqual(self.state(op, stamp), f"PONG {op.seq}")
                    self.assertEqual(op.next_index, index)
                    self.assertIsNone(op.pending)
                action = op.transfer.actions[index]
                self.assertEqual(len(console), 1)
                self.assertEqual([(r["checkpoint"], r["event"]) for r in events], [(action.name, "waiting")])
                self.assertEqual(events[0]["observation"]["evidence"]["frames"], 4)
                observation = dict(valid=True, retry=False, reason="matched")
                self.assertEqual(self.state(op, 2.2).split()[0], action.command)
                self.assertEqual(events[-1]["event"], "matched")
                self.assertAlmostEqual(events[-1]["waited_s"], 1.2)
                self.assertEqual(self.state(op, 2.23, mode="ACTIVE" if index == 0 else "MOVING"), f"PONG {op.seq}")
                self.assertEqual(len(events), 2)

    def test_camera_timeout_stops_even_if_first_matching_sample_arrives_too_late(self):
        for recovered in (False, True):
            with self.subTest(recovered=recovered):
                op, _ = self.host()
                events = []
                op.record_check = events.append
                op.verify_scene = lambda: dict(valid=False, retry=True, reason="missing blue")
                self.assertEqual(self.state(op, 1.), "PONG 1")
                if recovered:
                    op.verify_scene = lambda: dict(valid=True, retry=False, reason="matched")
                with self.assertRaisesRegex(ValueError, r"power timed out.*missing blue"):
                    self.state(op, 1. + op.camera_wait_s)
                self.assertIsNone(op.pending)
                self.assertEqual([r["event"] for r in events], ["waiting", "timeout"])

    def test_verified_scene_change_or_robot_drift_stops_immediately_during_wait(self):
        op, _ = self.host()
        op.next_index = 4
        op.verify_scene = lambda: dict(valid=False, retry=True, reason="insufficient frames")
        self.assertEqual(self.state(op, 1.), "PONG 1")
        wrong = RigidTransform([p + .003 for p in op.target.position], op.target.rotation)
        with self.assertRaisesRegex(ValueError, "endpoint"):
            self.state(op, 1.04, actual=wrong)
        op.verify_scene = lambda: dict(valid=False, retry=False, reason="source red moved")
        with self.assertRaisesRegex(ValueError, "down_to_source: source red moved"):
            self.state(op, 1.08)
        self.assertIsNone(op.pending)

    def test_invalid_camera_before_vm_saves_failure_without_connecting(self):
        cfg = dict(robot={"configured_tcp": dict(robot_serial="Rizon 4-EXAMPLE", position_mm=[0,0,200],
                                                 rotation_xyzw=[0,0,0,1])})
        transfer = build_transfer(*example(1))
        reading = dict(valid=False, retry=False, reason="source red moved", evidence=dict(selected="red-1"))
        with TemporaryDirectory() as tmp, \
                patch("tools.rizon_stack9_session.read_json", return_value=cfg), \
                patch("tools.rizon_stack9_session.station_edit", return_value=nullcontext()), \
                patch("tools.rizon_stack9_session.guest_address") as guest:
            result = execute_transfer(transfer, verify_scene=lambda: reading, folder=tmp)
            guest.assert_not_called()
            self.assertFalse(result["complete"])
            self.assertIn("source red moved", result["stop_reason"])
            camera = json.loads((Path(tmp)/"camera-checks.jsonl").read_text(encoding="utf8"))
            self.assertEqual((camera["checkpoint"], camera["event"], camera["observation"]),
                             ("before_vm", "refused", reading))
            self.assertEqual(result, json.loads((Path(tmp)/"motion-result.json").read_text(encoding="utf8")))

    def test_start_at_wrong_position(self):
        op,_ = self.host()
        with self.assertRaisesRegex(ValueError,"Start from"):
            op.validate_start(RigidTransform([0.,.1,.1], op.transfer.home.rotation))

    def test_operational_loss_marks_unread_mode_and_orders_diagnostic_reads(self):
        op, _ = self.host()
        mode = "NRT_CARTESIAN_MOTION_FORCE_BASE"
        failure = dict(event="CONTROLLER_NOT_OPERATIONAL", reason="not_operational",
                       capture_phase="before_stop", guest_unix_ns=1796825206843000000, guest_ns=5000000,
                       set_mode_request_guest_ns=90000, set_mode_return_guest_ns=100000,
                       mode_reread_guest_ns=5002000, operational_reread_guest_ns=5003200,
                       stop_call_guest_ns=5024000, capture_elapsed_ns=21900,
                       guard=dict(operational=False, mode=None), status=dict(operational=True, mode=mode),
                       mode_history=[dict(source="guard", guest_ns=4900000, mode=mode),
                                     dict(source="guard", guest_ns=4998000, mode_read=False, mode=None),
                                     dict(source="trigger", guest_ns=5000000, mode=None),
                                     dict(source="reread", guest_ns=5002000, mode=mode)])
        diag = _controller_snapshot(failure, op)["mode_diagnostic"]
        self.assertEqual((diag["last_guard_mode"], diag["trigger_mode"], diag["reread_mode"]),
                         (mode, "not_read", mode))
        self.assertIs(diag["reread_operational"], True)
        self.assertEqual(diag["since_set_mode_return_ns"], 4900000)
        self.assertEqual((diag["last_guard_offset_ns"], diag["mode_reread_offset_ns"],
                          diag["operational_reread_offset_ns"], diag["stop_call_offset_ns"]),
                         (-100000, 2000, 3200, 24000))
        self.assertEqual(diag["stop_order"], "at_or_after_trigger")
        # An actual IDLE returned by getMode() is different from an unqueried field.
        idle = dict(failure, event="CONTROLLER_STATUS_ERROR", reason="unexpected_robot_mode",
                    guard=dict(mode="IDLE", operational=True), status=None, stop_call_guest_ns=None)
        diag = _controller_snapshot(idle, op)["mode_diagnostic"]
        self.assertEqual((diag["trigger_mode"], diag["reread_mode"], diag["stop_order"]),
                         ("IDLE", "unavailable", "not_called"))

    def test_moving_fault_and_mode_do_not_infer_readiness_from_reread(self):
        op, _ = self.host()
        nrt = "NRT_CARTESIAN_MOTION_FORCE_BASE"
        for reason, fault, mode in (("fault", True, None), ("unexpected_robot_mode", False, "UNKNOWN")):
            with self.subTest(reason=reason):
                event = dict(event="CONTROLLER_STATUS_ERROR", reason=reason, stage="active",
                             motion_op="STACK_ACROSS", capture_phase="before_stop",
                             guest_unix_ns=1797431705903794579,
                             guard=dict(fault=fault, operational=None, mode=mode),
                             status=dict(fault=False, operational=True, mode=nrt))
                saved = _controller_snapshot(event, op)
                self.assertIsNone(saved["guard"]["operational"])
                self.assertIs(saved["guard"]["fault"], fault)
                self.assertIs(saved["status"]["operational"], True)
                if mode:
                    self.assertEqual(saved["mode_diagnostic"]["trigger_mode"], mode)
                with self.assertRaisesRegex(ValueError, "not-operational guard"):
                    _controller_snapshot(dict(event, event="CONTROLLER_NOT_OPERATIONAL",
                                              reason="not_operational"), op)

    def test_stopped_stack_retains_first_snapshot_with_pending_lift_in_motion_result(self):
        op, _ = self.host()
        op.seq, op.pending, op.expected, op.next_index = 4692, 4169, "STACK_UP", 6
        op.completed = ["START", "POWER", "OPEN", "STACK_DOWN", "CLOSE"]
        failure = dict(event="CONTROLLER_NOT_OPERATIONAL", reason="not_operational", capture_phase="before_stop",
                       guest_unix_ns=1796825206843000000, guard={"operational":False}, stage="active",
                       status={"mode":"NRT_CARTESIAN_MOTION_FORCE_BASE", "fault":False, "busy":None},
                       feedback={"q_rad":None}, feedback_read_ok=False)
        # The guest flushes after attempting stop. A corrupt trace must not swallow the next
        # trace or the stop acknowledgment, and a duplicate must not overwrite the original.
        lines = ["PK ERROR not_operational", "PK TRACE {", "PK TRACE "+json.dumps(failure),
                 "PK TRACE "+json.dumps(dict(failure, status={"mode":"IDLE"})), "PK STOP_CONFIRMED"]
        script = "print("+repr("\n".join(lines))+"); raise SystemExit(2)"
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()), \
                patch("tools.rizon_stack9_session.StackOperator", return_value=op), \
                patch("tools.rizon_stack9_session.station_edit", return_value=nullcontext()), \
                patch("tools.rizon_stack9_session.console_keys", return_value=nullcontext(lambda:"")), \
                patch("tools.rizon_stack9_session.guest_address", return_value="offline"), \
                patch("tools.rizon_stack9_session.ssh_command", return_value=[sys.executable, "-c", script]):
            cfg = {"robot": {"configured_tcp": {"robot_serial":"Rizon 4-EXAMPLE", "position_mm":[0,0,200],
                                               "rotation_xyzw":[0,0,0,1]}}}
            with patch("tools.rizon_stack9_session.read_json", return_value=cfg):
                result = execute_transfer(op.transfer, verify_scene=lambda:True, folder=tmp)
            self.assertFalse(result["complete"])
            self.assertEqual((result["status"], result["stop_reason"]), ("STOP_CONFIRMED", "PK ERROR not_operational"))
            saved = json.loads((Path(tmp)/"motion-result.json").read_text(encoding="utf8"))
            snapshot = saved["controller_status_before_stop"]
            for key, value in failure.items():
                self.assertEqual(snapshot[key], value)
            legacy = snapshot["mode_diagnostic"]
            self.assertEqual(legacy["trigger_mode"], "not_read")
            self.assertEqual(legacy["stop_order"], "unknown")
            self.assertIsNone(legacy["since_set_mode_return_ns"])
            self.assertIsNone(legacy["operational_reread_offset_ns"])
            self.assertEqual(snapshot["host_context"],
                             dict(phase="TRANSFER", last_host_seq=4692, pending_seq=4169, pending_command="STACK_UP",
                                  transfer_number=1, site="S1", layer=1, color="red", object_id="t2", action_index=6,
                                  action_name="lift_loaded", last_acknowledged_jaw_command="CLOSE"))
            self.assertIn("controller_status_before_stop", (Path(tmp)/"motion-console.log").read_text(encoding="utf8"))

    def test_batch_retains_partial_controller_status_if_feedback_is_lost(self):
        transfer = build_transfer(*example(1))
        failure = dict(event="CONTROLLER_STATUS_ERROR", reason="disconnected", capture_phase="before_stop",
                       guest_unix_ns=1797225002388000000, guard=dict(connected=False, operational=None),
                       status=dict(connected=False, mode=None), feedback_read_ok=False,
                       feedback=dict(q_rad=None), last_good_loop_feedback=dict(seq=5, feedback=dict(q_rad=[.1]*7)))
        lines = ["PK ERROR disconnected", "PK TRACE "+json.dumps(dict(failure, guest_unix_ns=False)),
                 "PK TRACE "+json.dumps(failure), "PK STOP_UNCONFIRMED"]
        script = "print("+repr("\n".join(lines))+"); raise SystemExit(3)"
        cfg = {"robot": {"configured_tcp": {"robot_serial":"Rizon 4-EXAMPLE", "position_mm":[0,0,200],
                                            "rotation_xyzw":[0,0,0,1]}}}
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()), \
                patch("tools.rizon_stack9_session.read_json", return_value=cfg), \
                patch("tools.rizon_stack9_session.station_edit", return_value=nullcontext()), \
                patch("tools.rizon_stack9_session.console_keys", return_value=nullcontext(lambda:"")), \
                patch("tools.rizon_stack9_session.guest_address", return_value="offline"), \
                patch("tools.rizon_stack9_session.ssh_command", return_value=[sys.executable, "-c", script]):
            result = execute_stack_batch(transfer, verify_scene=lambda:True, advance=lambda:None, folder=tmp)
            self.assertFalse(result["complete"])
            self.assertEqual((result["status"], result["stop_reason"]), ("STOP_UNCONFIRMED", "PK ERROR disconnected"))
            saved = json.loads((Path(tmp)/"motion-result.json").read_text(encoding="utf8"))
            snapshot = saved["controller_status_before_stop"]
            for field, value in failure.items():
                self.assertEqual(snapshot[field], value)
            self.assertEqual(snapshot["host_context"]["site"], "S1")
            self.assertEqual(snapshot["host_context"]["transfer_number"], 1)
